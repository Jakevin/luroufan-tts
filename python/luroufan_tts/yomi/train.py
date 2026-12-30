"""Train Taiwan-native `luroufan-yomi` (Traditional Chinese -> base syllable, tone, break)."""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .model import LuroufanYomi, LuroufanYomiConfig


class YomiDataset(Dataset):
    def __init__(self, jsonl_path: Path, vocab: dict, max_chars: int = 64) -> None:
        self.char_to_id = {ch: i for i, ch in enumerate(vocab["chars"])}
        self.unk_id = self.char_to_id["<unk>"]
        self.syl_to_id = {s: i for i, s in enumerate(vocab["base_syllables"])}
        self.max_chars = max_chars
        self.items: list[tuple[list[int], list[int], list[int], list[int]]] = []

        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            text = r["text"][:max_chars]
            syls = r["syl"][:max_chars]
            tones = r["tone"][:max_chars]
            brks = r["brk"][:max_chars]
            cids = [self.char_to_id.get(ch, self.unk_id) for ch in text]
            sids = [self.syl_to_id.get(s, -100) if s else -100 for s in syls]
            tids = [int(t) if (s and 1 <= t <= 5) else -100 for s, t in zip(syls, tones)]
            bids = [int(b) if s else -100 for s, b in zip(syls, brks)]
            self.items.append((cids, sids, tids, bids))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        return self.items[idx]


def collate(batch):
    max_len = max(len(x[0]) for x in batch)
    bsz = len(batch)
    ids = torch.zeros((bsz, max_len), dtype=torch.long)
    syl = torch.full((bsz, max_len), -100, dtype=torch.long)
    tone = torch.full((bsz, max_len), -100, dtype=torch.long)
    brk = torch.full((bsz, max_len), -100, dtype=torch.long)
    pad_mask = torch.ones((bsz, max_len), dtype=torch.bool)
    for i, (c, s, t, b) in enumerate(batch):
        L = len(c)
        ids[i, :L] = torch.tensor(c, dtype=torch.long)
        syl[i, :L] = torch.tensor(s, dtype=torch.long)
        tone[i, :L] = torch.tensor(t, dtype=torch.long)
        brk[i, :L] = torch.tensor(b, dtype=torch.long)
        pad_mask[i, :L] = False
    return ids, pad_mask, syl, tone, brk


@torch.no_grad()
def evaluate(model: LuroufanYomi, loader: DataLoader, device: str) -> dict:
    model.eval()
    syl_ok = syl_tot = 0
    tone_ok = tone_tot = 0
    both_ok = 0
    brk_ok = brk_tot = 0
    for ids, pad_mask, syl, tone, brk in loader:
        ids = ids.to(device)
        pad_mask = pad_mask.to(device)
        syl = syl.to(device)
        tone = tone.to(device)
        brk = brk.to(device)
        sl, tl, bl = model(ids, key_padding_mask=pad_mask)
        sp = sl.argmax(-1)
        tp = tl.argmax(-1)
        bp = bl.argmax(-1)
        sm = syl != -100
        tm = tone != -100
        bm = brk != -100
        syl_ok += int(((sp == syl) & sm).sum())
        syl_tot += int(sm.sum())
        tone_ok += int(((tp == tone) & tm).sum())
        tone_tot += int(tm.sum())
        both_ok += int(((sp == syl) & (tp == tone) & sm & tm).sum())
        brk_ok += int(((bp == brk) & bm).sum())
        brk_tot += int(bm.sum())
    return {
        "syl_acc": syl_ok / max(1, syl_tot),
        "tone_acc": tone_ok / max(1, tone_tot),
        "both_acc": both_ok / max(1, syl_tot),
        "brk_acc": brk_ok / max(1, brk_tot),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train luroufan-yomi Taiwan Mandarin frontend.")
    ap.add_argument("--data-dir", type=Path, default=Path("data/v2_yomi"))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/v2_yomi"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--ff-dim", type=int, default=384)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--emb-dim", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    vocab = json.loads((args.data_dir / "vocab.json").read_text(encoding="utf-8"))
    cfg = LuroufanYomiConfig(
        vocab_size=len(vocab["chars"]),
        syl_vocab_size=len(vocab["base_syllables"]),
        emb_dim=args.emb_dim,
        d_model=args.d_model,
        layers=args.layers,
        ff_dim=args.ff_dim,
        heads=args.heads,
        dropout=args.dropout,
    )
    model = LuroufanYomi(cfg).to(args.device)
    print(f"luroufan-yomi params: {model.param_count():,} | device={args.device}")

    train_ds = YomiDataset(args.data_dir / "train.jsonl", vocab, cfg.max_chars)
    val_ds = YomiDataset(args.data_dir / "val.jsonl", vocab, cfg.max_chars)
    test_ds = YomiDataset(args.data_dir / "test.jsonl", vocab, cfg.max_chars)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = args.epochs * len(train_loader)
    warmup = max(50, total_steps // 20)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    best_acc = -1.0
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        for ids, pad_mask, syl, tone, brk in train_loader:
            ids = ids.to(args.device)
            pad_mask = pad_mask.to(args.device)
            syl = syl.to(args.device)
            tone = tone.to(args.device)
            brk = brk.to(args.device)
            opt.zero_grad(set_to_none=True)
            sl, tl, bl = model(ids, key_padding_mask=pad_mask)
            l_syl = F.cross_entropy(sl.view(-1, sl.size(-1)), syl.view(-1), ignore_index=-100, label_smoothing=0.02)
            l_tone = F.cross_entropy(tl.view(-1, 6), tone.view(-1), ignore_index=-100, label_smoothing=0.02)
            l_brk = F.cross_entropy(bl.view(-1, 3), brk.view(-1), ignore_index=-100)
            loss = l_syl + l_tone + 1.0 * l_brk
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_sum += float(loss.detach())

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            val_m = evaluate(model, val_loader, args.device)
            test_m = evaluate(model, test_loader, args.device)
            score = 0.65 * val_m["both_acc"] + 0.35 * val_m["brk_acc"]
            elapsed = time.time() - t0
            print(
                f"ep {epoch:02d}/{args.epochs} | {elapsed:5.1f}s | loss={loss_sum/len(train_loader):.4f} | "
                f"val syl={val_m['syl_acc']*100:.2f}% tone={val_m['tone_acc']*100:.2f}% both={val_m['both_acc']*100:.2f}% brk={val_m['brk_acc']*100:.2f}% | "
                f"test both={test_m['both_acc']*100:.2f}% brk={test_m['brk_acc']*100:.2f}%",
                flush=True,
            )
            if score >= best_acc:
                best_acc = score
                torch.save(
                    {"config": cfg.to_dict(), "state_dict": model.state_dict(), "val": val_m, "test": test_m},
                    args.out_dir / "best.pt",
                )

    best = torch.load(args.out_dir / "best.pt", map_location="cpu", weights_only=False)
    print(f"Best val={best['val']} | test={best['test']} -> {args.out_dir / 'best.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
