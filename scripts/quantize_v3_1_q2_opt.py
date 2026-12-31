#!/usr/bin/env python3
"""Activation-aware Q2_LM (imatrix), byte-neutral q8/f16 reclamation, and MCKP Q4_1 upgrade exporter.

Zero-Rust-change: produces standard layout-2 GGUFs compatible with unmodified `chibi-runtime` WASM.
Uses ONLY `data/v3_tw_base/annotations_girl/train.jsonl` for calibration and `validation.jsonl`
for sensitivity sweep — NEVER touches `eval_tw_20.txt` or `eval_tw_pronunciation_review.txt`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file
from torch.nn import functional as F

from luroufan_tts.acoustic import config as checkpoint
from luroufan_tts.acoustic.data import AnnotatedDataset, collate
from luroufan_tts.acoustic.export_gguf import (
    ARCH,
    BLOCK,
    CONVOLUTIONS,
    FILE_TYPES,
    INPUT_KEYS,
    KEYS,
    LAYOUT,
    MATRICES,
    Q2_LM_BLOCK,
    Q2_LM_CODEBOOK,
    Q4_1_BLOCK,
    TRAINING_ONLY,
    Writer,
    q4_1,
    q8_0,
    quantized as is_quantized_name,
    read_gguf,
    stored,
)
from luroufan_tts.acoustic.losses import WEIGHTS, TrainingSystem

F16_TENSORS = frozenset({
    "stress.weight",
    "voices.weight",
    "frame_voices.weight",
    "frame_position.weight",
    "prosody_head.weight",
    "prosody_projection.weight",
    "duration.out.weight",
})
Q8_TENSORS = frozenset({
    "vocoder.harmonic.weight",
    "vocoder.noise.weight",
})
DEFAULT_TRAIN = Path("data/v3_tw_base/annotations_girl/train.jsonl")
DEFAULT_VAL = Path("data/v3_tw_base/annotations_girl/validation.jsonl")


def q2_lm_imatrix(array: np.ndarray, imp: np.ndarray | None = None, iters: int = 6) -> np.ndarray:
    """Block-32 activation-weighted Gaussian Lloyd-Max 2-bit quantization (10 bytes / 32 weights)."""
    arr = np.asarray(array, np.float32)
    orig_shape = arr.shape
    blocks = arr.reshape(-1, BLOCK)

    if imp is None:
        w = np.ones_like(blocks, dtype=np.float32)
    else:
        imp_arr = np.asarray(imp, np.float32)
        if imp_arr.shape == orig_shape:
            w = imp_arr.reshape(-1, BLOCK)
        elif imp_arr.ndim == 1 and imp_arr.shape[0] == orig_shape[-1]:
            w = np.broadcast_to(imp_arr[None, :], (arr.size // orig_shape[-1], orig_shape[-1])).reshape(-1, BLOCK)
        elif imp_arr.ndim == 1 and imp_arr.shape[0] == orig_shape[0]:
            w = np.broadcast_to(imp_arr[:, None], orig_shape).reshape(-1, BLOCK)
        else:
            raise ValueError(f"importance shape {imp_arr.shape} incompatible with weight shape {orig_shape}")
        mean_w = float(w.mean()) + 1e-12
        w = np.clip(w / mean_w, 0.05, 20.0).astype(np.float32)

    w_sum = np.maximum(w.sum(1, keepdims=True), 1e-12)
    scale = np.sqrt((w * (blocks ** 2)).sum(1, keepdims=True) / w_sum).astype(np.float16).astype(np.float32)
    cb = Q2_LM_CODEBOOK[None, None, :]
    for _ in range(iters):
        levels = cb * scale[:, :, None]
        idx = np.abs(blocks[:, :, None] - levels).argmin(2)
        c = Q2_LM_CODEBOOK[idx]
        denom = (w * (c ** 2)).sum(1)
        numer = (w * blocks * c).sum(1)
        new_scale = np.where(denom > 1e-12, numer / np.where(denom > 1e-12, denom, 1.0), 0.0)
        scale = new_scale.astype(np.float16).astype(np.float32)[:, None]

    levels = cb * scale[:, :, None]
    idx = np.abs(blocks[:, :, None] - levels).argmin(2).astype(np.uint8)
    packed = (
        idx[:, 0::4]
        | (idx[:, 1::4] << 2)
        | (idx[:, 2::4] << 4)
        | (idx[:, 3::4] << 6)
    )
    out = np.zeros(len(blocks), Q2_LM_BLOCK)
    out["d"] = scale[:, 0].astype(np.float16)
    out["qs"] = packed
    return out


def dequant_q2_lm(packed: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    d = packed["d"].astype(np.float32)[:, None]
    qs = packed["qs"]
    idx = np.empty((len(packed), BLOCK), dtype=np.uint8)
    idx[:, 0::4] = qs & 3
    idx[:, 1::4] = (qs >> 2) & 3
    idx[:, 2::4] = (qs >> 4) & 3
    idx[:, 3::4] = (qs >> 6) & 3
    vals = Q2_LM_CODEBOOK[idx] * d
    return vals.reshape(shape)


def dequant_q4_1(packed: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    d = packed["d"].astype(np.float32)[:, None]
    m = packed["m"].astype(np.float32)[:, None]
    qs = packed["qs"]
    vals = np.empty((len(packed), BLOCK), dtype=np.float32)
    vals[:, :16] = (qs & 15).astype(np.float32) * d + m
    vals[:, 16:] = (qs >> 4).astype(np.float32) * d + m
    return vals.reshape(shape)


def dequant_q8_0(packed: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    d = packed["d"].astype(np.float32)[:, None]
    return (packed["qs"].astype(np.float32) * d).reshape(shape)


def unstored(name: str, arr: np.ndarray, orig_shape: tuple[int, ...]) -> np.ndarray:
    if name in CONVOLUTIONS:
        # stored was [out, 3, in] -> reshape [out, 3*in]
        return arr.reshape(orig_shape[0], 3, orig_shape[1]).transpose(0, 2, 1)
    return arr.reshape(orig_shape)


def collect_imatrix(
    model: torch.nn.Module,
    dataset: AnnotatedDataset,
    device: str,
    n_utts: int = 60,
    batch_size: int = 4,
) -> dict[str, np.ndarray]:
    """Collect diagonal X^T X input activation importance across quantized Linear/Conv1d layers and token counts."""
    sys_mod = TrainingSystem(model.config).to(device)
    sys_mod.model.load_state_dict(model.state_dict())
    sys_mod.eval()

    acc: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    hooks = []

    def make_linear_hook(key: str):
        def hook(_mod, inp):
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            s = x.square().sum(0).cpu()
            acc[key] = acc[key] + s if key in acc else s
            counts[key] = counts.get(key, 0) + x.shape[0]
        return hook

    def make_conv_hook(key: str):
        def hook(_mod, inp):
            x = inp[0].detach().float()  # [B, C, L]
            xp = F.pad(x, (1, 1))
            # tap-major (tap, in) matching export_gguf.stored(): transpose(0, 2, 1).reshape(out, -1)
            taps = torch.cat([xp[:, :, 0 : x.shape[2]], xp[:, :, 1 : x.shape[2] + 1], xp[:, :, 2 : x.shape[2] + 2]], dim=1)
            # taps shape: [B, 3*C, L]
            s = taps.square().sum((0, 2)).cpu()
            acc[key] = acc[key] + s if key in acc else s
            counts[key] = counts.get(key, 0) + x.shape[0] * x.shape[2]
        return hook

    for name, mod in sys_mod.model.named_modules():
        w_name = f"{name}.weight"
        if isinstance(mod, torch.nn.Linear) and w_name.endswith(MATRICES):
            hooks.append(mod.register_forward_pre_hook(make_linear_hook(w_name)))
        elif isinstance(mod, torch.nn.Conv1d) and w_name in CONVOLUTIONS:
            hooks.append(mod.register_forward_pre_hook(make_conv_hook(w_name)))

    tok_counts = torch.zeros(sys_mod.model.tokens.num_embeddings, dtype=torch.float64)
    limit = min(n_utts, len(dataset))
    try:
        with torch.no_grad():
            for start in range(0, limit, batch_size):
                rows = [dataset[i] for i in range(start, min(start + batch_size, limit))]
                batch = collate(rows, device)
                t_cpu = batch["tokens"].detach().cpu()
                lens_cpu = batch["token_lengths"].detach().cpu()
                for row_idx in range(len(rows)):
                    L = int(lens_cpu[row_idx].item())
                    tok_counts.index_add_(0, t_cpu[row_idx, :L], torch.ones(L, dtype=torch.float64))
                sys_mod.objective(batch, 0.0, WEIGHTS, random_phase=False, vocoder_crop_frames=0, amp=None)
    finally:
        for h in hooks:
            h.remove()

    imatrix = {k: (v / max(counts[k], 1)).numpy().astype(np.float32) for k, v in acc.items()}
    imatrix["tokens.weight"] = (tok_counts / max(float(tok_counts.sum()), 1.0)).numpy().astype(np.float32)
    # Clamp unused tokens gently so they don't collapse to zero weight
    imatrix["tokens.weight"] = np.maximum(imatrix["tokens.weight"], 1e-4).astype(np.float32)
    return imatrix


@torch.no_grad()
def eval_subset(sys_mod: TrainingSystem, batches: list[dict]) -> float:
    sys_mod.eval()
    tot_mel = tot_stft = 0.0
    tot_n = 0
    for batch in batches:
        n = len(batch["frame_lengths"])
        _, m, _ = sys_mod.objective(batch, 0.0, WEIGHTS, random_phase=False, vocoder_crop_frames=0, amp=None)
        tot_mel += float(m["mel"]) * n
        tot_stft += float(m["stft"]) * n
        tot_n += n
    return (tot_mel + 0.5 * tot_stft) / max(tot_n, 1)


def tensor_nbytes(shape: tuple[int, ...], kind: str) -> int:
    n = int(np.prod(shape))
    if kind == "f32":
        raw = 4 * n
    elif kind == "f16":
        raw = 2 * n
    elif kind == "q8":
        raw = 34 * n // 32
    elif kind == "q4":
        raw = 20 * n // 32
    elif kind == "q2":
        raw = 10 * n // 32
    else:
        raise ValueError(kind)
    return raw + ((-raw) % 32)


def solve_repack_knapsack(
    q_names: list[str],
    tensors: dict[str, np.ndarray],
    sensitivities: dict[str, float],
    extra_bytes: int,
) -> tuple[list[str], int, float]:
    """0/1 knapsack maximizing sensitivity recovered by upgrading tensors q2 -> q4_1 within extra_bytes."""
    unit = 1024  # 1 KiB DP granularity; verify exact byte total afterwards
    cap = extra_bytes // unit
    items = []
    for name in q_names:
        s_arr = stored(name, tensors[name])
        d_bytes = tensor_nbytes(s_arr.shape, "q4") - tensor_nbytes(s_arr.shape, "q2")
        cost = (d_bytes + unit - 1) // unit  # ceil to stay strictly under cap
        gain = max(0.0, float(sensitivities[name]))
        items.append((name, d_bytes, cost, gain))

    dp = [0.0] * (cap + 1)
    keep: list[list[bool]] = [[False] * (cap + 1) for _ in items]
    for i, (_name, _db, cost, gain) in enumerate(items):
        if cost > cap or gain <= 0.0:
            continue
        for c in range(cap, cost - 1, -1):
            cand = dp[c - cost] + gain
            if cand > dp[c]:
                dp[c] = cand
                keep[i][c] = True

    chosen = []
    rem = cap
    used_bytes = 0
    for i in range(len(items) - 1, -1, -1):
        name, d_bytes, cost, _gain = items[i]
        if keep[i][rem]:
            chosen.append(name)
            rem -= cost
            used_bytes += d_bytes
    chosen.sort()
    # Greedy top-up if exact bytes still fit (due to ceil rounding)
    leftover = extra_bytes - used_bytes
    if leftover > 0:
        for name, d_bytes, _cost, gain in sorted(items, key=lambda x: x[3] / max(x[1], 1), reverse=True):
            if name not in chosen and gain > 0 and d_bytes <= leftover:
                chosen.append(name)
                used_bytes += d_bytes
                leftover -= d_bytes
    chosen.sort()
    return chosen, used_bytes, sum(max(0.0, sensitivities[n]) for n in chosen)


def write_custom_gguf(
    checkpoint_dir: Path,
    out_path: Path,
    mode: str,
    imatrix: dict[str, np.ndarray] | None,
    q4_tensors: set[str],
    reclaim: bool,
    weights_tag: str,
    voice: str | None = "luroufan_girl",
) -> dict:
    cfg, _card = checkpoint.read(checkpoint_dir)
    unsorted = set(cfg.to_dict()) - set(KEYS) - TRAINING_ONLY
    if unsorted:
        raise ValueError(f"config.json has unhandled keys: {sorted(unsorted)}")
    full_card = json.loads((checkpoint_dir / "config.json").read_text(encoding="utf-8"))
    tensors = load_file(str(checkpoint_dir / "model.safetensors"))
    sha = hashlib.sha256((checkpoint_dir / "model.safetensors").read_bytes()).hexdigest()

    if voice is not None:
        if voice not in full_card["voices"]:
            raise ValueError(f"voice {voice!r} not in checkpoint voices {full_card['voices']}")
        idx = full_card["voices"].index(voice)
        full_card = dict(full_card)
        full_card["name"] = f"{full_card['name']}-{voice}"
        full_card["voices"] = [voice]
        full_card["phase_noise"] = [full_card["phase_noise"][idx]]
        tensors = dict(tensors)
        for key in ("voices.weight", "frame_voices.weight"):
            tensors[key] = np.ascontiguousarray(tensors[key][[idx]])

    w = Writer()
    w.key("general.architecture", "str", ARCH)
    w.key("general.type", "str", "model")
    w.key("general.name", "str", f"{full_card['name']}-{mode}")
    w.key("general.version", "str", full_card["version"])
    w.key("general.license", "str", full_card["license"])
    w.key("general.source.url", "str", full_card["source"]["repository"])
    w.key("general.file_type", "u32", FILE_TYPES["q2_mixed"])
    w.key("chibi.layout", "u32", LAYOUT)
    w.key("chibi.weights", "str", weights_tag)
    w.key("chibi.source.commit", "str", full_card["source"]["commit"])
    w.key("chibi.checkpoint.sha256", "str", sha)
    for key, kind in INPUT_KEYS.items():
        w.key(f"{ARCH}.input.{key}", kind, full_card["input"][key])
    for key, kind in KEYS.items():
        w.key(f"{ARCH}.{key}", kind, full_card[key])

    counts: dict[str, int] = {}
    for name, arr in tensors.items():
        s_arr = stored(name, np.ascontiguousarray(arr, np.float32))
        if is_quantized_name(name):
            if name in q4_tensors:
                w.tensor(name, s_arr, "q4")
                counts["q4"] = counts.get("q4", 0) + 1
            else:
                imp = imatrix.get(name) if imatrix else None
                raw = q2_lm_imatrix(s_arr, imp=imp).tobytes()
                w.tensors[name] = (list(s_arr.shape), "q2", raw)
                counts["q2"] = counts.get("q2", 0) + 1
        elif reclaim and name in Q8_TENSORS:
            w.tensor(name, s_arr, "q8")
            counts["q8"] = counts.get("q8", 0) + 1
        elif reclaim and name in F16_TENSORS:
            w.tensor(name, s_arr, "f16")
            counts["f16"] = counts.get("f16", 0) + 1
        else:
            w.tensor(name, s_arr, "f32")
            counts["f32"] = counts.get("f32", 0) + 1

    w.write(out_path)
    read_keys, read_tensors = read_gguf(out_path)
    assert len(read_tensors) == len(tensors)
    assert read_keys["chibi.layout"] == LAYOUT
    assert read_keys["chibi-tts.voices"] == full_card["voices"]
    return {
        "path": str(out_path),
        "bytes": out_path.stat().st_size,
        "mode": mode,
        "voices": read_keys["chibi-tts.voices"],
        "counts": counts,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=("q2_imatrix", "q2_repacked"), required=True)
    p.add_argument("--budget-bytes", type=int, default=1708160)
    p.add_argument("--voice", default="luroufan_girl")
    p.add_argument("--plan-json", type=Path, default=None)
    p.add_argument("--save-plan", type=Path, default=None)
    p.add_argument("--train-jsonl", type=Path, default=DEFAULT_TRAIN)
    p.add_argument("--val-jsonl", type=Path, default=DEFAULT_VAL)
    p.add_argument("--calib-utts", type=int, default=60)
    p.add_argument("--val-utts", type=int, default=32)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = p.parse_args()

    cfg, _card = checkpoint.read(args.checkpoint)
    raw_tensors = load_file(str(args.checkpoint / "model.safetensors"))
    sys_mod = TrainingSystem(cfg).to(args.device)
    sys_mod.model.load_state_dict({k: torch.from_numpy(v) for k, v in raw_tensors.items()})
    sys_mod.eval()

    train_ds = AnnotatedDataset(args.train_jsonl, cfg, cache_max_items=128)
    print(f"Collecting imatrix on {args.calib_utts} train utterances ({args.device})...", flush=True)
    imatrix = collect_imatrix(sys_mod.model, train_ds, args.device, n_utts=args.calib_utts)

    if args.mode == "q2_imatrix":
        info = write_custom_gguf(
            args.checkpoint,
            args.out,
            mode="q2_imatrix",
            imatrix=imatrix,
            q4_tensors=set(),
            reclaim=False,
            weights_tag="q2_imatrix",
            voice=args.voice,
        )
        print(json.dumps(info, indent=2))
        return

    # q2_repacked mode: either reuse existing plan or sweep sensitivities and solve knapsack
    if args.plan_json is not None and args.plan_json.is_file():
        plan = json.loads(args.plan_json.read_text(encoding="utf-8"))
        q4_set = set(plan["q4_tensors"])
        print(f"Loaded repack plan from {args.plan_json}: {len(q4_set)} q4 tensors", flush=True)
    else:
        val_ds = AnnotatedDataset(args.val_jsonl, cfg, cache_max_items=64)
        n_val = min(args.val_utts, len(val_ds))
        val_batches = [
            collate([val_ds[i] for i in range(s, min(s + 4, n_val))], args.device)
            for s in range(0, n_val, 4)
        ]
        fp32_score = eval_subset(sys_mod, val_batches)
        print(f"FP32 baseline (val mel+0.5*stft, n={n_val}): {fp32_score:.6f}", flush=True)

        # Measure reclaimed q8/f16 base delta
        state_backup = {k: v.detach().clone() for k, v in sys_mod.model.state_dict().items()}
        reclaim_bytes_saved = 0
        for name, arr in raw_tensors.items():
            s_arr = stored(name, arr)
            if name in Q8_TENSORS:
                deq = unstored(name, dequant_q8_0(q8_0(s_arr), s_arr.shape), arr.shape)
                sys_mod.model.state_dict()[name].copy_(torch.from_numpy(deq))
                reclaim_bytes_saved += tensor_nbytes(s_arr.shape, "f32") - tensor_nbytes(s_arr.shape, "q8")
            elif name in F16_TENSORS:
                deq = arr.astype(np.float16).astype(np.float32)
                sys_mod.model.state_dict()[name].copy_(torch.from_numpy(deq))
                reclaim_bytes_saved += tensor_nbytes(s_arr.shape, "f32") - tensor_nbytes(s_arr.shape, "f16")
        reclaim_score = eval_subset(sys_mod, val_batches)
        print(
            f"Reclaimed q8/f16 base: score={reclaim_score:.6f} (delta={reclaim_score - fp32_score:+.6f}), "
            f"saved={reclaim_bytes_saved} B ({reclaim_bytes_saved/1024:.2f} KiB)",
            flush=True,
        )
        # Restore FP32 for single-tensor q2_imatrix sensitivity sweep
        sys_mod.model.load_state_dict(state_backup)

        q_names = sorted(n for n in raw_tensors if is_quantized_name(n))
        sensitivities: dict[str, float] = {}
        print(f"Sweeping {len(q_names)} quantized tensors individually (q2_imatrix)...", flush=True)
        for idx, name in enumerate(q_names, 1):
            arr = raw_tensors[name]
            s_arr = stored(name, arr)
            imp = imatrix.get(name)
            deq = unstored(name, dequant_q2_lm(q2_lm_imatrix(s_arr, imp=imp), s_arr.shape), arr.shape)
            with torch.no_grad():
                param = dict(sys_mod.model.named_parameters())[name]
                param.copy_(torch.from_numpy(deq))
            sc = eval_subset(sys_mod, val_batches)
            delta = sc - fp32_score
            sensitivities[name] = delta
            with torch.no_grad():
                param.copy_(state_backup[name])
            print(f"  [{idx:02d}/{len(q_names)}] {name:46s} delta={delta:+.6f}", flush=True)

        # Compute exact slack against budget using a dry-run write (q2-only with reclaim)
        tmp_path = args.out.with_suffix(".dry.gguf")
        dry = write_custom_gguf(
            args.checkpoint,
            tmp_path,
            mode="dry_reclaim",
            imatrix=imatrix,
            q4_tensors=set(),
            reclaim=True,
            weights_tag="q2_repacked",
            voice=args.voice,
        )
        tmp_path.unlink(missing_ok=True)
        extra_bytes = args.budget_bytes - dry["bytes"]
        print(f"Dry reclaim-only size: {dry['bytes']} B, budget: {args.budget_bytes} B, slack: {extra_bytes} B", flush=True)

        chosen, used_bytes, gained = solve_repack_knapsack(q_names, raw_tensors, sensitivities, max(0, extra_bytes))
        q4_set = set(chosen)
        plan = {
            "budget_bytes": args.budget_bytes,
            "reclaim_bytes_saved": reclaim_bytes_saved,
            "dry_reclaim_bytes": dry["bytes"],
            "extra_bytes": extra_bytes,
            "used_upgrade_bytes": used_bytes,
            "fp32_val_score": round(fp32_score, 6),
            "reclaim_val_score": round(reclaim_score, 6),
            "reclaim_val_delta": round(reclaim_score - fp32_score, 6),
            "q8_tensors": sorted(Q8_TENSORS),
            "f16_tensors": sorted(F16_TENSORS),
            "q4_tensors": chosen,
            "sensitivity_sum_recovered": round(gained, 6),
            "sensitivities": {k: round(v, 6) for k, v in sorted(sensitivities.items(), key=lambda x: -x[1])},
        }
        if args.save_plan is not None:
            args.save_plan.parent.mkdir(parents=True, exist_ok=True)
            args.save_plan.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    info = write_custom_gguf(
        args.checkpoint,
        args.out,
        mode="q2_repacked",
        imatrix=imatrix,
        q4_tensors=q4_set,
        reclaim=True,
        weights_tag="q2_repacked",
        voice=args.voice,
    )
    assert info["bytes"] <= args.budget_bytes, f"repacked size {info['bytes']} exceeds budget {args.budget_bytes}"
    print(json.dumps({**info, "q4_tensors": sorted(q4_set)}, indent=2))


if __name__ == "__main__":
    main()
