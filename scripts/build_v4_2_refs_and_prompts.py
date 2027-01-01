#!/usr/bin/env python3
"""Build clean ~12-15s reference WAVs for `luroufan_girl` and `tw_spk_02`, plus a 600-sentence
leak-free modern conversational & tech English prompt bank for Apache-2.0 Qwen3-TTS-12Hz-1.7B-Base."""
from __future__ import annotations

import json
from pathlib import Path
import random
import re
import subprocess
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_v4_trunk import CS_TEST_SENTENCES, EN_TEST_SENTENCES

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data/v3_tw_base/manifests/train.jsonl"
OUT_DIR = ROOT / "data/v4_2_qwen"
REF_DIR = OUT_DIR / "refs"


def norm_en(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def clip_snr_score(wav: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(wav ** 2) + 1e-12))
    peak = float(np.max(np.abs(wav)) + 1e-12)
    # Estimate noise floor from quietest 10% frames (20ms)
    hop = 480
    if len(wav) < hop * 10:
        return -100.0
    frames = wav[: (len(wav) // hop) * hop].reshape(-1, hop)
    e = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    noise = float(np.percentile(e, 10))
    speech = float(np.percentile(e, 85))
    snr = 20.0 * np.log10((speech + 1e-8) / (noise + 1e-8))
    if peak >= 0.995 or rms < 0.02:
        snr -= 50.0
    return snr


def build_ref_wav(voice_id: str, out_name: str, rows: list[dict], target_sec: float = 12.5) -> dict:
    cands = []
    for r in rows:
        if r.get("voice_id") != voice_id:
            continue
        txt = r["text"].strip()
        if len(txt) < 10 or len(txt) > 26:
            continue
        if any(ch.isascii() and ch.isalnum() for ch in txt):
            continue
        ap = (MANIFEST.parent / r["audio"]).resolve()
        if not ap.is_file():
            continue
        wav, sr = sf.read(ap, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        dur = len(wav) / sr
        if not (2.4 <= dur <= 5.5):
            continue
        snr = clip_snr_score(wav)
        tw_p = float(r.get("tw_prob", 0.0))
        cands.append((tw_p * 10.0 + snr, snr, tw_p, dur, txt, str(ap), wav, sr))
    cands.sort(key=lambda x: -x[0])
    chosen = []
    tot = 0.0
    gap = np.zeros(int(24000 * 0.30), dtype=np.float32)
    pieces = []
    for item in cands:
        _sc, snr, tw_p, dur, txt, ap, wav, sr = item
        if sr != 24000:
            continue
        # Peak-normalize each piece slightly to match level
        pk = float(np.max(np.abs(wav)))
        if pk > 1e-4:
            wav = wav * (0.85 / pk)
        pieces.append(wav)
        pieces.append(gap)
        chosen.append({"audio": ap, "text": txt, "dur": round(dur, 2), "snr": round(snr, 1), "tw_prob": round(tw_p, 3)})
        tot += dur
        if tot >= target_sec or len(chosen) >= 4:
            break
    if not pieces:
        raise RuntimeError(f"no suitable reference clips found for {voice_id}")
    merged = np.concatenate(pieces[:-1])
    out_wav = REF_DIR / f"{out_name}_ref.wav"
    sf.write(out_wav, merged, 24000)
    ref_text = "".join(c["text"].rstrip("。！？") + "。" for c in chosen)
    return {
        "voice_id": voice_id,
        "ref_wav": str(out_wav),
        "ref_text": ref_text,
        "duration_s": round(len(merged) / 24000, 2),
        "clips": chosen,
    }


def generate_modern_en_prompts(count: int = 600, seed: int = 202704) -> list[str]:
    rng = random.Random(seed)
    # 1. Hand-crafted core modern conversational, question, contraction, and tech/daily sentences
    core = [
        "Hey everyone, thanks for jumping on the call a few minutes early.",
        "I'll share my screen in a second so we can walk through the slides together.",
        "Have you had a chance to try out the latest version of the app yet?",
        "It's honestly way faster than I expected, especially on older phones.",
        "Wait, can you hear me okay? My headphones might have disconnected.",
        "Yeah, you sound super clear now. Let's pick up where we left off.",
        "I grabbed an iced coffee from the corner shop before heading to the station.",
        "Do you want to grab lunch after the workshop wraps up around noon?",
        "Sure, let's check if that ramen place down the street still has seats.",
        "Don't forget to charge your laptop tonight because tomorrow's schedule is packed.",
        "We pushed a quick hotfix to production after spotting a weird caching bug.",
        "Could you double check the numbers on page four before we send the email?",
        "I'm working from home on Friday, so just ping me on Slack if anything comes up.",
        "What's the easiest way to connect this tablet to the office wireless network?",
        "Let's run one more quick benchmark and compare both latency numbers side by side.",
        "She mentioned the flight got delayed by forty minutes because of heavy rain.",
        "I didn't realize how much time we'd save by automating those weekly reports.",
        "Actually, that makes a lot more sense once you look at the full diagram.",
        "Can we move our standup to ten thirty tomorrow morning instead of nine?",
        "I've been listening to this great science podcast during my morning commute.",
        "Why does the battery drain so quickly whenever I turn on GPS navigation?",
        "Everything runs locally on your device, so nothing ever leaves your browser.",
        "That new dark theme looks really clean, though the sidebar font feels a bit small.",
        "Hold on, let me paste the exact link into the group chat right now.",
        "We're almost done testing the checkout flow on both Safari and Chrome.",
        "How long does it usually take to download a hundred megabyte update over LTE?",
        "I love how quiet the neighborhood gets right after the evening rush hour.",
        "Please restart the server once the database migration finishes running.",
        "You won't believe how smoothly this model handles mixed accents and fast speech.",
        "Let's bookmark that article and come back to it after dinner tonight.",
        "Are you bringing an umbrella? The forecast says there's a seventy percent chance of showers.",
        "No worries at all, we can easily adjust the timeline by a couple of days.",
        "Click the blue button in the top right corner to export your project as a zip file.",
        "I usually turn on noise cancellation whenever I study at a busy cafe.",
        "Is this seat taken, or is someone else sitting here with you?",
        "The camera focuses super fast in low light, which is awesome for night street photos.",
        "Let's take a five minute break and refill our water bottles before the next session.",
        "If the build keeps failing, try clearing the local cache and installing dependencies again.",
        "My favorite part of the trip was definitely watching the sunset by the harbor.",
        "Did you remember to lock the back door and switch off the kitchen lights?",
        "We should add a few more unit tests for edge cases like empty strings and emojis.",
        "Just hit refresh once the upload bar hits one hundred percent.",
        "Sometimes a short walk outside is all you need to solve a stubborn coding problem.",
        "What kind of music do you normally put on when you're trying to focus?",
        "The museum stays open until nine on Fridays, and admission is free for students.",
        "Let's keep the changelog concise so users can scan the key improvements quickly.",
        "I'm heading out to pick up groceries—do we need more eggs or oat milk?",
        "Oh, that explains why the audio sounded slightly clipped at high volume!",
        "Try lowering the microphone gain just a touch until the meter stays green.",
        "Our team shipped three major features this quarter without missing a single deadline.",
        "Would you rather take the express train or catch the shuttle bus outside?",
        "I accidentally closed twelve browser tabs at once, thank goodness for undo.",
        "Make sure you back up those raw recordings to an external drive tonight.",
        "The weather app says it's twenty-four degrees and breezy right now.",
        "Whenever you're ready, go ahead and click record and read the paragraph naturally.",
        "They redesigned the login page so it works cleanly with passkeys and face unlock.",
        "Do you think we should keep the tooltip text short or add a link to the docs?",
        "I had zero clue that shortcut existed—that's going to save me so much typing!",
        "Let's double check whether the microphone picked up the air conditioner hum.",
        "After three cups of espresso, I finally finished debugging the audio pipeline.",
    ]

    # 2. Combinatorial modern conversational, tech, travel, daily life, Q&A, numbers, and contractions
    openers = [
        "Hey,", "Honestly,", "Actually,", "By the way,", "Just so you know,",
        "Before we start,", "Quick question:", "Good news—", "No rush, but",
        "To be fair,", "In practice,", "Right now,", "Later today,", "This weekend,",
        "Next Monday,", "For the record,", "As expected,", "Wait a second,",
        "Sounds great—", "On the bright side,", "Long story short,", "Speaking of which,",
    ]
    subjects = [
        "our browser app", "the mobile client", "this voice model", "the backend service",
        "your laptop", "the team lead", "my coworker", "the design crew",
        "the new release", "the build server", "the local cache", "the search index",
        "the speech frontend", "that cloud endpoint", "our demo page", "the test suite",
        "the coffee machine", "the express train", "the weekend flight", "the weather forecast",
        "the new keyboard", "my phone battery", "the wireless router", "the audio interface",
        "that coding tutorial", "the hardware lab", "the student group", "the night market",
    ]
    actions_stmt = [
        "just finished syncing all the updated assets.",
        "runs noticeably smoother on Apple Silicon.",
        "dropped memory usage by nearly thirty percent.",
        "fixed a subtle timing bug in the decoder.",
        "now supports both English and Mandarin seamlessly.",
        "needs one quick review before we merge the pull request.",
        "works completely offline inside Chrome and Safari.",
        "uploaded the revised PDF slides to the shared folder.",
        "switched to a cleaner layout for small phone screens.",
        "kept stalling right after the login prompt.",
        "responded in under forty milliseconds during our test.",
        "turned out much clearer than the previous draft.",
        "stopped clipping after we added two decibels of headroom.",
        "should be ready to launch by Thursday afternoon.",
        "passed every single automated check on the first try.",
        "caught three tricky edge cases nobody noticed before.",
        "makes switching between dark and light mode effortless.",
        "cut our cold-start download size almost in half.",
        "sounds surprisingly natural even at faster speeds.",
        "handles numbers, dates, and URLs without stumbling.",
        "packed everything into a tiny standalone binary.",
        "saved us at least two hours of manual cleanup.",
        "finally cleared the backlog from last sprint.",
        "keeps track of every version tag automatically.",
        "lets you preview changes live before shipping.",
    ]
    questions = [
        "Did you already push the latest commit to the feature branch?",
        "Could you send over the updated spreadsheet before three o'clock?",
        "Should we schedule a quick sync with the product team tomorrow?",
        "Have you noticed any weird pops when switching between speakers?",
        "Where did you put the extra USB-C adapter from the conference room?",
        "Is the new firmware available for download on desktop yet?",
        "Can anyone reproduce that crash on the latest version of Firefox?",
        "What time are we meeting outside the subway exit tonight?",
        "Do we still need the fallback script once the migration wraps up?",
        "How much free disk space is left on the external SSD?",
        "Are you planning to join the hackathon this coming Saturday?",
        "Wouldn't it be cleaner to split that module into two smaller files?",
        "Which café near the station has decent outlets and quiet tables?",
        "Have we benchmarked single-thread latency on an older Intel Mac?",
        "Did the courier drop off the replacement monitor this morning?",
        "Should I keep the original audio clips or compress them to FLAC?",
        "Why is the DNS record still pointing at the staging server?",
        "Does your browser support relaxed SIMD out of the box?",
        "Are you free for a quick fifteen-minute chat right after lunch?",
        "Could you verify the checksum before uploading the release assets?",
    ]
    # Phoneme-rich pangram-like natural conversational sentences covering TH/DH/ZH/SH/CH/JH/NG/OY/AW/UH/ER
    phonetic_rich = [
        "Both brothers thought they should check those thick leather jackets before leaving.",
        "She usually chooses fresh cherries, ginger tea, and warm sourdough bread.",
        "George enjoyed watching the huge shiny bridge glow over the quiet harbor.",
        "Our joyful engineer measured each voltage surge with unusual precision.",
        "Please gather the shiny coins, sharp scissors, and blue notebooks together.",
        "Young hikers pushed through heavy fog to reach the southern ridge before dusk.",
        "Television shows from Asia often feature rich visual storytelling and sharp humor.",
        "Neither choice was perfect, yet both teams achieved something genuinely remarkable.",
        "Look at the smooth wooden table beside the yellow bookshelf in the corner.",
        "The chef squeezed fresh lemon juice over crispy shrimp and roasted garlic potatoes.",
        "We bought three juicy peaches, a dozen oysters, and some vanilla yogurt.",
        "Hearing genuine laughter echoing through the cozy bookstore made my whole day.",
        "The judge reviewed every shred of evidence carefully before reaching a decision.",
        "Think about whether this shortcut genuinely improves readability for future readers.",
        "Strong winds rattled the garage shutters all night until Thursday morning.",
        "I pushed a tiny patch that slashed startup time from five seconds to one point two.",
        "They chose a quiet booth near the window so they could hear each other clearly.",
        "Would you mind checking the usage graph around two forty-five p.m. yesterday?",
        "Royal blue jackets, brown leather boots, and wool scarves hung neatly by the door.",
        "A strange buzzing noise echoed from the projector whenever the slideshow changed.",
        "My cousin flies to Zurich next June for an international robotics conference.",
        "The author read chapter twelve aloud while gentle rain tapped against the glass.",
        "Check the exact zip code, apartment number, and street address twice before ordering.",
        "Healthy habits usually grow from small daily routines you actually enjoy keeping.",
        "Zero errors showed up after running six hundred randomized integration checks.",
    ]

    prompts = []
    seen = set()

    def add(s: str) -> None:
        s = " ".join(s.strip().split())
        ns = norm_en(s)
        if not ns or ns in seen:
            return
        seen.add(ns)
        prompts.append(s)

    for s in core + phonetic_rich + questions:
        add(s)

    # Number/time/percent/tech conversational lines
    tech_nouns = ["API", "GPU", "CPU", "URL", "SQL", "HTML", "CSS", "JSON", "CLI", "SDK", "RAM", "SSD", "DNS", "HTTP", "UTF-8", "WASM", "GGUF", "CSV"]
    num_templates = [
        "We hit {p} percent accuracy using only {m} megabytes of RAM on a single {hw} core.",
        "The next meeting starts at {h}:{mm} sharp, so please join link number {k} five minutes early.",
        "Version {v1}.{v2}.{v3} fixed {n} bugs and improved {tech} throughput by {x} times.",
        "Ticket #{tid} tracks the {tech} timeout happening whenever users upload files over {m} MB.",
        "Our cafe order comes to ${d}.{c:02d}—let's split it equally between {g} people.",
        "Between {y1} and {y2}, mobile traffic jumped from {p1}% to {p2}% across all regions.",
    ]
    for _ in range(90):
        t = rng.choice(num_templates)
        s = t.format(
            p=rng.randint(82, 99), m=rng.choice([2, 3, 4, 5, 8, 12, 16, 32, 64]),
            hw=rng.choice(["CPU", "GPU", "M4"]), h=rng.randint(1, 11),
            mm=rng.choice(["05", "10", "15", "20", "30", "45"]), k=rng.randint(1, 9),
            v1=rng.randint(1, 5), v2=rng.randint(0, 9), v3=rng.randint(0, 9),
            n=rng.randint(2, 18), tech=rng.choice(tech_nouns), x=round(rng.uniform(1.2, 4.5), 1),
            tid=rng.randint(104, 987), d=rng.randint(12, 85), c=rng.choice([0, 25, 50, 75, 90]),
            g=rng.randint(2, 5), y1=rng.randint(2019, 2023), y2=rng.randint(2024, 2026),
            p1=rng.randint(28, 49), p2=rng.randint(55, 89),
        )
        add(s)

    # Fill up to `count` with varied natural conversational combinations
    attempts = 0
    while len(prompts) < count and attempts < 5000:
        attempts += 1
        use_op = rng.random() < 0.72
        subj = rng.choice(subjects)
        act = rng.choice(actions_stmt)
        if use_op:
            op = rng.choice(openers)
            if op.endswith(":"):
                s = f"{op} {subj[0].upper()}{subj[1:]} {act}"
            elif op.endswith("—"):
                s = f"{op}{subj} {act}"
            else:
                s = f"{op} {subj} {act}"
        else:
            s = f"{subj[0].upper()}{subj[1:]} {act}"
        add(s)

    rng.shuffle(prompts)
    prompts = prompts[:count]

    # Strict zero-leakage check against ALL eval sets
    eval_texts = list(EN_TEST_SENTENCES) + list(CS_TEST_SENTENCES)
    for rel in ("data/eval_tw_20.txt", "data/eval_tw_pronunciation_review.txt"):
        fp = ROOT / rel
        if fp.is_file():
            eval_texts.extend(ln.strip() for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip())
    eval_norms = [norm_en(t) for t in eval_texts if norm_en(t)]
    for p_txt in prompts:
        np_txt = norm_en(p_txt)
        for ev_n in eval_norms:
            if len(ev_n) >= 12 and (ev_n in np_txt or np_txt in ev_n):
                raise RuntimeError(f"LEAKAGE DETECTED: {p_txt!r} overlaps {ev_n!r}")

    return prompts


def main() -> None:
    REF_DIR.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(ln) for ln in MANIFEST.read_text(encoding="utf-8").splitlines() if ln.strip()]
    refs = {
        "luroufan_girl": build_ref_wav("luroufan_girl", "luroufan_girl", rows, target_sec=12.5),
        "tw_spk_02": build_ref_wav("tw_spk_02", "luroufan_boy", rows, target_sec=12.5),
    }
    (REF_DIR / "refs.json").write_text(json.dumps(refs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for k, v in refs.items():
        print(f"REF {k}: {v['ref_wav']} ({v['duration_s']}s) -> {v['ref_text']}")

    prompts = generate_modern_en_prompts(count=600)
    # Filter through en-frontend to guarantee zero <unk>
    payload = "\n".join(json.dumps({"text": t}, ensure_ascii=False) for t in prompts) + "\n"
    proc = subprocess.run(
        [str(ROOT / "target/release/en-frontend"), "--batch-jsonl"],
        input=payload, capture_output=True, text=True, check=True,
    )
    clean_prompts = []
    phone_cov: set[str] = set()
    for t, ln in zip(prompts, proc.stdout.splitlines()):
        d = json.loads(ln)
        if "<unk>" in d["symbols"]:
            continue
        for s in d["symbols"]:
            if s.isupper():
                phone_cov.add(s)
        clean_prompts.append(t)

    assert len(clean_prompts) >= 580, f"too few clean prompts: {len(clean_prompts)}"
    assert len(phone_cov) == 39, f"missing ARPAbet phones: {len(phone_cov)}/39"
    out_p = OUT_DIR / "prompts_en_600.json"
    out_p.write_text(json.dumps(clean_prompts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(clean_prompts)} leak-free modern EN prompts covering {len(phone_cov)}/39 ARPAbet phones -> {out_p}")


if __name__ == "__main__":
    main()
