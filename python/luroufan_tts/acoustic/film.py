"""Self-contained ~126 KiB FiLM + Low-Rank voice adapter (`luroufan_film_v1`) for frozen trunks.

Attaches zero-initialized FiLM affine (`1 + gamma`, `beta`) and low-rank residual adapters
around a frozen `ChibiTTS` trunk so each voice is stored as a tiny `.film.gguf` file (~126 KiB in
`q8_0` 2D + `f16` 1D) and hot-swapped in memory without re-downloading the acoustic trunk.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .export_gguf import FILE_TYPES, Writer, q8_0, read_gguf
from .model import ChibiTTS, length_mask, rotary_table

FILM_ARCH = "luroufan_film_v1"
FILM_TYPE = "adapter"
FILM_VERSION = 1


@dataclass(frozen=True)
class FiLMConfig:
    channels: int = 192
    predictor_channels: int = 128
    encoder_layers: int = 4
    prosody_layers: int = 2
    acoustic_layers: int = 5
    harmonic_out_dim: int = 98
    noise_out_dim: int = 33
    encoder_rank: int = 16
    prosody_rank: int = 24
    acoustic_rank: int = 24
    vocoder_rank: int = 24

    @classmethod
    def from_model_config(cls, cfg) -> "FiLMConfig":
        harmonic_out_dim = cfg.cep_causal + cfg.cep_anti + cfg.hop // cfg.synth_hop
        noise_out_dim = cfg.noise_cep + cfg.hop // cfg.noise_hop
        return cls(
            channels=cfg.channels,
            predictor_channels=cfg.predictor_channels,
            encoder_layers=cfg.encoder_layers,
            prosody_layers=cfg.prosody_layers,
            acoustic_layers=cfg.acoustic_layers,
            harmonic_out_dim=harmonic_out_dim,
            noise_out_dim=noise_out_dim,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FiLMAffine(nn.Module):
    """Zero-initialized affine modulation: `(1 + gamma) * x + beta`."""

    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * (1.0 + self.gamma) + self.beta


class LowRankResidual(nn.Module):
    """Zero-initialized bottleneck residual `up(down(x))`."""

    def __init__(self, in_dim: int, out_dim: int, rank: int):
        super().__init__()
        self.down = nn.Linear(in_dim, rank, bias=False)
        self.up = nn.Linear(rank, out_dim, bias=False)
        nn.init.normal_(self.down.weight, std=1.0 / math.sqrt(max(in_dim, 1)))
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))


class FiLMVoiceAdapter(nn.Module):
    def __init__(self, config: FiLMConfig | None = None):
        super().__init__()
        self.config = c = config or FiLMConfig()

        self.token_voice_delta = nn.Parameter(torch.zeros(c.channels))
        self.frame_voice_delta = nn.Parameter(torch.zeros(c.channels))

        self.encoder_films = nn.ModuleList(FiLMAffine(c.channels) for _ in range(c.encoder_layers))
        self.encoder_lr = (
            nn.ModuleList(LowRankResidual(c.channels, c.channels, c.encoder_rank) for _ in range(c.encoder_layers))
            if c.encoder_rank > 0
            else None
        )

        self.duration_film = FiLMAffine(c.predictor_channels)
        self.duration_bias = nn.Parameter(torch.zeros(2))

        self.prosody_films = nn.ModuleList(FiLMAffine(c.channels) for _ in range(c.prosody_layers))
        self.prosody_lr = (
            nn.ModuleList(LowRankResidual(c.channels, c.channels, c.prosody_rank) for _ in range(c.prosody_layers))
            if c.prosody_rank > 0
            else None
        )
        self.prosody_out_film = FiLMAffine(c.channels)
        self.prosody_head_bias = nn.Parameter(torch.zeros(3))
        self.prosody_proj_film = FiLMAffine(c.channels)

        self.acoustic_films = nn.ModuleList(FiLMAffine(c.channels) for _ in range(c.acoustic_layers))
        self.acoustic_lr = (
            nn.ModuleList(LowRankResidual(c.channels, c.channels, c.acoustic_rank) for _ in range(c.acoustic_layers))
            if c.acoustic_rank > 0
            else None
        )
        self.acoustic_out_film = FiLMAffine(c.channels)
        self.vocoder_in_film = FiLMAffine(c.channels)

        self.harmonic_lr = LowRankResidual(c.channels, c.harmonic_out_dim, c.vocoder_rank) if c.vocoder_rank > 0 else None
        self.harmonic_bias = nn.Parameter(torch.zeros(c.harmonic_out_dim))
        self.noise_lr = LowRankResidual(c.channels, c.noise_out_dim, c.vocoder_rank) if c.vocoder_rank > 0 else None
        self.noise_bias = nn.Parameter(torch.zeros(c.noise_out_dim))


class FiLMTrunkWrapper(nn.Module):
    """Wraps a frozen `ChibiTTS` trunk + trainable `FiLMVoiceAdapter` for exact identity at init."""

    def __init__(self, trunk: ChibiTTS, adapter: FiLMVoiceAdapter, anchor_voice: int = 0):
        super().__init__()
        self.trunk = trunk
        self.adapter = adapter
        self.config = trunk.config
        self.anchor_voice = int(anchor_voice)
        for p in self.trunk.parameters():
            p.requires_grad_(False)
        self.trunk.eval()

    @staticmethod
    def _run_stack(stack, x, mask, films, lrs):
        keep = mask[..., None]
        table = rotary_table(x.shape[1], stack.width, x.device)
        for k, block in enumerate(stack.blocks):
            x = block(x, mask, table)
            y = films[k](x)
            if lrs is not None:
                y = y + lrs[k](x)
            x = y * keep
        return stack.norm(x) * keep

    def encode(self, tokens, stress, lengths):
        mask = length_mask(lengths, tokens.shape[1])
        v = torch.full((tokens.shape[0],), self.anchor_voice, dtype=torch.long, device=tokens.device)
        x = (
            self.trunk.tokens(tokens)
            + self.trunk.stress(stress)
            + self.trunk.voices(v)[:, None]
            + self.adapter.token_voice_delta
        ) * mask[..., None]
        h = self._run_stack(
            self.trunk.encoder,
            x,
            mask,
            self.adapter.encoder_films,
            self.adapter.encoder_lr,
        )
        return h, mask

    def duration(self, hidden, mask):
        d = self.trunk.duration
        x = d.conv1((hidden * mask[..., None]).transpose(1, 2)).transpose(1, 2)
        x = d.drop(d.norm1(F.gelu(x))) * mask[..., None]
        x = d.conv2(x.transpose(1, 2)).transpose(1, 2)
        x = d.drop(d.norm2(F.gelu(x)))
        x = self.adapter.duration_film(x)
        return (d.out(x) + self.adapter.duration_bias) * mask[..., None]

    def expand(self, hidden, durations, token_mask):
        v = torch.full((hidden.shape[0],), self.anchor_voice, dtype=torch.long, device=hidden.device)
        expanded, fmask, lengths = self.trunk.expand(hidden, durations, token_mask, v)
        expanded = (expanded + self.adapter.frame_voice_delta) * fmask[..., None]
        return expanded, fmask, lengths

    def predict_prosody(self, frames, frame_mask):
        h = self._run_stack(
            self.trunk.prosody_stack,
            frames,
            frame_mask,
            self.adapter.prosody_films,
            self.adapter.prosody_lr,
        )
        h = self.adapter.prosody_out_film(h) * frame_mask[..., None]
        pred = (self.trunk.prosody_head(h) + self.adapter.prosody_head_bias) * frame_mask[..., None]
        return h, pred

    def decode(self, prosody_hidden, condition, frame_mask):
        proj = self.adapter.prosody_proj_film(self.trunk.prosody_projection(condition))
        x = (prosody_hidden + proj) * frame_mask[..., None]
        h = self._run_stack(
            self.trunk.acoustic_stack,
            x,
            frame_mask,
            self.adapter.acoustic_films,
            self.adapter.acoustic_lr,
        )
        return self.adapter.acoustic_out_film(h) * frame_mask[..., None]

    def vocode(self, hidden, f0, lengths, noise=None, phase=None, harmonic_phase=None, return_components: bool = False):
        c = self.config
        voc = self.trunk.vocoder
        frames = hidden.shape[1]
        samples = frames * c.hop
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            hidden_f = self.adapter.vocoder_in_film(hidden.float())
            audible = length_mask(lengths * c.hop, samples)
            last = (lengths - 1).clamp_min(0)[:, None]
            h = voc.harmonic(hidden_f) + self.adapter.harmonic_bias
            if self.adapter.harmonic_lr is not None:
                h = h + self.adapter.harmonic_lr(hidden_f)
            split = c.cep_causal + c.cep_anti
            sub = voc._subframes(frames, lengths, voc.harmonic_steps)
            here, following = sub // voc.harmonic_steps, torch.minimum((sub + 1) // voc.harmonic_steps, last)
            causal = 0.5 * (voc._take(h[..., : c.cep_causal], here) + voc._take(h[..., : c.cep_causal], following)) * voc.causal_lifter
            anti = 0.5 * (voc._take(h[..., c.cep_causal : split], here) + voc._take(h[..., c.cep_causal : split], following)) * voc.anti_lifter
            causal = torch.cat((causal[..., :1] + h[..., split:].flatten(1).gather(1, sub)[..., None], causal[..., 1:]), dim=-1)
            from .model import cepstrum_response, pulse_train
            harmonic_response = cepstrum_response(causal, anti, c.synth_fft)
            if harmonic_phase is not None:
                harmonic_response = harmonic_response * torch.polar(torch.ones_like(harmonic_phase), harmonic_phase.float())

            n = voc.noise(hidden_f) + self.adapter.noise_bias
            if self.adapter.noise_lr is not None:
                n = n + self.adapter.noise_lr(hidden_f)
            sub_n = voc._subframes(frames, lengths, voc.noise_steps)
            shape = voc._take(n[..., : c.noise_cep], sub_n // voc.noise_steps) * voc.noise_lifter
            shape = torch.cat((shape[..., :1] + n[..., c.noise_cep :].flatten(1).gather(1, sub_n)[..., None], shape[..., 1:]), dim=-1)
            noise_response = cepstrum_response(shape, None, c.noise_fft)
            f0_f = f0.float().gather(1, torch.minimum(torch.arange(frames, device=f0.device)[None], last))
            pulses = pulse_train(f0_f, c.sample_rate, c.hop, c.harmonic_limit, phase) * audible
            if noise is None:
                noise = torch.randn(hidden_f.shape[0], samples, device=hidden_f.device)
            harmonic_wave = voc._shape(pulses, harmonic_response, c.synth_fft, c.synth_hop, voc.synth_window)
            noise_wave = voc._shape(noise * audible, noise_response, c.noise_fft, c.noise_hop, voc.noise_window)
            wave = (harmonic_wave + noise_wave) * audible
            if return_components:
                return wave, harmonic_wave * audible, noise_wave * audible
            return wave


class _FilmWriter(Writer):
    def tensor(self, name: str, array, kind: str = "f32"):
        if name in self.tensors:
            raise ValueError(f"tensor {name} given twice")
        arr = np.ascontiguousarray(np.asarray(array, np.float32))
        if not np.isfinite(arr).all():
            raise ValueError(f"tensor {name} contains non-finite values")
        if kind == "f32":
            raw = arr.astype("<f4").tobytes()
        elif kind == "f16":
            raw = arr.astype("<f2").tobytes()
        elif kind == "q8":
            if arr.size % 32:
                raise ValueError(f"{name}: numel {arr.size} not divisible by 32")
            raw = q8_0(arr).tobytes()
        else:
            raise ValueError(f"unsupported tensor kind {kind!r} for {name}")
        self.tensors[name] = (list(arr.shape), kind, raw)


def export_film_gguf(
    adapter: FiLMVoiceAdapter,
    out_path: Path | str,
    *,
    voice_name: str,
    anchor_voice: int = 0,
    quant: str = "q8_0",
    trunk_sha256: str = "",
) -> dict[str, Any]:
    """Export a `FiLMVoiceAdapter` as a compact self-contained `.film.gguf` file."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    w = _FilmWriter()
    w.key("general.architecture", "str", FILM_ARCH)
    w.key("general.type", "str", FILM_TYPE)
    w.key("general.name", "str", voice_name)
    w.key("general.license", "str", "Apache-2.0")
    w.key("general.file_type", "u32", FILE_TYPES["q8" if quant == "q8_0" else quant])
    w.key("film.version", "u32", FILM_VERSION)
    w.key("film.voice", "str", voice_name)
    w.key("film.anchor_voice", "u32", int(anchor_voice))
    w.key("film.config_json", "str", json.dumps(adapter.config.to_dict()))
    for k, v in adapter.config.to_dict().items():
        w.key(f"film.{k}", "u32", int(v))
    if trunk_sha256:
        w.key("film.trunk_sha256", "str", trunk_sha256)

    sd = {k: v.detach().float().cpu().numpy() for k, v in adapter.state_dict().items()}
    for name in sorted(sd):
        arr = sd[name]
        is_2d = arr.ndim == 2
        if is_2d and quant == "q8_0" and arr.size % 32 == 0:
            kind = "q8"
        elif quant in ("q8_0", "f16"):
            kind = "f16"
        else:
            kind = "f32"
        w.tensor(name, arr, kind)
    w.write(out)

    keys, tensors = read_gguf(out)
    assert keys["general.architecture"] == FILM_ARCH
    assert len(tensors) == len(sd)
    return {
        "path": str(out),
        "bytes": out.stat().st_size,
        "params": sum(int(v.size) for v in sd.values()),
        "tensors": len(tensors),
        "voice": voice_name,
        "quant": quant,
    }


def load_film_gguf(path: Path | str) -> tuple[FiLMVoiceAdapter, dict[str, Any]]:
    """Read back a `.film.gguf` into a `FiLMVoiceAdapter` (dequantizing q8_0/f16 -> fp32)."""
    keys, tensors = read_gguf(Path(path))
    if keys.get("general.architecture") != FILM_ARCH:
        raise ValueError(f"unexpected film architecture: {keys.get('general.architecture')!r}")
    cfg = FiLMConfig(**json.loads(keys["film.config_json"]))
    adapter = FiLMVoiceAdapter(cfg)
    sd: dict[str, torch.Tensor] = {}
    q8_dt = np.dtype([("d", "<f2"), ("qs", "i1", 32)])
    for name, (shape, kind, raw) in tensors.items():
        if kind == "f32":
            arr = np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
        elif kind == "f16":
            arr = np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape).copy()
        elif kind == "q8":
            blks = np.frombuffer(raw, dtype=q8_dt)
            arr = (blks["d"].astype(np.float32)[:, None] * blks["qs"].astype(np.float32)).reshape(shape).copy()
        else:
            raise ValueError(f"unsupported tensor kind {kind!r} in film gguf")
        sd[name] = torch.from_numpy(arr)
    adapter.load_state_dict(sd, strict=True)
    return adapter, keys
