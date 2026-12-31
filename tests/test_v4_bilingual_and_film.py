"""Unit tests for v4 bilingual `zh-en-l1-1` model, warm-start expansion, and ~126 KiB FiLM adapters."""
from __future__ import annotations

from pathlib import Path
import torch

from luroufan_tts.acoustic import config as checkpoint
from luroufan_tts.acoustic.bilingual import (
    ZH_EN_LAYOUT,
    ZH_EN_PITCH_VALUES,
    ZH_EN_SYMBOLS,
    expand_zh_state_dict_to_zh_en,
    zh_en_identity,
)
from luroufan_tts.acoustic.config import Config
from luroufan_tts.acoustic.export_gguf import convert_checkpoint
from luroufan_tts.acoustic.film import (
    FiLMConfig,
    FiLMTrunkWrapper,
    FiLMVoiceAdapter,
    export_film_gguf,
    load_film_gguf,
)
from luroufan_tts.acoustic.model import ChibiTTS


def test_zh_to_zh_en_warm_start_preserves_mandarin_outputs():
    cfg = Config(voices=("luroufan_girl", "tw_spk_01"))
    zh_model = ChibiTTS(cfg).eval()
    zh_en_sd = expand_zh_state_dict_to_zh_en(zh_model.state_dict(), num_voices=2)
    bi_model = ChibiTTS(cfg, input_layout=ZH_EN_LAYOUT).eval()
    bi_model.load_state_dict(zh_en_sd)

    tokens = torch.tensor([[1, 13, 34, 5, 20, 40, 2]])
    stress = torch.tensor([[0, 0, 1, 0, 0, 4, 0]])
    lengths = torch.tensor([7])
    voices = torch.tensor([0])
    with torch.no_grad():
        h_zh, m_zh = zh_model.encode(tokens, stress, lengths, voices)
        h_bi, m_bi = bi_model.encode(tokens, stress, lengths, voices)
    assert torch.equal(m_zh, m_bi)
    assert (h_zh - h_bi).abs().max().item() == 0.0


def test_zh_en_gguf_export_round_trip(tmp_path: Path):
    cfg = Config(voices=("luroufan_girl", "en_spk_01"))
    bi_model = ChibiTTS(cfg, input_layout=ZH_EN_LAYOUT).eval()
    ident = {
        "name": "luroufan-v4-test",
        "version": "4.0.0",
        "license": "Apache-2.0",
        "source": {"repository": "https://github.com/Jakevin/luroufan-tts", "commit": "test"},
        "data": [{"name": "test"}],
        "input": zh_en_identity(),
    }
    ckpt_dir = tmp_path / "ckpt"
    checkpoint.save(ckpt_dir, bi_model, ident, step=1)
    loaded_cfg, loaded_card = checkpoint.read(ckpt_dir)
    assert loaded_card["input"]["layout"] == ZH_EN_LAYOUT
    assert loaded_card["input"]["pitch_values"] == ZH_EN_PITCH_VALUES
    assert len(loaded_card["input"]["symbols"]) == len(ZH_EN_SYMBOLS) == 111

    out_gguf = tmp_path / "bilingual-q8.gguf"
    info = convert_checkpoint(ckpt_dir, out_gguf, weights="q8", voice="luroufan_girl")
    assert info["bytes"] > 1_000_000
    assert info["voices"] == ["luroufan_girl"]


def test_film_adapter_zero_init_identity_and_gguf_size(tmp_path: Path):
    cfg = Config(voices=("trunk_anchor",))
    trunk = ChibiTTS(cfg, input_layout=ZH_EN_LAYOUT).eval()
    fcfg = FiLMConfig.from_model_config(cfg)
    adapter = FiLMVoiceAdapter(fcfg).eval()
    wrapper = FiLMTrunkWrapper(trunk, adapter, anchor_voice=0).eval()

    tokens = torch.tensor([[1, 72, 100, 5, 13, 34, 2]])
    stress = torch.tensor([[0, 0, 7, 0, 0, 1, 0]])
    lengths = torch.tensor([7])
    voices = torch.tensor([0])
    durs = torch.tensor([[1, 3, 5, 1, 3, 5, 1]])
    with torch.no_grad():
        h0, m0 = trunk.encode(tokens, stress, lengths, voices)
        h1, m1 = wrapper.encode(tokens, stress, lengths)
        assert (h0 - h1).abs().max().item() == 0.0
        f0, fm0, fl0 = trunk.expand(h0, durs, m0, voices)
        f1, fm1, fl1 = wrapper.expand(h1, durs, m1)
        assert (f0 - f1).abs().max().item() == 0.0
        ph0, pr0 = trunk.predict_prosody(f0, fm0)
        ph1, pr1 = wrapper.predict_prosody(f1, fm1)
        assert (pr0 - pr1).abs().max().item() == 0.0
        c0 = trunk.hard_prosody(pr0)
        ac0 = trunk.decode(ph0, c0, fm0)
        ac1 = wrapper.decode(ph1, c0, fm1)
        assert (ac0 - ac1).abs().max().item() == 0.0

    # Export and reload .film.gguf; check compact size (~120-160 KiB)
    film_path = tmp_path / "luroufan_girl.film.gguf"
    meta = export_film_gguf(adapter, film_path, voice_name="luroufan_girl", anchor_voice=0, quant="q8_0")
    assert 90_000 <= meta["bytes"] <= 180_000, f"unexpected film size: {meta['bytes']} B"
    reloaded, keys = load_film_gguf(film_path)
    assert keys["film.voice"] == "luroufan_girl"
    assert sum(p.numel() for p in reloaded.parameters()) == meta["params"]
