//! Pure `chibi-runtime` WebAssembly module for `luroufan-tts` v4:
//! Bilingual Taiwan ZH + English (`zh-en-l1-1`) frontend + frozen `chibi-tts` trunk + `~96 KiB` `.film.gguf` voice adapters.
//! Zero `jieba`, zero `OpenCC`, zero `lexicon.bin`. Backward-compatible with legacy 72-symbol `zh-l1-1` trunks.

use chibi_core::memory;
use chibi_tts::film::FilmAdapter;
use chibi_tts::model::{Model, Options};
use luroufan_yomi::bilingual::BilingualFrontend;
use wasm_bindgen::prelude::*;

fn js_err(message: impl AsRef<str>) -> JsError {
    JsError::new(message.as_ref())
}

#[wasm_bindgen]
pub fn wasm_memory() -> JsValue {
    wasm_bindgen::memory()
}

#[wasm_bindgen]
pub fn reserve(length: usize) -> Result<usize, JsError> {
    memory::reserve(length).map_err(js_err)
}

#[wasm_bindgen]
pub struct Speech {
    audio: Vec<f32>,
    durations: Vec<u32>,
    f0: Vec<f32>,
}

#[wasm_bindgen]
impl Speech {
    pub fn audio(&self) -> Vec<f32> {
        self.audio.clone()
    }

    pub fn durations(&self) -> Vec<u32> {
        self.durations.clone()
    }

    pub fn f0(&self) -> Vec<f32> {
        self.f0.clone()
    }
}

#[wasm_bindgen]
pub struct LuroufanEngine {
    frontend: Option<BilingualFrontend>,
    voices: Vec<Model<'static>>,
    films: Vec<FilmAdapter>,
}

impl Default for LuroufanEngine {
    fn default() -> Self {
        Self::new()
    }
}

fn map_symbols(voice: &Model<'_>, symbols: &[String]) -> Result<Vec<usize>, JsError> {
    symbols
        .iter()
        .map(|s| {
            voice
                .config
                .symbols
                .iter()
                .position(|k| k == s)
                .ok_or_else(|| js_err(format!("unknown symbol {s}")))
        })
        .collect()
}

#[wasm_bindgen]
impl LuroufanEngine {
    #[wasm_bindgen(constructor)]
    pub fn new() -> LuroufanEngine {
        LuroufanEngine {
            frontend: None,
            voices: Vec::new(),
            films: Vec::new(),
        }
    }

    /// Loads the Taiwan-native `luroufan-yomi` GGUF frontend model (paired with pure-Rust `en_frontend`).
    pub fn load_yomi(&mut self, gguf: &[u8]) -> Result<(), JsError> {
        self.frontend = Some(BilingualFrontend::from_yomi_bytes(gguf).map_err(js_err)?);
        Ok(())
    }

    /// Loads the `chibi-tts` voice/trunk GGUF previously copied into `reserve(len)`.
    pub fn load_voice(&mut self) -> Result<usize, JsError> {
        let bytes = memory::take_reserved().ok_or_else(|| js_err("call reserve first"))?;
        let file = chibi_core::gguf::read(bytes).map_err(js_err)?;
        self.voices.push(Model::new(&file).map_err(js_err)?);
        Ok(self.voices.len() - 1)
    }

    /// Loads a compact `~96 KiB` `.film.gguf` voice adapter into memory for `< 0.1 ms` voice switching.
    pub fn load_film(&mut self, gguf: &[u8]) -> Result<usize, JsError> {
        let adapter = FilmAdapter::from_bytes(gguf).map_err(js_err)?;
        self.films.push(adapter);
        Ok(self.films.len() - 1)
    }

    /// Splits and converts Traditional Chinese, English, or code-switched text to JSON sentences:
    /// `[{symbols, tones, pinyin, symbol_spans, language, default_speed}]`.
    pub fn read(&self, text: &str) -> Result<String, JsError> {
        let fe = self.frontend.as_ref().ok_or_else(|| js_err("call load_yomi first"))?;
        let sentences = fe.frontend_sentences(text);
        serde_json::to_string(&sentences).map_err(|e| js_err(e.to_string()))
    }

    /// Synthesizes one sentence emitted by `read` directly on a trunk/voice GGUF.
    #[allow(clippy::too_many_arguments)]
    pub fn speak(
        &self,
        symbols: Vec<String>,
        tones: &[u8],
        model: usize,
        who: usize,
        speed: f32,
        pitch_shift: f32,
        seed: u32,
    ) -> Result<Speech, JsError> {
        let voice = self.voices.get(model).ok_or_else(|| js_err("call load_voice first"))?;
        let ids = map_symbols(voice, &symbols)?;
        let tones: Vec<usize> = tones.iter().map(|&t| usize::from(t)).collect();
        let options = Options {
            voice: who,
            speed,
            pitch_shift,
            pitch_range: 1.0,
            seed,
        };
        let out = voice
            .synthesize::<String>(&ids, &tones, &options, None, None, Ok)
            .map_err(js_err)?;
        Ok(Speech {
            audio: out.audio,
            durations: out.durations.iter().map(|&d| d as u32).collect(),
            f0: out.f0,
        })
    }

    /// Synthesizes one sentence emitted by `read` using a frozen trunk model + `.film.gguf` voice adapter.
    #[allow(clippy::too_many_arguments)]
    pub fn speak_with_film(
        &self,
        symbols: Vec<String>,
        tones: &[u8],
        model: usize,
        film: usize,
        speed: f32,
        pitch_shift: f32,
        seed: u32,
    ) -> Result<Speech, JsError> {
        let voice = self.voices.get(model).ok_or_else(|| js_err("call load_voice first"))?;
        let adapter = self.films.get(film).ok_or_else(|| js_err("call load_film first"))?;
        let ids = map_symbols(voice, &symbols)?;
        let tones: Vec<usize> = tones.iter().map(|&t| usize::from(t)).collect();
        let options = Options {
            voice: adapter.anchor_voice,
            speed,
            pitch_shift,
            pitch_range: 1.0,
            seed,
        };
        let out = voice
            .synthesize_with_film::<String>(&ids, &tones, &options, Some(adapter), None, None, Ok)
            .map_err(js_err)?;
        Ok(Speech {
            audio: out.audio,
            durations: out.durations.iter().map(|&d| d as u32).collect(),
            f0: out.f0,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.voices.first().map_or(24_000, |v| v.config.sample_rate as u32)
    }

    pub fn hop(&self) -> u32 {
        self.voices.first().map_or(256, |v| v.config.hop as u32)
    }
}
