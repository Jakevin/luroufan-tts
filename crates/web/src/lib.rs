//! Pure `chibi-runtime` WebAssembly module for `luroufan-tts` v2:
//! Taiwan-native `luroufan-yomi` frontend + 4.5M `chibi-tts` voice model.
//! Zero `jieba`, zero `OpenCC`, zero `lexicon.bin`.

use chibi_core::memory;
use chibi_tts::model::{Model, Options};
use luroufan_yomi::{LuroufanFrontend, symbol_id};
use wasm_bindgen::prelude::*;

const MAX_CHARS: usize = 60;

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
    frontend: Option<LuroufanFrontend>,
    voices: Vec<Model<'static>>,
}

impl Default for LuroufanEngine {
    fn default() -> Self {
        Self::new()
    }
}

#[wasm_bindgen]
impl LuroufanEngine {
    #[wasm_bindgen(constructor)]
    pub fn new() -> LuroufanEngine {
        LuroufanEngine {
            frontend: None,
            voices: Vec::new(),
        }
    }

    /// Loads the Taiwan-native `luroufan-yomi` GGUF frontend model.
    pub fn load_yomi(&mut self, gguf: &[u8]) -> Result<(), JsError> {
        self.frontend = Some(LuroufanFrontend::from_bytes(gguf).map_err(js_err)?);
        Ok(())
    }

    /// Loads the `chibi-tts` voice GGUF previously copied into `reserve(len)`.
    pub fn load_voice(&mut self) -> Result<usize, JsError> {
        let bytes = memory::take_reserved().ok_or_else(|| js_err("call reserve first"))?;
        let file = chibi_core::gguf::read(bytes).map_err(js_err)?;
        self.voices.push(Model::new(&file).map_err(js_err)?);
        Ok(self.voices.len() - 1)
    }

    /// Splits and converts Traditional Chinese text to JSON sentences: `[{symbols, tones, pinyin, symbol_spans}]`.
    pub fn read(&self, text: &str) -> Result<String, JsError> {
        let fe = self.frontend.as_ref().ok_or_else(|| js_err("call load_yomi first"))?;
        let sentences = fe.frontend_sentences(text, MAX_CHARS);
        serde_json::to_string(&sentences).map_err(|e| js_err(e.to_string()))
    }

    /// Synthesizes one sentence emitted by `read`.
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
        let ids = symbols
            .iter()
            .map(|s| symbol_id(s).map(usize::from).ok_or_else(|| js_err(format!("unknown symbol {s}"))))
            .collect::<Result<Vec<_>, _>>()?;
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

    pub fn sample_rate(&self) -> u32 {
        self.voices.first().map_or(24_000, |v| v.config.sample_rate as u32)
    }

    pub fn hop(&self) -> u32 {
        self.voices.first().map_or(256, |v| v.config.hop as u32)
    }
}
