//! Pure-Rust Taiwan bilingual (`zh-en-l1-1`) sentence router combining Taiwan-native
//! `luroufan-yomi` with `en_frontend` (CMUdict + homograph disambiguation + weak forms).
//!
//! Emits the append-only 111-symbol, 9-pitch/stress stream:
//! - Taiwan Mandarin tones stay in `1..=5` (`0` for initials, breaks, punctuation, specials).
//! - English ARPAbet vowel stresses (`1..=3`) shift by `+5` into `6..=8`.
//! - `#1` marks English word boundaries and ZH/EN script transitions; `#2` is kept for `、` / `：`.

use en_frontend::EnFrontend;
use serde::{Deserialize, Serialize};

use crate::{LuroufanFrontend, TextSpan, splitter};

pub const MAX_CHARS_ZH: usize = 60;
pub const MAX_CHARS_EN: usize = 180;
pub const MAX_CHARS_CS: usize = 120;

pub const ZH_EN_EN_STRESS_OFFSET: u8 = 5;

pub const CALIBRATED_SPEED_ZH: f32 = 0.98;
pub const CALIBRATED_SPEED_EN: f32 = 0.92;
pub const CALIBRATED_SPEED_CS: f32 = 0.95;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CalibratedLanguage {
    Zh,
    En,
    Cs,
}

impl CalibratedLanguage {
    pub const fn code(self) -> &'static str {
        match self {
            Self::Zh => "zh",
            Self::En => "en",
            Self::Cs => "cs",
        }
    }

    pub const fn default_speed(self) -> f32 {
        match self {
            Self::Zh => CALIBRATED_SPEED_ZH,
            Self::En => CALIBRATED_SPEED_EN,
            Self::Cs => CALIBRATED_SPEED_CS,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BilingualSentence {
    pub symbols: Vec<String>,
    pub tones: Vec<u8>,
    pub pinyin: Vec<String>,
    pub symbol_spans: Vec<Option<TextSpan>>,
    pub language: String,
    pub default_speed: f32,
}

#[inline]
fn is_hanzi_char(c: char) -> bool {
    matches!(c as u32, 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF)
}

#[inline]
fn is_punct_symbol(sym: &str) -> bool {
    matches!(sym, "," | "." | "?" | "!" | "—" | "…" | "#2")
}

#[inline]
fn is_break_symbol(sym: &str) -> bool {
    matches!(sym, "#1" | "#2")
}

#[inline]
fn is_non_phone(sym: &str) -> bool {
    matches!(
        sym,
        "<pad>" | "<bos>" | "<eos>" | "<sp>" | "#1" | "#2" | "," | "." | "?" | "!" | "—" | "…"
    )
}

/// Classifies `text` into Taiwan Mandarin (`Zh`), English (`En`), or code-switched (`Cs`).
pub fn detect_language(text: &str) -> CalibratedLanguage {
    let mut has_zh = false;
    let mut has_en = false;
    for ch in text.chars() {
        if is_hanzi_char(ch) {
            has_zh = true;
        } else if ch.is_ascii_alphabetic() {
            has_en = true;
        }
        if has_zh && has_en {
            return CalibratedLanguage::Cs;
        }
    }
    if has_en {
        CalibratedLanguage::En
    } else {
        CalibratedLanguage::Zh
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RunKind {
    Zh,
    En,
    Punct,
}

struct RunSlice {
    kind: RunKind,
    text: String,
    char_start: usize,
    utf16_start: usize,
}

fn cjk_punct_sym(ch: char) -> Option<&'static str> {
    match ch {
        '，' | '；' | ',' | ';' => Some(","),
        '。' => Some("."),
        '？' | '?' => Some("?"),
        '！' | '!' => Some("!"),
        '—' => Some("—"),
        '…' => Some("…"),
        '、' => Some("#2"),
        '：' | ':' => Some("…"),
        _ => None,
    }
}

/// Split a code-switched sentence into ordered `Zh`, `En`, and `Punct` spans.
/// Preserves ASCII periods/colons inside numbers/times/ratios/acronyms (e.g. `3.14`, `12:30`, `Wi-Fi`).
fn split_cs_runs(text: &str) -> Vec<RunSlice> {
    let chars: Vec<char> = text.chars().collect();
    let mut char_offsets = Vec::with_capacity(chars.len() + 1);
    let mut utf16_offsets = Vec::with_capacity(chars.len() + 1);
    let mut c_off = 0usize;
    let mut u_off = 0usize;
    for &ch in &chars {
        char_offsets.push(c_off);
        utf16_offsets.push(u_off);
        c_off += 1;
        u_off += ch.len_utf16();
    }
    char_offsets.push(c_off);
    utf16_offsets.push(u_off);

    let mut runs: Vec<RunSlice> = Vec::new();
    let push_ch = |runs: &mut Vec<RunSlice>, kind: RunKind, idx: usize| {
        let ch = chars[idx];
        if let Some(last) = runs.last_mut()
            && last.kind == kind
            && kind != RunKind::Punct
        {
            last.text.push(ch);
            return;
        }
        runs.push(RunSlice {
            kind,
            text: ch.to_string(),
            char_start: char_offsets[idx],
            utf16_start: utf16_offsets[idx],
        });
    };

    let mut active: Option<RunKind> = None;
    for (i, &ch) in chars.iter().enumerate() {
        let prev = if i > 0 { Some(chars[i - 1]) } else { None };
        let next = chars.get(i + 1).copied();

        if is_hanzi_char(ch) {
            push_ch(&mut runs, RunKind::Zh, i);
            active = Some(RunKind::Zh);
        } else if ch.is_ascii_alphabetic() {
            push_ch(&mut runs, RunKind::En, i);
            active = Some(RunKind::En);
        } else if ch.is_ascii_digit() {
            // Keep numbers attached to adjacent English (e.g. "GPT-4") or default to Taiwan TN.
            let kind = match active {
                Some(RunKind::En) => RunKind::En,
                _ => RunKind::Zh,
            };
            push_ch(&mut runs, kind, i);
            active = Some(kind);
        } else if ch == '-' || ch == '\'' || ch == '’' {
            if matches!(prev, Some(p) if p.is_ascii_alphanumeric())
                && matches!(next, Some(n) if n.is_ascii_alphanumeric())
            {
                let kind = if prev.is_some_and(|p| p.is_ascii_alphabetic())
                    || next.is_some_and(|n| n.is_ascii_alphabetic())
                {
                    RunKind::En
                } else {
                    RunKind::Zh
                };
                push_ch(&mut runs, kind, i);
                active = Some(kind);
            } else if ch == '-' {
                push_ch(&mut runs, RunKind::Zh, i);
            }
        } else if ch == '.' || ch == ':' {
            let between_digits = matches!(prev, Some(p) if p.is_ascii_digit())
                && matches!(next, Some(n) if n.is_ascii_digit());
            if between_digits {
                let kind = active.unwrap_or(RunKind::Zh);
                push_ch(&mut runs, kind, i);
            } else if let Some(sym) = cjk_punct_sym(ch).or(if ch == '.' { Some(".") } else { None }) {
                runs.push(RunSlice {
                    kind: RunKind::Punct,
                    text: sym.to_string(),
                    char_start: char_offsets[i],
                    utf16_start: utf16_offsets[i],
                });
                active = None;
            }
        } else if let Some(sym) = cjk_punct_sym(ch) {
            runs.push(RunSlice {
                kind: RunKind::Punct,
                text: sym.to_string(),
                char_start: char_offsets[i],
                utf16_start: utf16_offsets[i],
            });
            active = None;
        } else if ch.is_whitespace() {
            if active == Some(RunKind::En) {
                if let Some(last) = runs.last_mut()
                    && last.kind == RunKind::En
                {
                    last.text.push(' ');
                }
            }
        }
    }
    runs
}

#[inline]
fn convert_en_span(span: en_frontend::TextSpan, char_offset: usize, utf16_offset: usize) -> TextSpan {
    TextSpan {
        char_start: span.char_start + char_offset,
        char_end: span.char_end + char_offset,
        utf16_start: span.utf16_start + utf16_offset,
        utf16_end: span.utf16_end + utf16_offset,
    }
}

/// Appends English ARPAbet tokens from `en_frontend`, inserting `#1` at every English word boundary
/// (matching `mili-tts v0.3.1` `web/wasm/src/bilingual.rs`) and shifting vowel stress `1..=3` -> `6..=8`.
fn append_en_inner(
    en: &EnFrontend,
    run_text: &str,
    char_offset: usize,
    utf16_offset: usize,
    symbols: &mut Vec<String>,
    tones: &mut Vec<u8>,
    symbol_spans: &mut Vec<Option<TextSpan>>,
    arpa_out: &mut Vec<String>,
) {
    let fo = en.frontend(run_text);
    if fo.symbols.len() <= 2 {
        return;
    }
    let mut prev_span: Option<en_frontend::TextSpan> = None;
    for ((sym, &st), &sp) in fo
        .symbols
        .iter()
        .zip(fo.stress.iter())
        .zip(fo.spans.iter())
        .skip(1)
        .take(fo.symbols.len() - 2)
    {
        let mapped_span = sp.map(|s| convert_en_span(s, char_offset, utf16_offset));
        if is_punct_symbol(sym) {
            if sym != "#2" {
                while symbols.last().is_some_and(|s| is_break_symbol(s)) {
                    symbols.pop();
                    tones.pop();
                    symbol_spans.pop();
                }
            }
            if symbols.last().map(|s| s.as_str()) != Some(sym.as_str()) {
                symbols.push(sym.clone());
                tones.push(0);
                symbol_spans.push(mapped_span);
            }
            prev_span = None;
            continue;
        }
        if is_break_symbol(sym) {
            if symbols.last().is_some_and(|s| !is_non_phone(s)) {
                symbols.push(sym.clone());
                tones.push(0);
                symbol_spans.push(None);
            }
            prev_span = None;
            continue;
        }
        let is_ph = !is_non_phone(sym) && sym != "<unk>";
        if is_ph {
            let need_word_break = match prev_span {
                Some(prev) => sp != Some(prev),
                None => symbols.last().is_some_and(|s| !is_non_phone(s)),
            };
            if need_word_break {
                symbols.push("#1".to_string());
                tones.push(0);
                symbol_spans.push(None);
            }
        }
        let mapped_tone = if st > 0 { st + ZH_EN_EN_STRESS_OFFSET } else { 0 };
        symbols.push(sym.clone());
        tones.push(mapped_tone);
        symbol_spans.push(mapped_span);
        prev_span = if is_ph { sp } else { None };
    }
    arpa_out.extend(fo.arpa);
}

pub struct BilingualFrontend {
    zh: LuroufanFrontend,
    en: EnFrontend,
}

impl BilingualFrontend {
    pub fn from_yomi_bytes(gguf: &[u8]) -> Result<Self, String> {
        Ok(Self {
            zh: LuroufanFrontend::from_bytes(gguf)?,
            en: EnFrontend::new(),
        })
    }

    pub fn zh_frontend(&self) -> &LuroufanFrontend {
        &self.zh
    }

    pub fn en_frontend(&self) -> &EnFrontend {
        &self.en
    }

    /// Converts one sentence (pure ZH, pure EN, or code-switched) into `zh-en-l1-1`.
    pub fn read_one(&self, text: &str) -> BilingualSentence {
        let lang = detect_language(text);
        match lang {
            CalibratedLanguage::Zh => {
                let fo = self.zh.read_one(text);
                BilingualSentence {
                    symbols: fo.symbols,
                    tones: fo.tones,
                    pinyin: fo.pinyin,
                    symbol_spans: fo.symbol_spans,
                    language: "zh".to_string(),
                    default_speed: CALIBRATED_SPEED_ZH,
                }
            }
            CalibratedLanguage::En => {
                let mut symbols = vec!["<bos>".to_string()];
                let mut tones = vec![0u8];
                let mut spans = vec![None];
                let mut arpa = Vec::new();
                append_en_inner(&self.en, text, 0, 0, &mut symbols, &mut tones, &mut spans, &mut arpa);
                while symbols.last().is_some_and(|s| is_break_symbol(s)) {
                    symbols.pop();
                    tones.pop();
                    spans.pop();
                }
                if symbols.iter().any(|s| !is_non_phone(s)) {
                    symbols.push("<eos>".to_string());
                    tones.push(0);
                    spans.push(None);
                    BilingualSentence {
                        symbols,
                        tones,
                        pinyin: arpa,
                        symbol_spans: spans,
                        language: "en".to_string(),
                        default_speed: CALIBRATED_SPEED_EN,
                    }
                } else {
                    BilingualSentence {
                        symbols: Vec::new(),
                        tones: Vec::new(),
                        pinyin: Vec::new(),
                        symbol_spans: Vec::new(),
                        language: "en".to_string(),
                        default_speed: CALIBRATED_SPEED_EN,
                    }
                }
            }
            CalibratedLanguage::Cs => self.read_code_switched(text),
        }
    }

    fn read_code_switched(&self, text: &str) -> BilingualSentence {
        let runs = split_cs_runs(text);
        let mut symbols: Vec<String> = vec!["<bos>".to_string()];
        let mut tones: Vec<u8> = vec![0];
        let mut pinyin: Vec<String> = Vec::new();
        let mut spans: Vec<Option<TextSpan>> = vec![None];
        let mut prev_was_phone = false;
        let mut prev_lang: Option<RunKind> = None;

        for run in runs {
            match run.kind {
                RunKind::Punct => {
                    let psym = run.text.as_str();
                    if !prev_was_phone && psym == "#2" {
                        continue;
                    }
                    if psym != "#2" {
                        while symbols.last().is_some_and(|s| is_break_symbol(s)) {
                            symbols.pop();
                            tones.pop();
                            spans.pop();
                        }
                    }
                    if symbols.last().map(|s| s.as_str()) != Some(psym) {
                        symbols.push(psym.to_string());
                        tones.push(0);
                        spans.push(Some(TextSpan {
                            char_start: run.char_start,
                            char_end: run.char_start + 1,
                            utf16_start: run.utf16_start,
                            utf16_end: run.utf16_start + 1,
                        }));
                    }
                    prev_was_phone = false;
                    prev_lang = None;
                }
                RunKind::Zh => {
                    let fo = self.zh.read_one(&run.text);
                    if fo.symbols.is_empty() {
                        continue;
                    }
                    let inner: Vec<_> = fo
                        .symbols
                        .into_iter()
                        .zip(fo.tones)
                        .zip(fo.symbol_spans)
                        .filter(|((s, _), _)| s != "<bos>" && s != "<eos>")
                        .collect();
                    if inner.is_empty() {
                        continue;
                    }
                    if prev_was_phone
                        && prev_lang == Some(RunKind::En)
                        && !symbols.last().is_some_and(|s| is_break_symbol(s) || is_punct_symbol(s))
                    {
                        symbols.push("#1".to_string());
                        tones.push(0);
                        spans.push(None);
                    }
                    for ((s, t), sp) in inner {
                        prev_was_phone = !is_non_phone(&s);
                        symbols.push(s);
                        tones.push(t);
                        spans.push(sp.map(|x| x.offset(run.char_start, run.utf16_start)));
                    }
                    pinyin.extend(fo.pinyin);
                    prev_lang = Some(RunKind::Zh);
                }
                RunKind::En => {
                    let trimmed = run.text.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let before_len = symbols.len();
                    append_en_inner(
                        &self.en,
                        trimmed,
                        run.char_start,
                        run.utf16_start,
                        &mut symbols,
                        &mut tones,
                        &mut spans,
                        &mut pinyin,
                    );
                    if symbols.len() > before_len {
                        prev_was_phone = symbols.last().is_some_and(|s| !is_non_phone(s));
                        prev_lang = Some(RunKind::En);
                    }
                }
            }
        }

        while symbols.last().is_some_and(|s| is_break_symbol(s)) {
            symbols.pop();
            tones.pop();
            spans.pop();
        }
        if symbols.iter().any(|s| !is_non_phone(s)) {
            symbols.push("<eos>".to_string());
            tones.push(0);
            spans.push(None);
            BilingualSentence {
                symbols,
                tones,
                pinyin,
                symbol_spans: spans,
                language: "cs".to_string(),
                default_speed: CALIBRATED_SPEED_CS,
            }
        } else {
            BilingualSentence {
                symbols: Vec::new(),
                tones: Vec::new(),
                pinyin: Vec::new(),
                symbol_spans: Vec::new(),
                language: "cs".to_string(),
                default_speed: CALIBRATED_SPEED_CS,
            }
        }
    }

    pub fn frontend_sentences(&self, text: &str) -> Vec<BilingualSentence> {
        let lang = detect_language(text);
        let max_chars = match lang {
            CalibratedLanguage::Zh => MAX_CHARS_ZH,
            CalibratedLanguage::En => MAX_CHARS_EN,
            CalibratedLanguage::Cs => MAX_CHARS_CS,
        };
        let sents = splitter::split_sentences_with_spans(text, max_chars);
        let mut out = Vec::with_capacity(sents.len());
        for s in sents {
            let mut bs = self.read_one(&s.text);
            if !bs.symbols.is_empty() {
                for sp in bs.symbol_spans.iter_mut().flatten() {
                    *sp = sp.offset(s.span.char_start, s.span.utf16_start);
                }
                out.push(bs);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn try_load_yomi() -> Option<BilingualFrontend> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../outputs/v2/luroufan-yomi-v2-q4_1.gguf");
        let bytes = std::fs::read(path).ok()?;
        BilingualFrontend::from_yomi_bytes(&bytes).ok()
    }

    #[test]
    fn language_detection_and_speeds() {
        assert_eq!(detect_language("今天星期三去台北吃滷肉飯"), CalibratedLanguage::Zh);
        assert_eq!(detect_language("Watch the live demo today!"), CalibratedLanguage::En);
        assert_eq!(
            detect_language("今天下午兩點有 AI meeting，記得開 Wi-Fi 測試 live demo！"),
            CalibratedLanguage::Cs
        );
        assert!((CALIBRATED_SPEED_ZH - 0.98).abs() < 1e-6);
        assert!((CALIBRATED_SPEED_EN - 0.92).abs() < 1e-6);
        assert!((CALIBRATED_SPEED_CS - 0.95).abs() < 1e-6);
    }

    #[test]
    fn bilingual_frontend_zh_en_cs_contract() {
        let Some(bf) = try_load_yomi() else {
            return;
        };
        // Pure Taiwan Mandarin keeps tones in 0..=5
        let zh = bf.read_one("今天去倒垃圾。");
        assert_eq!(zh.language, "zh");
        assert_eq!(zh.symbols.first().map(|s| s.as_str()), Some("<bos>"));
        assert_eq!(zh.symbols.last().map(|s| s.as_str()), Some("<eos>"));
        assert!(zh.tones.iter().all(|&t| t <= 5));
        assert!(zh.pinyin.contains(&"le4".to_string()));
        assert!(zh.pinyin.contains(&"se4".to_string()));

        // Pure English shifts vowel stress to 6..=8, inserts `#1` between words, and handles "live" homograph
        let en = bf.read_one("Watch the live demo!");
        assert_eq!(en.language, "en");
        assert!(en.tones.iter().any(|&t| (6..=8).contains(&t)));
        assert!(en.tones.iter().all(|&t| t == 0 || (6..=8).contains(&t)));
        assert!(en.symbols.contains(&"AY".to_string()));
        assert_eq!(en.symbols.iter().filter(|s| s.as_str() == "#1").count(), 3);

        // Colon maps to ellipsis pause while numeric time stays untouched
        let colon = bf.read_one("重點：12:30 開會。");
        assert!(colon.symbols.contains(&"…".to_string()));

        // Taiwan code-switching keeps both tone bands cleanly separated and puts `#1` between EN words
        let cs = bf.read_one("今天下午兩點有 AI meeting，記得開 Wi-Fi 測試 live demo！");
        assert_eq!(cs.language, "cs");
        assert_eq!(cs.symbols.first().map(|s| s.as_str()), Some("<bos>"));
        assert_eq!(cs.symbols.last().map(|s| s.as_str()), Some("<eos>"));
        assert!(cs.tones.iter().any(|&t| (1..=5).contains(&t)));
        assert!(cs.tones.iter().any(|&t| (6..=8).contains(&t)));
        assert!(cs.symbols.iter().filter(|s| s.as_str() == "#1").count() >= 5);
        assert!(cs.symbols.contains(&",".to_string()));
        assert!(cs.symbols.contains(&"!".to_string()));
    }
}
