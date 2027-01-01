//! Pure-Rust Taiwan-native Traditional Chinese frontend (`luroufan-yomi`).
//! Zero `jieba`, zero `OpenCC`, zero `lexicon.bin`.

pub mod bilingual;
pub mod model;
pub mod splitter;
pub mod symbols;
pub mod tn;

pub use bilingual::{
    BilingualFrontend, BilingualSentence, CALIBRATED_SPEED_CS, CALIBRATED_SPEED_EN,
    CALIBRATED_SPEED_ZH, CalibratedLanguage, ZH_EN_EN_STRESS_OFFSET, detect_language,
};
pub use model::YomiModel;
pub use splitter::{SentenceSlice, TextSpan};
pub use symbols::{SYMBOLS, symbol_id, symbol_str};

use serde::{Deserialize, Serialize};

use crate::symbols::{
    SYM_BOS, SYM_BREAK_1, SYM_BREAK_2, SYM_COMMA, SYM_DASH, SYM_ELLIPSIS, SYM_EOS, SYM_EXCLAM,
    SYM_PERIOD, SYM_QUESTION, oov_lookup, split_base_syllable,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrontendOutput {
    pub symbols: Vec<String>,
    pub tones: Vec<u8>,
    pub pinyin: Vec<String>,
    #[serde(default)]
    pub symbol_spans: Vec<Option<TextSpan>>,
}

impl FrontendOutput {
    pub fn empty() -> Self {
        Self {
            symbols: Vec::new(),
            tones: Vec::new(),
            pinyin: Vec::new(),
            symbol_spans: Vec::new(),
        }
    }

    pub fn offset_spans(&mut self, char_offset: usize, utf16_offset: usize) {
        for span in self.symbol_spans.iter_mut().flatten() {
            *span = span.offset(char_offset, utf16_offset);
        }
    }
}

fn punct_sym(ch: char) -> Option<u8> {
    match ch {
        '，' | '；' => Some(SYM_COMMA),
        '。' => Some(SYM_PERIOD),
        '？' => Some(SYM_QUESTION),
        '！' => Some(SYM_EXCLAM),
        '—' => Some(SYM_DASH),
        '…' => Some(SYM_ELLIPSIS),
        '、' => Some(SYM_BREAK_2),
        '：' => Some(SYM_ELLIPSIS),
        _ => None,
    }
}

fn is_han(ch: char) -> bool {
    ('\u{4e00}'..='\u{9fff}').contains(&ch)
}

const TAIWAN_PHRASE_OVERRIDES: &[(&str, &[(&str, u8)])] = &[
    ("西門町", &[("xi", 1), ("men", 2), ("ding", 1)]),
    ("倒垃圾", &[("dao", 4), ("le", 4), ("se", 4)]),
    ("拿去倒", &[("na", 2), ("qu", 4), ("dao", 4)]),
    ("垃圾", &[("le", 4), ("se", 4)]),
    ("星期", &[("xing", 1), ("qi", 2)]),
    ("研究", &[("yan", 2), ("jiu", 4)]),
    ("塑膠", &[("su", 4), ("jiao", 1)]),
    ("步驟", &[("bu", 4), ("zou", 4)]),
    ("品質", &[("pin", 3), ("zhi", 2)]),
    ("蚵仔煎", &[("e", 2), ("a", 1), ("jian", 1)]),
    ("肉燥飯", &[("rou", 4), ("zao", 4), ("fan", 4)]),
    ("甜不辣", &[("tian", 2), ("bu", 2), ("la", 4)]),
    ("我和你", &[("wo", 3), ("han", 4), ("ni", 3)]),
    ("台北一零一", &[("tai", 2), ("bei", 3), ("yi", 1), ("ling", 2), ("yi", 1)]),
    ("臺北一零一", &[("tai", 2), ("bei", 3), ("yi", 1), ("ling", 2), ("yi", 1)]),
];

fn apply_phrase_overrides(
    chars: &[char],
    base_syls: &[String],
) -> (Vec<Option<(usize, u8)>>, Vec<Option<u8>>) {
    let mut overrides: Vec<Option<(usize, u8)>> = vec![None; chars.len()];
    let mut break_overrides: Vec<Option<u8>> = vec![None; chars.len()];
    for &(phrase, readings) in TAIWAN_PHRASE_OVERRIDES {
        let pat: Vec<char> = phrase.chars().collect();
        if pat.len() != readings.len() || chars.len() < pat.len() {
            continue;
        }
        let mut pos = 0;
        while pos + pat.len() <= chars.len() {
            if chars[pos..pos + pat.len()] == pat[..]
                && overrides[pos..pos + pat.len()].iter().all(|o| o.is_none())
            {
                for (k, &(syl, tone)) in readings.iter().enumerate() {
                    if let Some(sid) = base_syls.iter().position(|s| s == syl) {
                        overrides[pos + k] = Some((sid, tone));
                    }
                    // Keep matched phrase intact (no mid-phrase #1 break); allow #1 after last char.
                    break_overrides[pos + k] = Some(if k + 1 == pat.len() { 1 } else { 0 });
                }
                pos += pat.len();
            } else {
                pos += 1;
            }
        }
    }
    (overrides, break_overrides)
}

pub struct LuroufanFrontend {
    yomi: YomiModel,
}

impl LuroufanFrontend {
    pub fn from_bytes(gguf: &[u8]) -> Result<Self, String> {
        Ok(Self {
            yomi: YomiModel::from_bytes(gguf)?,
        })
    }

    /// Converts a single Traditional Chinese utterance into `zh-tw-1` symbols, tones, pinyin, and spans.
    pub fn read_one(&self, text: &str) -> FrontendOutput {
        self.read_one_with_options(text, true)
    }

    /// Converts a single Traditional Chinese utterance with optional deterministic phrase overrides.
    pub fn read_one_with_options(&self, text: &str, use_overrides: bool) -> FrontendOutput {
        let chunks = tn::normalize(text);
        if chunks.is_empty() {
            return FrontendOutput::empty();
        }
        let mut flat = String::new();
        let mut char_spans: Vec<TextSpan> = Vec::new();
        for c in &chunks {
            for ch in c.text.chars() {
                flat.push(ch);
                char_spans.push(c.span);
            }
        }
        let chars: Vec<char> = flat.chars().collect();
        if !chars.iter().any(|&c| is_han(c)) {
            return FrontendOutput::empty();
        }

        let pred = self.yomi.predict(&flat);
        let base_syls = self.yomi.base_syllables();
        let (overrides, break_overrides) = if use_overrides {
            apply_phrase_overrides(&chars, base_syls)
        } else {
            (vec![None; chars.len()], vec![None; chars.len()])
        };

        let mut symbols = Vec::with_capacity(chars.len() * 3 + 2);
        let mut tones = Vec::with_capacity(chars.len() * 3 + 2);
        let mut pinyin = Vec::with_capacity(chars.len());
        let mut symbol_spans: Vec<Option<TextSpan>> = Vec::with_capacity(chars.len() * 3 + 2);

        symbols.push(symbol_str(SYM_BOS).to_string());
        tones.push(0);
        symbol_spans.push(None);

        let mut prev_was_han = false;
        let mut prev_was_punct = false;
        let mut pending_break: u8 = 0;

        for (i, &ch) in chars.iter().enumerate() {
            let span = char_spans[i];
            if let Some(pid) = punct_sym(ch) {
                pending_break = 0;
                if !prev_was_han && !prev_was_punct {
                    continue;
                }
                if pid != SYM_BREAK_2 {
                    while symbols.last().map(|s| s.as_str()) == Some(symbol_str(SYM_BREAK_1))
                        || symbols.last().map(|s| s.as_str()) == Some(symbol_str(SYM_BREAK_2))
                    {
                        symbols.pop();
                        tones.pop();
                        symbol_spans.pop();
                    }
                } else if prev_was_punct {
                    continue;
                }
                let psym = symbol_str(pid);
                if symbols.last().map(|s| s.as_str()) != Some(psym) {
                    symbols.push(psym.to_string());
                    tones.push(0);
                    symbol_spans.push(if pid == SYM_BREAK_2 { None } else { Some(span) });
                } else if let Some(Some(last)) = symbol_spans.last_mut()
                    && pid != SYM_BREAK_2
                {
                    *last = last.merge(span);
                }
                prev_was_han = false;
                prev_was_punct = true;
                continue;
            }

            if !is_han(ch) {
                continue;
            }

            let (syl_id, tone) = if let Some((ov_syl, ov_tone)) = overrides[i] {
                (ov_syl, ov_tone)
            } else {
                let (s, t) = (pred.syl_ids[i], pred.tones[i]);
                if pred.is_oov[i] || s == 0 || !(1..=5).contains(&t) {
                    oov_lookup(ch).unwrap_or((s, t))
                } else {
                    (s, t)
                }
            };
            let Some(base_str) = base_syls.get(syl_id) else {
                continue;
            };
            let Some((ini, fin)) = split_base_syllable(base_str) else {
                continue;
            };
            let tone = if (1..=5).contains(&tone) { tone } else { 5 };

            if prev_was_han && pending_break > 0 {
                // Neural breaks only emit #1; #2 is reserved exclusively for `、` / `：` punctuation.
                symbols.push(symbol_str(SYM_BREAK_1).to_string());
                tones.push(0);
                symbol_spans.push(None);
            }

            if let Some(ini_id) = ini {
                symbols.push(symbol_str(ini_id).to_string());
                tones.push(0);
                symbol_spans.push(Some(span));
            }
            symbols.push(symbol_str(fin).to_string());
            tones.push(tone);
            symbol_spans.push(Some(span));
            pinyin.push(format!("{base_str}{tone}"));

            prev_was_han = true;
            prev_was_punct = false;
            pending_break = break_overrides[i].unwrap_or_else(|| if pred.breaks[i] > 0 { 1 } else { 0 });
        }

        while symbols.last().map(|s| s.as_str()) == Some(symbol_str(SYM_BREAK_1))
            || symbols.last().map(|s| s.as_str()) == Some(symbol_str(SYM_BREAK_2))
        {
            symbols.pop();
            tones.pop();
            symbol_spans.pop();
        }
        if !pinyin.is_empty() {
            symbols.push(symbol_str(SYM_EOS).to_string());
            tones.push(0);
            symbol_spans.push(None);
            FrontendOutput { symbols, tones, pinyin, symbol_spans }
        } else {
            FrontendOutput::empty()
        }
    }

    /// Splits `text` into sentences and runs `read_one` on each, preserving original spans.
    pub fn frontend_sentences(&self, text: &str, max_chars: usize) -> Vec<FrontendOutput> {
        let sents = splitter::split_sentences_with_spans(text, max_chars);
        let mut out = Vec::with_capacity(sents.len());
        for s in sents {
            let mut fo = self.read_one(&s.text);
            if !fo.symbols.is_empty() {
                fo.offset_spans(s.span.char_start, s.span.utf16_start);
                out.push(fo);
            }
        }
        out
    }
}
