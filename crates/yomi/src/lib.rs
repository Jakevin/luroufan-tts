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

const NO_BREAK_WORDS: &[&str] = &[
    "星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日", "星期天",
    "滷肉飯", "西門町", "逛街", "台北", "臺北", "台灣", "臺灣", "一起",
    "今天", "明天", "昨天", "下午", "上午", "晚上", "早上", "記得", "丟掉",
    "我們", "你們", "他們", "這裡", "那裡", "什麼", "怎麼", "這樣", "那樣",
    "可以", "應該", "已經", "覺得", "喜歡", "朋友", "電腦", "手機", "網路",
    "軟體", "影片", "聲音", "測試", "系統", "報告", "儲存", "下載", "瀏覽器",
    "離線", "謝謝", "麻煩", "哈囉", "你好", "大家", "時間", "地方", "東西",
    "問題", "工作", "公司", "老師", "同學", "家人",
];

fn is_prosodic_enclitic(ch: char) -> bool {
    matches!(
        ch,
        '的' | '地' | '得' | '了' | '著' | '過' | '嗎' | '呢' | '吧' | '啊'
            | '喔' | '哦' | '啦' | '呀' | '嘛' | '欸' | '耶' | '們'
            | '裡' | '裏' | '上' | '下' | '中' | '去' | '來' | '掉' | '完'
            | '好' | '到' | '出' | '起' | '走' | '住'
            | '個' | '隻' | '本' | '支' | '張' | '份' | '件' | '位' | '場' | '碗' | '杯' | '點'
    )
}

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
                    // Keep matched phrase intact (no mid-phrase #1 break); don't force trailing #1.
                    break_overrides[pos + k] = if k + 1 == pat.len() { None } else { Some(0) };
                }
                pos += pat.len();
            } else {
                pos += 1;
            }
        }
    }
    for &word in NO_BREAK_WORDS {
        let pat: Vec<char> = word.chars().collect();
        if pat.len() < 2 || chars.len() < pat.len() {
            continue;
        }
        let mut pos = 0;
        while pos + pat.len() <= chars.len() {
            if chars[pos..pos + pat.len()] == pat[..] {
                for slot in &mut break_overrides[pos..pos + pat.len() - 1] {
                    if slot.is_none() {
                        *slot = Some(0);
                    }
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
        let mut chars_since_break: usize = 0;

        for (i, &ch) in chars.iter().enumerate() {
            let span = char_spans[i];
            if let Some(pid) = punct_sym(ch) {
                pending_break = 0;
                chars_since_break = 0;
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

            if prev_was_han && pending_break > 0 && !is_prosodic_enclitic(ch) && tone != 5 && chars_since_break >= 2 {
                // Neural breaks only emit #1; #2 is reserved exclusively for `、` / `：` punctuation.
                symbols.push(symbol_str(SYM_BREAK_1).to_string());
                tones.push(0);
                symbol_spans.push(None);
                chars_since_break = 0;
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
            chars_since_break += 1;
            pending_break = break_overrides[i].unwrap_or_else(|| {
                if pred.breaks[i] > 0 && pred.break_probs[i] >= 0.78 {
                    1
                } else {
                    0
                }
            });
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

#[cfg(test)]
mod tests {
    use super::*;

    fn find_yomi_gguf() -> Option<std::path::PathBuf> {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../web/dist/bin");
        let entries = std::fs::read_dir(dir).ok()?;
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if name.starts_with("yomi-") && name.ends_with(".gguf") {
                return Some(e.path());
            }
        }
        None
    }

    #[test]
    fn prosodic_breaks_suppress_intraword_splits() {
        let Some(p) = find_yomi_gguf() else {
            return;
        };
        let bytes = std::fs::read(p).expect("read yomi gguf");
        let bf = BilingualFrontend::from_yomi_bytes(&bytes).expect("load bilingual frontend");

        let zh0 = bf.read_one("哈囉，今天星期三，我們一起去台北西門町逛街吃滷肉飯，記得把垃圾拿去丟掉喔！");
        let joined0 = zh0.symbols.join(" ");
        let n_breaks0 = zh0.symbols.iter().filter(|s| s.as_str() == "#1").count();
        assert!(n_breaks0 <= 8, "expected <= 8 #1 breaks on zh_0, got {n_breaks0}: {joined0}");
        for intact in [
            "x ing q i s an",
            "x i m en d ing",
            "g uang j ie",
            "l u r ou f an",
            "d iu d iao o",
            "l e s e",
        ] {
            assert!(joined0.contains(intact), "expected intact phrase `{intact}` in `{joined0}`");
        }

        let zh2 = bf.read_one("今天的天氣很好，我們下午去咖啡廳看書吧！");
        let n_breaks2 = zh2.symbols.iter().filter(|s| s.as_str() == "#1").count();
        assert!(n_breaks2 <= 6, "expected <= 6 #1 breaks on zh_2, got {n_breaks2}: {}", zh2.symbols.join(" "));

        let cs0 = bf.read_one("今天下午兩點有 AI meeting，記得開 Wi-Fi 測試 live demo！");
        let cs_joined = cs0.symbols.join(" ");
        assert!(cs_joined.contains("#1 EY AY #1 M IY T IH NG"), "expected clean EN breaks in {cs_joined}");
    }
}
