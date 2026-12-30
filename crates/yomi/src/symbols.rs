//! `zh-tw-1` 72-symbol phonetic inventory (layout-2 compatible with `chibi-tts`),
//! syllable splitter, and compact BMP single-char OOV fallback table (~31 KiB zlib).

use std::sync::OnceLock;

pub const PITCH_VALUES: u8 = 6;
pub const SYMBOL_COUNT: usize = 72;

pub const SYM_PAD: u8 = 0;
pub const SYM_BOS: u8 = 1;
pub const SYM_EOS: u8 = 2;
pub const SYM_SP: u8 = 3;
pub const SYM_UNK: u8 = 4;

pub const SYM_BREAK_1: u8 = 5;
pub const SYM_BREAK_2: u8 = 6;
pub const SYM_COMMA: u8 = 7;
pub const SYM_PERIOD: u8 = 8;
pub const SYM_QUESTION: u8 = 9;
pub const SYM_EXCLAM: u8 = 10;
pub const SYM_DASH: u8 = 11;
pub const SYM_ELLIPSIS: u8 = 12;

pub const INITIAL_START: u8 = 13;
pub const INITIAL_END: u8 = 33;
pub const FINAL_START: u8 = 34;
pub const FINAL_END: u8 = 71;

pub const SYMBOLS: [&str; SYMBOL_COUNT] = [
    "<pad>", "<bos>", "<eos>", "<sp>", "<unk>",
    "#1", "#2", ",", ".", "?", "!", "—", "…",
    "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x",
    "zh", "ch", "sh", "r", "z", "c", "s",
    "a", "o", "e", "i", "u", "ü", "ai", "ei", "ao", "ou", "ia", "ie", "iao", "iu",
    "ua", "uo", "uai", "ui", "üe", "an", "en", "ang", "eng", "ong", "ian", "in",
    "iang", "ing", "iong", "uan", "un", "uang", "ueng", "üan", "ün", "er", "ir", "iz",
];

static OOV_FALLBACK_ZLIB: &[u8] = include_bytes!("../data/oov_fallback.bin.zlib");
static OOV_TABLE: OnceLock<Box<[u16]>> = OnceLock::new();

const BMP_START: u32 = 0x4E00;
const BMP_END: u32 = 0x9FFF;

pub fn symbol_id(sym: &str) -> Option<u8> {
    SYMBOLS.iter().position(|&s| s == sym).map(|i| i as u8)
}

pub fn symbol_str(id: u8) -> &'static str {
    SYMBOLS[id as usize]
}

fn find_initial(s: &str) -> Option<u8> {
    (INITIAL_START..=INITIAL_END).find(|&id| SYMBOLS[id as usize] == s)
}

fn find_final(s: &str) -> Option<u8> {
    (FINAL_START..=FINAL_END).find(|&id| SYMBOLS[id as usize] == s)
}

/// Decompresses the 20,992-entry BMP fallback table on first OOV lookup.
/// Each uint16 entry packs `(base_syllable_id << 3) | (tone & 7)`.
pub fn oov_lookup(ch: char) -> Option<(usize, u8)> {
    let cp = ch as u32;
    if !(BMP_START..=BMP_END).contains(&cp) {
        return None;
    }
    let table = OOV_TABLE.get_or_init(|| {
        let raw = miniz_oxide::inflate::decompress_to_vec_zlib(OOV_FALLBACK_ZLIB)
            .expect("valid embedded oov_fallback.bin.zlib");
        raw.chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect::<Vec<_>>()
            .into_boxed_slice()
    });
    let entry = *table.get((cp - BMP_START) as usize)?;
    if entry == 0 {
        return None;
    }
    let syl_id = (entry >> 3) as usize;
    let tone = (entry & 7) as u8;
    if (1..=5).contains(&tone) {
        Some((syl_id, tone))
    } else {
        None
    }
}

/// Splits a canonical base syllable (e.g. `"xing"`, `"lü"`, `"lu:"`, `"zhi"`, `"yu"`)
/// into `(Option<initial_id>, final_id)` inside the 72-symbol inventory.
pub fn split_base_syllable(raw_in: &str) -> Option<(Option<u8>, u8)> {
    let trimmed = raw_in.trim().to_ascii_lowercase();
    if trimmed.is_empty() || trimmed == "<none>" {
        return None;
    }
    let norm = trimmed.replace("u:", "ü").replace('v', "ü");
    let raw = norm.as_str();

    match raw {
        "ê" => return Some((None, find_final("e")?)),
        "hm" | "hng" => return Some((find_initial("h"), find_final("eng")?)),
        "m" => return Some((find_initial("m"), find_final("o")?)),
        "n" => return Some((None, find_final("en")?)),
        "ng" => return Some((None, find_final("eng")?)),
        "wong" => return Some((None, find_final("ueng")?)),
        "r" => return Some((None, find_final("er")?)),
        _ => {}
    }

    if let Some(rem) = raw.strip_prefix('y') {
        let f = match rem {
            "i" | "in" | "ing" => rem.to_string(),
            "ou" => "iu".to_string(),
            "o" => "o".to_string(),
            _ if rem.starts_with('u') => format!("ü{}", &rem[1..]),
            _ if rem.starts_with('ü') => rem.to_string(),
            _ => format!("i{rem}"),
        };
        return Some((None, find_final(&f)?));
    }
    if let Some(rem) = raw.strip_prefix('w') {
        let f = match rem {
            "u" => "u".to_string(),
            "ei" => "ui".to_string(),
            "en" => "un".to_string(),
            _ => format!("u{rem}"),
        };
        return Some((None, find_final(&f)?));
    }

    let (ini_str, rest) = if let Some(r) = raw.strip_prefix("zh") {
        ("zh", r)
    } else if let Some(r) = raw.strip_prefix("ch") {
        ("ch", r)
    } else if let Some(r) = raw.strip_prefix("sh") {
        ("sh", r)
    } else {
        let first = raw.chars().next()?;
        let mut buf = [0u8; 4];
        let s = first.encode_utf8(&mut buf);
        if let Some(id) = find_initial(s) {
            (SYMBOLS[id as usize], &raw[first.len_utf8()..])
        } else {
            ("", raw)
        }
    };

    let ini_id = if ini_str.is_empty() {
        None
    } else {
        find_initial(ini_str)
    };
    let mut f = if matches!(ini_str, "j" | "q" | "x") && rest.starts_with('u') {
        format!("ü{}", &rest[1..])
    } else if matches!(ini_str, "zh" | "ch" | "sh" | "r") && rest == "i" {
        "ir".to_string()
    } else if matches!(ini_str, "z" | "c" | "s") && rest == "i" {
        "iz".to_string()
    } else {
        rest.to_string()
    };
    f = match f.as_str() {
        "iou" => "iu".to_string(),
        "uei" => "ui".to_string(),
        "uen" => "un".to_string(),
        "io" => "o".to_string(),
        _ => f,
    };
    Some((ini_id, find_final(&f)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symbol_table_and_splits() {
        assert_eq!(SYMBOLS.len(), 72);
        assert_eq!(split_base_syllable("zhi"), Some((Some(27), 70)));
        assert_eq!(split_base_syllable("zi"), Some((Some(31), 71)));
        assert_eq!(split_base_syllable("yu"), Some((None, 39)));
        assert_eq!(split_base_syllable("lu:"), Some((Some(20), 39)));
        assert_eq!(split_base_syllable("xing"), Some((Some(26), 61)));
        assert!(oov_lookup('台').is_some());
    }
}
