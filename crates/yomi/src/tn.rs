//! Lightweight pure-Rust Taiwan Mandarin (Traditional Chinese) text normalization.
//! Zero `jieba`, zero `OpenCC`, zero external dictionary dependencies.

use crate::splitter::TextSpan;

#[derive(Debug, Clone)]
pub struct NormChunk {
    pub text: String,
    pub span: TextSpan,
}

fn is_han(ch: char) -> bool {
    ('\u{4e00}'..='\u{9fff}').contains(&ch)
}

fn digit_char(d: char) -> &'static str {
    match d {
        '0' => "零",
        '1' => "一",
        '2' => "二",
        '3' => "三",
        '4' => "四",
        '5' => "五",
        '6' => "六",
        '7' => "七",
        '8' => "八",
        '9' => "九",
        _ => "",
    }
}

/// Converts a sequence of ASCII digits to Taiwan digit-by-digit reading (always 一, never 幺).
fn read_digits(s: &str) -> String {
    let mut out = String::new();
    for ch in s.chars() {
        if ch.is_ascii_digit() {
            out.push_str(digit_char(ch));
        }
    }
    out
}

/// Converts an integer string into natural Traditional Chinese cardinal reading.
fn read_integer(raw: &str) -> String {
    let trimmed = raw.trim_start_matches('0');
    if trimmed.is_empty() {
        return "零".to_string();
    }
    if trimmed.len() > 12 {
        return read_digits(raw);
    }
    let digits: Vec<usize> = trimmed.bytes().map(|b| (b - b'0') as usize).collect();
    let units = ["", "十", "百", "千"];
    let big_units = ["", "萬", "億"];
    let num_chars = ["零", "一", "二", "三", "四", "五", "六", "七", "八", "九"];

    let mut groups = Vec::new();
    let mut end = digits.len();
    while end > 0 {
        let start = end.saturating_sub(4);
        groups.push(&digits[start..end]);
        end = start;
    }

    let mut out = String::new();
    let mut need_zero = false;
    for (g_idx, grp) in groups.iter().enumerate().rev() {
        let g_val: usize = grp.iter().fold(0, |a, &d| a * 10 + d);
        if g_val == 0 {
            if !out.is_empty() {
                need_zero = true;
            }
            continue;
        }
        if need_zero {
            out.push('零');
            need_zero = false;
        }
        let mut g_zero = false;
        for (i, &d) in grp.iter().enumerate() {
            let pos = grp.len() - 1 - i;
            if d == 0 {
                if i > 0 && grp[..i].iter().any(|&x| x != 0) {
                    g_zero = true;
                }
            } else {
                if g_zero {
                    out.push('零');
                    g_zero = false;
                }
                if !(d == 1 && pos == 1 && g_idx == groups.len() - 1 && grp.len() == 2) {
                    out.push_str(num_chars[d]);
                }
                out.push_str(units[pos]);
            }
        }
        out.push_str(big_units[g_idx]);
        if *grp.last().unwrap_or(&1) == 0 && g_idx > 0 {
            need_zero = true;
        }
    }
    out
}

fn read_number(int_part: &str, frac_part: Option<&str>, negative: bool) -> String {
    let mut out = String::new();
    if negative {
        out.push_str("負");
    }
    out.push_str(&read_integer(int_part));
    if let Some(frac) = frac_part
        && !frac.is_empty()
    {
        out.push('點');
        out.push_str(&read_digits(frac));
    }
    out
}

fn normalize_punct(ch: char) -> Option<char> {
    match ch {
        ',' | '，' => Some('，'),
        '.' | '。' => Some('。'),
        '?' | '？' => Some('？'),
        '!' | '！' => Some('！'),
        ';' | '；' => Some('；'),
        ':' | '：' => Some('：'),
        '、' => Some('、'),
        '—' | '–' => Some('—'),
        '…' => Some('…'),
        '~' | '～' => Some('，'),
        '(' | '（' | ')' | '）' | '「' | '」' | '『' | '』' | '"' | '\'' => None,
        _ => None,
    }
}

fn is_hotline(s: &str) -> bool {
    matches!(s, "110" | "119" | "113" | "165" | "1922" | "1999" | "1955" | "1966")
}

fn english_word(upper: &str) -> Option<&'static str> {
    match upper {
        "AI" => Some("ＡＩ"),
        "TTS" => Some("踢踢欸斯"),
        "API" => Some("欸批唉"),
        "URL" => Some("優阿爾艾歐"),
        "PDF" => Some("批低艾夫"),
        "USB" => Some("優艾斯比"),
        "CPU" => Some("西批優"),
        "GPU" => Some("吉批優"),
        "RAM" => Some("瑞姆"),
        "OK" => Some("歐給"),
        "LINE" => Some("來"),
        "APP" => Some("艾普"),
        "MRT" => Some("艾姆阿爾踢"),
        "WIFI" => Some("歪ファイ"),
        _ => None,
    }
}

fn map_english_token(word: &str) -> String {
    let upper = word.to_ascii_uppercase();
    if upper == "WIFI" {
        return "歪麥".to_string();
    }
    if upper == "OK" {
        return "歐給".to_string();
    }
    if upper == "APP" {
        return "艾普".to_string();
    }
    if upper == "LINE" {
        return "來".to_string();
    }
    if let Some(m) = english_word(&upper) {
        if m.chars().all(|c| is_han(c)) {
            return m.to_string();
        }
    }
    let mut out = String::new();
    for ch in upper.chars() {
        let spoken = match ch {
            'A' => "欸",
            'B' => "比",
            'C' => "西",
            'D' => "低",
            'E' => "伊",
            'F' => "艾夫",
            'G' => "吉",
            'H' => "艾取",
            'I' => "唉",
            'J' => "潔",
            'K' => "給",
            'L' => "艾歐",
            'M' => "艾姆",
            'N' => "恩",
            'O' => "歐",
            'P' => "批",
            'Q' => "丘",
            'R' => "阿爾",
            'S' => "艾斯",
            'T' => "踢",
            'U' => "優",
            'V' => "威",
            'W' => "達布優",
            'X' => "艾克斯",
            'Y' => "歪",
            'Z' => "力",
            _ => "",
        };
        out.push_str(spoken);
    }
    out
}

/// Converts raw Traditional Chinese text into normalized `NormChunk`s containing only
/// Traditional Chinese Hanzi and canonical punctuation, preserving exact input `TextSpan`s.
pub fn normalize(input: &str) -> Vec<NormChunk> {
    let chars: Vec<(usize, char)> = input.char_indices().collect();
    let n = chars.len();
    let mut utf16_at = Vec::with_capacity(n + 1);
    let mut acc = 0usize;
    for &(_, ch) in &chars {
        utf16_at.push(acc);
        acc += ch.len_utf16();
    }
    utf16_at.push(acc);

    let span = |a: usize, b: usize| TextSpan {
        char_start: a,
        char_end: b,
        utf16_start: utf16_at[a],
        utf16_end: utf16_at[b],
    };
    let slice = |a: usize, b: usize| -> String {
        let ba = if a < n { chars[a].0 } else { input.len() };
        let bb = if b < n { chars[b].0 } else { input.len() };
        input[ba..bb].to_string()
    };

    let mut out: Vec<NormChunk> = Vec::new();
    let mut i = 0usize;

    while i < n {
        let ch = chars[i].1;

        if ch.is_whitespace() {
            i += 1;
            continue;
        }

        // Currency prefix: NT$, NTD, TWD
        let rem_str = &input[chars[i].0..];
        let curr_prefix_len = if rem_str.starts_with("NT$") || rem_str.starts_with("nt$") {
            Some(3)
        } else if rem_str.starts_with("NTD") || rem_str.starts_with("TWD") {
            Some(3)
        } else {
            None
        };
        if let Some(plen) = curr_prefix_len {
            let mut j = i + plen;
            while j < n && chars[j].1.is_whitespace() {
                j += 1;
            }
            let num_start = j;
            while j < n && (chars[j].1.is_ascii_digit() || chars[j].1 == '.' || chars[j].1 == ',') {
                j += 1;
            }
            if j > num_start {
                let raw_num = slice(num_start, j).replace(',', "");
                let mut parts = raw_num.splitn(2, '.');
                let int_p = parts.next().unwrap_or("");
                let frac_p = parts.next();
                let mut spoken = format!("新台幣{}", read_number(int_p, frac_p, false));
                if j < n && chars[j].1 == '元' {
                    spoken.push('元');
                    j += 1;
                } else {
                    spoken.push('元');
                }
                out.push(NormChunk { text: spoken, span: span(i, j) });
                i = j;
                continue;
            }
        }

        // Taiwan mobile phone `09XX-XXX-XXX` or `0800-XXX-XXX` or landline `02-XXXX-XXXX`
        if ch == '0' && i + 1 < n && chars[i + 1].1.is_ascii_digit() {
            let mut j = i;
            let mut digit_count = 0;
            while j < n && (chars[j].1.is_ascii_digit() || chars[j].1 == '-') {
                if chars[j].1.is_ascii_digit() {
                    digit_count += 1;
                }
                j += 1;
            }
            let raw = slice(i, j);
            let digits_only: String = raw.chars().filter(|c| c.is_ascii_digit()).collect();
            if (digits_only.starts_with("09") && digit_count == 10)
                || (digits_only.starts_with("0800") && digit_count == 10)
                || ((digits_only.starts_with("02") || digits_only.starts_with("03") || digits_only.starts_with("04")
                    || digits_only.starts_with("05") || digits_only.starts_with("06") || digits_only.starts_with("07")
                    || digits_only.starts_with("08"))
                    && (9..=10).contains(&digit_count)
                    && raw.contains('-'))
            {
                out.push(NormChunk { text: read_digits(&digits_only), span: span(i, j) });
                i = j;
                continue;
            }
        }

        // Signed / unsigned numbers, temperatures, units, percentages, times, hotlines, 101
        let is_neg = (ch == '-' || ch == '−')
            && i + 1 < n
            && chars[i + 1].1.is_ascii_digit()
            && (i == 0 || !chars[i - 1].1.is_ascii_digit());
        if ch.is_ascii_digit() || is_neg {
            let num_start = if is_neg { i + 1 } else { i };
            let mut j = num_start;
            while j < n && chars[j].1.is_ascii_digit() {
                j += 1;
            }
            let mut frac_range: Option<(usize, usize)> = None;
            if j + 1 < n && chars[j].1 == '.' && chars[j + 1].1.is_ascii_digit() {
                let fs = j + 1;
                j += 1;
                while j < n && chars[j].1.is_ascii_digit() {
                    j += 1;
                }
                frac_range = Some((fs, j));
            }
            let int_str = if let Some((fs, _)) = frac_range {
                slice(num_start, fs - 1)
            } else {
                slice(num_start, j)
            };
            let frac_str = frac_range.map(|(a, b)| slice(a, b));

            // Hotlines (110/119/113/165/1922/1999/1955/1966) and 台北101
            if !is_neg && frac_str.is_none() && is_hotline(&int_str) {
                out.push(NormChunk { text: read_digits(&int_str), span: span(i, j) });
                i = j;
                continue;
            }
            if !is_neg && frac_str.is_none() && int_str == "101" {
                let prev2 = if i >= 2 { slice(i - 2, i) } else { String::new() };
                if prev2 == "台北" || prev2 == "臺北" {
                    out.push(NormChunk { text: "一零一".to_string(), span: span(i, j) });
                    i = j;
                    continue;
                }
            }

            // Temperature ℃ / °C
            let after = &input[if j < n { chars[j].0 } else { input.len() }..];
            if after.starts_with('℃') {
                let spoken = if is_neg {
                    format!("攝氏零下{}度", read_number(&int_str, frac_str.as_deref(), false))
                } else {
                    format!("攝氏{}度", read_number(&int_str, frac_str.as_deref(), false))
                };
                out.push(NormChunk { text: spoken, span: span(i, j + 1) });
                i = j + 1;
                continue;
            }
            if after.starts_with("°C") || after.starts_with("°c") {
                let spoken = if is_neg {
                    format!("攝氏零下{}度", read_number(&int_str, frac_str.as_deref(), false))
                } else {
                    format!("攝氏{}度", read_number(&int_str, frac_str.as_deref(), false))
                };
                out.push(NormChunk { text: spoken, span: span(i, j + 2) });
                i = j + 2;
                continue;
            }

            // Percentage
            if after.starts_with('%') || after.starts_with('％') {
                let spoken = format!("百分之{}", read_number(&int_str, frac_str.as_deref(), is_neg));
                out.push(NormChunk { text: spoken, span: span(i, j + 1) });
                i = j + 1;
                continue;
            }

            // Taiwan time: `2點` -> `兩點`
            if !is_neg && frac_str.is_none() && int_str == "2" && (after.starts_with('點') || after.starts_with("個小時")) {
                out.push(NormChunk { text: "兩".to_string(), span: span(i, j) });
                i = j;
                continue;
            }

            // Units
            let unit_match: Option<(usize, &str)> = if after.starts_with("km/h") || after.starts_with("KM/H") {
                Some((4, "公里每小時"))
            } else if after.starts_with("m/s") || after.starts_with("M/S") {
                Some((3, "公尺每秒"))
            } else if after.starts_with("km") || after.starts_with("KM") {
                Some((2, "公里"))
            } else if after.starts_with("cm") || after.starts_with("CM") {
                Some((2, "公分"))
            } else if after.starts_with("kg") || after.starts_with("KG") {
                Some((2, "公斤"))
            } else if after.starts_with('m') && !after.chars().nth(1).is_some_and(|c| c.is_ascii_alphabetic()) {
                Some((1, "公尺"))
            } else if after.starts_with('L') && !after.chars().nth(1).is_some_and(|c| c.is_ascii_alphabetic()) {
                Some((1, "公升"))
            } else {
                None
            };
            if let Some((ulen, ulabel)) = unit_match {
                let spoken = format!("{}{ulabel}", read_number(&int_str, frac_str.as_deref(), is_neg));
                out.push(NormChunk { text: spoken, span: span(i, j + ulen) });
                i = j + ulen;
                continue;
            }

            // Plain number
            out.push(NormChunk {
                text: read_number(&int_str, frac_str.as_deref(), is_neg),
                span: span(i, j),
            });
            i = j;
            continue;
        }

        // Standard punctuation
        if let Some(p) = normalize_punct(ch) {
            out.push(NormChunk { text: p.to_string(), span: span(i, i + 1) });
            i += 1;
            continue;
        }

        // ASCII letters / tech acronyms
        if ch.is_ascii_alphabetic() {
            let mut j = i + 1;
            while j < n && chars[j].1.is_ascii_alphabetic() {
                j += 1;
            }
            let word = slice(i, j);
            out.push(NormChunk { text: map_english_token(&word), span: span(i, j) });
            i = j;
            continue;
        }

        // Keep CJK Hanzi directly (native Traditional Chinese — zero OpenCC!)
        if is_han(ch) {
            out.push(NormChunk { text: ch.to_string(), span: span(i, i + 1) });
        }
        i += 1;
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(s: &str) -> String {
        normalize(s).into_iter().map(|c| c.text).collect()
    }

    #[test]
    fn taiwan_tn_rules() {
        assert_eq!(flat("手機打0912-345-678。"), "手機打零九一二三四五六七八。");
        assert_eq!(flat("台北101下午2點見。"), "台北一零一下午兩點見。");
        assert_eq!(flat("珍珠奶茶NT$65元"), "珍珠奶茶新台幣六十五元");
        assert_eq!(flat("目前氣溫26℃"), "目前氣溫攝氏二十六度");
        assert_eq!(flat("零下-5.5℃"), "零下攝氏零下五點五度");
        assert_eq!(flat("時速100km/h，距離5km"), "時速一百公里每小時，距離五公里");
    }
}
