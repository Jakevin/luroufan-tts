//! Sentence splitter tracking exact char and UTF-16 spans into the original input text.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextSpan {
    pub char_start: usize,
    pub char_end: usize,
    pub utf16_start: usize,
    pub utf16_end: usize,
}

impl TextSpan {
    pub fn offset(self, char_offset: usize, utf16_offset: usize) -> Self {
        Self {
            char_start: self.char_start + char_offset,
            char_end: self.char_end + char_offset,
            utf16_start: self.utf16_start + utf16_offset,
            utf16_end: self.utf16_end + utf16_offset,
        }
    }

    pub fn merge(self, other: Self) -> Self {
        Self {
            char_start: self.char_start.min(other.char_start),
            char_end: self.char_end.max(other.char_end),
            utf16_start: self.utf16_start.min(other.utf16_start),
            utf16_end: self.utf16_end.max(other.utf16_end),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SentenceSlice {
    pub text: String,
    pub span: TextSpan,
}

fn is_hard_break(ch: char) -> bool {
    matches!(ch, '。' | '？' | '！' | '?' | '!' | '\n' | '\r')
}

fn is_soft_break(ch: char) -> bool {
    matches!(ch, '，' | '；' | '：' | '、' | ',' | ';' | ':' | '…')
}

fn has_pronounceable(s: &str) -> bool {
    s.chars().any(|ch| ch.is_alphanumeric() || ('\u{4e00}'..='\u{9fff}').contains(&ch))
}

/// Splits `text` into sentences <= `max_chars` characters, preserving original spans.
pub fn split_sentences_with_spans(text: &str, max_chars: usize) -> Vec<SentenceSlice> {
    let max_chars = max_chars.max(8);
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let total = chars.len();
    let mut utf16_at = Vec::with_capacity(total + 1);
    let mut acc = 0usize;
    for &(_, ch) in &chars {
        utf16_at.push(acc);
        acc += ch.len_utf16();
    }
    utf16_at.push(acc);

    let slice_span = |a: usize, b: usize| -> TextSpan {
        TextSpan {
            char_start: a,
            char_end: b,
            utf16_start: utf16_at[a],
            utf16_end: utf16_at[b],
        }
    };
    let slice_str = |a: usize, b: usize| -> String {
        let ba = if a < total { chars[a].0 } else { text.len() };
        let bb = if b < total { chars[b].0 } else { text.len() };
        text[ba..bb].to_string()
    };

    let mut out = Vec::new();
    let mut push_range = |mut a: usize, mut b: usize| {
        while a < b && chars[a].1.is_whitespace() {
            a += 1;
        }
        while b > a && chars[b - 1].1.is_whitespace() {
            b -= 1;
        }
        if a >= b {
            return;
        }
        // Further split overly long segments at soft breaks, else hard cut at max_chars.
        let mut cur = a;
        while cur < b {
            if b - cur <= max_chars {
                let s = slice_str(cur, b);
                if has_pronounceable(&s) {
                    out.push(SentenceSlice { text: s, span: slice_span(cur, b) });
                }
                break;
            }
            let limit = cur + max_chars;
            let mut cut = None;
            for i in (cur + 1..=limit).rev() {
                if is_soft_break(chars[i - 1].1) {
                    cut = Some(i);
                    break;
                }
            }
            let end = cut.unwrap_or(limit);
            let s = slice_str(cur, end);
            if has_pronounceable(&s) {
                out.push(SentenceSlice { text: s, span: slice_span(cur, end) });
            }
            cur = end;
            while cur < b && chars[cur].1.is_whitespace() {
                cur += 1;
            }
        }
    };

    let mut start = 0usize;
    let mut i = 0usize;
    while i < total {
        let ch = chars[i].1;
        if is_hard_break(ch) {
            let mut end = i + 1;
            while end < total && matches!(chars[end].1, '」' | '』' | '）' | '"' | '\'') {
                end += 1;
            }
            if ch != '\n' && ch != '\r' {
                push_range(start, end);
            } else {
                push_range(start, i);
            }
            start = end;
            i = end;
        } else {
            i += 1;
        }
    }
    if start < total {
        push_range(start, total);
    }
    out
}
