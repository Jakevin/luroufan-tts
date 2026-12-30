//! Curated lexical erhua (儿化音) dictionary and non-erhua guard.
//!
//! Adapted for Taiwan Mandarin (zh-TW): erhua reduction is disabled so `儿`/`兒`
//! always keeps its full lexical reading (`er2`).

use std::collections::HashSet;
use std::sync::OnceLock;

/// Non-erhua words where `儿` is a lexical morpheme (`er2`), NEVER reduced to erhua suffix.
static NON_ERHUA_LIST: &[&str] = &[
    "儿童", "女儿", "儿子", "孤儿", "胎儿", "婴儿", "幼儿", "少儿", "健儿", "男儿",
    "儿女", "儿歌", "儿科", "儿戏", "宠儿", "育儿", "小儿", "婴幼儿", "新生儿", "早产儿",
    "混血儿", "幸运儿", "弄潮儿", "骄儿", "爱儿", "儿媳", "儿孙", "儿时", "儿化", "儿茶",
    "儿马", "儿郎", "弃儿", "遗腹儿", "独生儿", "流浪儿", "虎儿", "龙儿",
    "凤儿", "宁馨儿", "产儿", "娇儿", "痴儿", "傻儿", "蠢儿", "病儿", "患儿", "死儿",
    "生儿", "养儿", "女儿家", "女儿红", "女儿国", "儿童节", "儿童剧", "儿童画", "孤儿院",
    "幼儿园", "托儿所", "妇儿", "母儿", "亲子儿", "少儿版", "儿科学", "儿茶素", "儿皇帝",
    "儿戏事", "男儿汉", "好男儿", "健儿们", "宠儿们", "育儿经", "育儿嫂", "婴儿车", "婴儿床",
];

/// Disabled for Taiwan Mandarin so no word undergoes Mainland erhua reduction.
static ERHUA_LIST: &[&str] = &[];

fn erhua_set() -> &'static HashSet<&'static str> {
    static SET: OnceLock<HashSet<&'static str>> = OnceLock::new();
    SET.get_or_init(|| ERHUA_LIST.iter().copied().collect())
}

fn non_erhua_set() -> &'static HashSet<&'static str> {
    static SET: OnceLock<HashSet<&'static str>> = OnceLock::new();
    SET.get_or_init(|| NON_ERHUA_LIST.iter().copied().collect())
}

/// Returns `true` iff `chars[idx] == '儿'` is a lexical erhua suffix.
/// Always returns `false` in the Taiwan Mandarin adaptation.
pub fn is_erhua_at(chars: &[char], idx: usize) -> bool {
    if chars.get(idx) != Some(&'儿') || erhua_set().is_empty() {
        return false;
    }
    let mut best_erhua_len = 0usize;
    for len in (2..=4).rev() {
        if idx + 1 >= len {
            let s: String = chars[idx + 1 - len..=idx].iter().collect();
            if erhua_set().contains(s.as_str()) {
                best_erhua_len = len;
                break;
            }
        }
    }
    if best_erhua_len == 0 {
        return false;
    }

    let n = chars.len();
    for start in idx.saturating_sub(3)..idx {
        for end in (idx + 1)..=(idx + 4).min(n) {
            let span_len = end - start;
            if span_len >= best_erhua_len {
                let s: String = chars[start..end].iter().collect();
                if non_erhua_set().contains(s.as_str()) {
                    return false;
                }
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erhua_disabled_for_taiwan_mandarin() {
        for w in [
            "一点儿", "花儿", "玩儿", "哪儿", "这儿", "那儿", "事儿", "门儿", "一会儿", "小孩儿",
            "儿童", "女儿", "儿子", "儿媳妇儿",
        ] {
            let chars: Vec<char> = w.chars().collect();
            for (i, &c) in chars.iter().enumerate() {
                if c == '儿' {
                    assert!(!is_erhua_at(&chars, i), "{w} must NOT be erhua in Taiwan Mandarin");
                }
            }
        }
        assert_eq!(
            NON_ERHUA_LIST.len(),
            non_erhua_set().len(),
            "duplicate in NON_ERHUA_LIST"
        );
    }
}
