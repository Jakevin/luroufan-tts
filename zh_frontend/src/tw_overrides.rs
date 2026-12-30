//! Taiwan Mandarin (`zh-TW` / 國語) overrides locked as `ResolutionSource::FixedSpan`.
//!
//! Marking these tokens as `FixedSpan` (while keeping `no_sandhi = false`) prevents
//! the Mainland-trained `mili-yomi-zh` neural polyphone model from overwriting Taiwan
//! pronunciations while still allowing standard tone sandhi (`一`/`不`/3-3) to apply.
//!
//! All phrase keys are Simplified Chinese as emitted by `OpenCcT2S` during `tn::normalize`.

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::g2p::{ResolutionSource, WordUnit};
use crate::symbols::parse_pinyin;

/// Taiwan Mandarin lexical phrases (divergences from Mainland + de-neutralized full-tone words).
static TAIWAN_LOCKED_PHRASES: &[(&str, &[&str])] = &[
    // Core Mainland-vs-Taiwan divergences
    ("垃圾", &["le4", "se4"]),
    ("星期", &["xing1", "qi2"]),
    ("期待", &["qi2", "dai4"]),
    ("日期", &["ri4", "qi2"]),
    ("期间", &["qi2", "jian1"]),
    ("定期", &["ding4", "qi2"]),
    ("学期", &["xue2", "qi2"]),
    ("假期", &["jia4", "qi2"]),
    ("研究", &["yan2", "jiu4"]),
    ("追究", &["zhui1", "jiu4"]),
    ("究竟", &["jiu4", "jing4"]),
    ("危险", &["wei2", "xian3"]),
    ("微笑", &["wei2", "xiao4"]),
    ("微微", &["wei2", "wei2"]),
    ("微生物", &["wei2", "sheng1", "wu4"]),
    ("微波", &["wei2", "bo1"]),
    ("微妙", &["wei2", "miao4"]),
    ("企业", &["qi4", "ye4"]),
    ("企图", &["qi4", "tu2"]),
    ("企鹅", &["qi4", "e2"]),
    ("品质", &["pin3", "zhi2"]),
    ("质量", &["zhi2", "liang4"]),
    ("材质", &["cai2", "zhi2"]),
    ("素质", &["su4", "zhi2"]),
    ("体质", &["ti3", "zhi2"]),
    ("本质", &["ben3", "zhi2"]),
    ("实质", &["shi2", "zhi2"]),
    ("性质", &["xing4", "zhi2"]),
    ("攻击", &["gong1", "ji2"]),
    ("打击", &["da3", "ji2"]),
    ("点击", &["dian3", "ji2"]),
    ("冲击", &["chong1", "ji2"]),
    ("射击", &["she4", "ji2"]),
    ("反击", &["fan3", "ji2"]),
    ("袭击", &["xi2", "ji2"]),
    ("游击", &["you2", "ji2"]),
    ("法国", &["fa4", "guo2"]),
    ("法语", &["fa4", "yu3"]),
    ("法文", &["fa4", "wen2"]),
    ("俄国", &["e4", "guo2"]),
    ("俄罗斯", &["e4", "luo2", "si1"]),
    ("发酵", &["fa1", "xiao4"]),
    ("角色", &["jiao3", "se4"]),
    ("主角", &["zhu3", "jiao3"]),
    ("配角", &["pei4", "jiao3"]),
    ("牛仔裤", &["niu2", "zai3", "ku4"]),
    ("高丽菜", &["gao1", "li2", "cai4"]),
    ("蛤蜊", &["ge2", "li2"]),
    ("曝光", &["pu4", "guang1"]),
    ("亚洲", &["ya3", "zhou1"]),
    ("亚军", &["ya3", "jun1"]),
    ("步骤", &["bu4", "zou4"]),
    ("剖析", &["pou3", "xi1"]),
    ("储存", &["chu2", "cun2"]),
    ("储蓄", &["chu2", "xu4"]),
    ("储值", &["chu2", "zhi2"]),
    ("塑胶", &["su4", "jiao1"]),
    ("塑料", &["su4", "liao4"]),
    ("暂时", &["zan4", "shi2"]),
    ("滑稽", &["hua2", "ji1"]),
    ("从容", &["cong1", "rong2"]),
    ("友谊", &["you3", "yi2"]),
    ("成绩", &["cheng2", "ji1"]),
    ("寂寞", &["ji2", "mo4"]),
    ("欣赏", &["xin1", "shang3"]),
    ("悬崖", &["xuan2", "ya2"]),
    ("伪装", &["wei4", "zhuang1"]),
    ("虚伪", &["xu1", "wei4"]),
    ("室友", &["shi4", "you3"]),
    ("教室", &["jiao4", "shi4"]),
    ("办公室", &["ban4", "gong1", "shi4"]),
    ("休息室", &["xiu1", "xi2", "shi4"]),
    ("资讯", &["zi1", "xun4"]),
    ("讯号", &["xun4", "hao4"]),
    ("视讯", &["shi4", "xun4"]),
    ("通讯", &["tong1", "xun4"]),
    ("比萨", &["bi3", "sa4"]),
    ("包括", &["bao1", "kuo4"]),
    ("应该", &["ying1", "gai1"]),
    ("因为", &["yin1", "wei4"]),
    ("成为", &["cheng2", "wei2"]),
    ("行为", &["xing2", "wei2"]),
    ("作为", &["zuo4", "wei2"]),
    ("认为", &["ren4", "wei2"]),
    ("以为", &["yi3", "wei2"]),
    ("混合", &["hun4", "he2"]),
    ("混淆", &["hun4", "yao2"]),
    ("附和", &["fu4", "he4"]),
    ("触控", &["chu4", "kong4"]),
    ("接触", &["jie1", "chu4"]),
    ("提供", &["ti2", "gong1"]),
    ("供应", &["gong1", "ying4"]),
    ("绯闻", &["fei1", "wen2"]),
    ("脊椎", &["ji2", "zhui1"]),
    ("蜗牛", &["wo1", "niu2"]),
    ("惩罚", &["cheng2", "fa2"]),
    ("讽刺", &["feng4", "ci4"]),
    ("倾斜", &["qing1", "xie2"]),
    ("倾听", &["qing1", "ting1"]),
    ("卓越", &["zhuo2", "yue4"]),
    ("酝酿", &["yun4", "niang4"]),
    ("氛围", &["fen1", "wei2"]),
    ("潜伏", &["qian2", "fu2"]),
    ("潜力", &["qian2", "li4"]),
    ("潜水", &["qian2", "shui3"]),
    ("扮演", &["ban4", "yan3"]),
    ("档案", &["dang3", "an4"]),
    ("档次", &["dang3", "ci4"]),
    ("捷运", &["jie2", "yun4"]),
    ("高铁", &["gao1", "tie3"]),
    ("卤肉饭", &["lu3", "rou4", "fan4"]),
    ("凤梨", &["feng4", "li2"]),
    ("咸酥鸡", &["xian2", "su1", "ji1"]),
    ("西门町", &["xi1", "men2", "ding1"]),
    ("垦丁", &["ken3", "ding1"]),
    ("澎湖", &["peng2", "hu2"]),
    ("基隆", &["ji1", "long2"]),
    ("新竹", &["xin1", "zhu2"]),
    ("宜兰", &["yi2", "lan2"]),
    ("屏东", &["ping2", "dong1"]),
    ("花莲", &["hua1", "lian2"]),
    ("嘉义", &["jia1", "yi4"]),
    ("彰化", &["zhang1", "hua4"]),
    ("桃园", &["tao2", "yuan2"]),
    ("台中", &["tai2", "zhong1"]),
    ("台南", &["tai2", "nan2"]),
    ("台北", &["tai2", "bei3"]),
    ("高雄", &["gao1", "xiong2"]),
    ("淡水", &["dan4", "shui3"]),
    ("九份", &["jiu3", "fen4"]),
    ("日月潭", &["ri4", "yue4", "tan2"]),
    ("阿里山", &["a1", "li3", "shan1"]),
    // Additional audited Taiwan place names
    ("木栅", &["mu4", "zha4"]),
    ("中和", &["zhong1", "he2"]),
    ("永和", &["yong3", "he2"]),
    ("汐止", &["xi4", "zhi3"]),
    ("中坜", &["zhong1", "li4"]),
    ("斗六", &["dou3", "liu4"]),
    ("埔里", &["pu3", "li3"]),
    ("大埔", &["da4", "pu3"]),
    ("新埔", &["xin1", "pu3"]),
    ("埔心", &["pu3", "xin1"]),
    ("盐埕", &["yan2", "cheng2"]),
    ("楠梓", &["nan2", "zi3"]),
    ("苓雅", &["ling2", "ya3"]),
    ("石碇", &["shi2", "ding4"]),
    ("太麻里", &["tai4", "ma2", "li3"]),
    ("瑞穗", &["rui4", "sui4"]),
    ("头份", &["tou2", "fen4"]),
    ("马祖", &["ma3", "zu3"]),
    // Protected 和-compounds (never conjunction han4)
    ("太和", &["tai4", "he2"]),
    ("共和", &["gong4", "he2"]),
    ("共和国", &["gong4", "he2", "guo2"]),
    ("和牛", &["he2", "niu2"]),
    ("和风", &["he2", "feng1"]),
    ("和室", &["he2", "shi4"]),
    ("和声", &["he2", "sheng1"]),
    ("和气", &["he2", "qi4"]),
    ("和服", &["he2", "fu2"]),
    ("和纸", &["he2", "zhi3"]),
    ("和食", &["he2", "shi2"]),
    ("和弦", &["he2", "xian2"]),
    ("和解", &["he2", "jie3"]),
    ("和尚", &["he2", "shang4"]),
    ("和谐", &["he2", "xie2"]),
    ("和平", &["he2", "ping2"]),
    ("和缓", &["he2", "huan3"]),
    ("和蔼", &["he2", "ai3"]),
    ("和睦", &["he2", "mu4"]),
    ("温和", &["wen1", "he2"]),
    ("柔和", &["rou2", "he2"]),
    ("平和", &["ping2", "he2"]),
    ("饱和", &["bao3", "he2"]),
    ("总和", &["zong3", "he2"]),
    ("调和", &["tiao2", "he2"]),
    ("唱和", &["chang4", "he4"]),
    ("应和", &["ying4", "he4"]),
    // Protected non-particle 蛤 compounds (before spoken particle 蛤 -> ha2)
    ("蛤蟆", &["ha2", "ma5"]),
    // Audited Taiwan polyphones, food terms, and lexical divergences
    ("游说", &["you2", "shui4"]),
    ("重创", &["zhong4", "chuang1"]),
    ("教授", &["jiao4", "shou4"]),
    ("下载", &["xia4", "zai4"]),
    ("转载", &["zhuan3", "zai4"]),
    ("载入", &["zai4", "ru4"]),
    ("抽血", &["chou1", "xie3"]),
    ("验血", &["yan4", "xie3"]),
    ("捐血", &["juan1", "xie3"]),
    ("流血", &["liu2", "xie3"]),
    ("猪血糕", &["zhu1", "xie3", "gao1"]),
    ("米血糕", &["mi3", "xie3", "gao1"]),
    ("蚵仔煎", &["e2", "a1", "jian1"]),
    ("蚵仔面线", &["e2", "a1", "mian4", "xian4"]),
    ("蚵仔", &["e2", "a1"]),
    ("肉燥饭", &["rou4", "zao4", "fan4"]),
    ("刈包", &["gua4", "bao1"]),
    ("甜不辣", &["tian2", "bu4", "la4"]),
    ("麻糬", &["ma2", "shu3"]),
    ("碗粿", &["wan3", "guo3"]),
    ("草仔粿", &["cao3", "a1", "guo3"]),
    ("危机", &["wei2", "ji1"]),
    ("危害", &["wei2", "hai4"]),
    ("危急", &["wei2", "ji2"]),
    ("酵素", &["xiao4", "su4"]),
    ("酵母", &["xiao4", "mu3"]),
    ("东南亚", &["dong1", "nan2", "ya3"]),
    ("亚太", &["ya3", "tai4"]),
    ("亚马逊", &["ya3", "ma3", "xun4"]),
    ("解剖", &["jie3", "pou3"]),
    ("突然", &["tu2", "ran2"]),
    ("突破", &["tu2", "po4"]),
    ("冲突", &["chong1", "tu2"]),
    ("珍惜", &["zhen1", "xi2"]),
    ("可惜", &["ke3", "xi2"]),
    ("奇迹", &["qi2", "ji1"]),
    ("古迹", &["gu3", "ji1"]),
    ("痕迹", &["hen2", "ji1"]),
    ("足迹", &["zu2", "ji1"]),
    ("夕阳", &["xi4", "yang2"]),
    ("除夕", &["chu2", "xi4"]),
    ("七夕", &["qi1", "xi4"]),
    ("昔日", &["xi2", "ri4"]),
    ("携带", &["xi1", "dai4"]),
    ("携手", &["xi1", "shou3"]),
    ("框架", &["kuang1", "jia4"]),
    ("边框", &["bian1", "kuang1"]),
    ("堤防", &["ti2", "fang2"]),
    ("河堤", &["he2", "ti2"]),
    ("嘲讽", &["chao2", "feng4"]),
    ("脊髓", &["ji2", "sui3"]),
    ("存档", &["cun2", "dang3"]),
    ("搭档", &["da1", "dang3"]),
    ("档期", &["dang3", "qi2"]),
    ("高档", &["gao1", "dang3"]),
    ("拙劣", &["zhuo2", "lie4"]),
    ("讯息", &["xun4", "xi2"]),
    ("利息", &["li4", "xi2"]),
    ("作息", &["zuo4", "xi2"]),
    ("综合", &["zong4", "he2"]),
    ("综艺", &["zong4", "yi4"]),
    ("拥抱", &["yong3", "bao4"]),
    ("拥有", &["yong3", "you3"]),
    ("拥挤", &["yong3", "ji3"]),
    ("拥护", &["yong3", "hu4"]),
    // De-neutralized common Taiwan full-tone words
    ("喜欢", &["xi3", "huan1"]),
    ("朋友", &["peng2", "you3"]),
    ("东西", &["dong1", "xi1"]),
    ("眼睛", &["yan3", "jing1"]),
    ("耳朵", &["er3", "duo1"]),
    ("意思", &["yi4", "si1"]),
    ("事情", &["shi4", "qing2"]),
    ("时候", &["shi2", "hou4"]),
    ("地方", &["di4", "fang1"]),
    ("明白", &["ming2", "bai2"]),
    ("清楚", &["qing1", "chu3"]),
    ("衣服", &["yi1", "fu2"]),
    ("先生", &["xian1", "sheng1"]),
    ("学生", &["xue2", "sheng1"]),
    ("消息", &["xiao1", "xi2"]),
    ("休息", &["xiu1", "xi2"]),
    ("便宜", &["pian2", "yi2"]),
    ("客气", &["ke4", "qi4"]),
    ("力气", &["li4", "qi4"]),
    ("脾气", &["pi2", "qi4"]),
    ("运气", &["yun4", "qi4"]),
    ("舒服", &["shu1", "fu2"]),
    ("厉害", &["li4", "hai4"]),
    ("热闹", &["re4", "nao4"]),
    ("告诉", &["gao4", "su4"]),
    ("认识", &["ren4", "shi4"]),
    ("知道", &["zhi1", "dao4"]),
    ("商量", &["shang1", "liang2"]),
    ("打听", &["da3", "ting1"]),
    ("答应", &["da1", "ying4"]),
    ("照顾", &["zhao4", "gu4"]),
    ("收拾", &["shou1", "shi2"]),
    ("打算", &["da3", "suan4"]),
    ("精神", &["jing1", "shen2"]),
    ("讲究", &["jiang3", "jiu4"]),
    ("漂亮", &["piao4", "liang4"]),
    ("聪明", &["cong1", "ming2"]),
    ("关系", &["guan1", "xi4"]),
    ("月亮", &["yue4", "liang4"]),
    ("玻璃", &["bo1", "li2"]),
    ("葡萄", &["pu2", "tao2"]),
    ("豆腐", &["dou4", "fu3"]),
    ("丈夫", &["zhang4", "fu1"]),
    ("点心", &["dian3", "xin1"]),
    ("麻烦", &["ma2", "fan2"]),
    ("护士", &["hu4", "shi4"]),
    ("后面", &["hou4", "mian4"]),
    ("爽快", &["shuang3", "kuai4"]),
    ("马虎", &["ma3", "hu3"]),
    ("师傅", &["shi1", "fu4"]),
    ("姑娘", &["gu1", "niang2"]),
    ("核桃", &["he2", "tao2"]),
    ("咳嗽", &["ke2", "sou4"]),
    ("行李", &["xing2", "li3"]),
    ("窗户", &["chuang1", "hu4"]),
    ("口袋", &["kou3", "dai4"]),
    ("脑袋", &["nao3", "dai4"]),
    ("尾巴", &["wei3", "ba1"]),
    ("嘴巴", &["zui3", "ba1"]),
    ("下巴", &["xia4", "ba1"]),
    ("巴掌", &["ba1", "zhang3"]),
    ("萝卜", &["luo2", "bo1"]),
    ("棉花", &["mian2", "hua1"]),
    ("芝麻", &["zhi1", "ma2"]),
    ("甘蔗", &["gan1", "zhe4"]),
    ("老实", &["lao3", "shi2"]),
    ("扎实", &["zha1", "shi2"]),
    ("结实", &["jie1", "shi2"]),
    ("踏实", &["ta4", "shi2"]),
    ("大夫", &["dai4", "fu1"]),
];

/// Single-character Taiwan readings locked as `FixedSpan` so Mainland `mili-yomi-zh`
/// cannot overwrite them even inside arbitrary unseen compounds.
static TAIWAN_LOCKED_CHARS: &[(char, &str)] = &[
    ('期', "qi2"),
    ('微', "wei2"),
    ('企', "qi4"),
    ('击', "ji2"),
    ('伪', "wei4"),
    ('谁', "shei2"),
    ('崖', "ya2"),
    ('筑', "zhu2"),
    ('绩', "ji1"),
    ('谊', "yi2"),
    ('暂', "zan4"),
    ('塑', "su4"),
    ('寂', "ji2"),
    ('液', "ye4"),
    ('骤', "zou4"),
    ('储', "chu2"),
    ('质', "zhi2"),
    ('究', "jiu4"),
    ('危', "wei2"),
    ('酵', "xiao4"),
    ('亚', "ya3"),
    ('剖', "pou3"),
    ('突', "tu2"),
    ('惜', "xi2"),
    ('迹', "ji1"),
    ('夕', "xi4"),
    ('昔', "xi2"),
    ('携', "xi1"),
    ('框', "kuang1"),
    ('堤', "ti2"),
    ('讽', "feng4"),
    ('脊', "ji2"),
    ('档', "dang3"),
    ('拙', "zhuo2"),
    ('汐', "xi4"),
    ('息', "xi2"),
    ('拥', "yong3"),
    ('综', "zong4"),
    ('喔', "o5"),
];

fn phrase_map() -> &'static HashMap<&'static str, &'static [&'static str]> {
    static MAP: OnceLock<HashMap<&'static str, &'static [&'static str]>> = OnceLock::new();
    MAP.get_or_init(|| {
        TAIWAN_LOCKED_PHRASES
            .iter()
            .copied()
            .collect()
    })
}

fn char_reading(ch: char) -> Option<&'static str> {
    TAIWAN_LOCKED_CHARS
        .iter()
        .find(|&&(c, _)| c == ch)
        .map(|&(_, py)| py)
}

/// Apply Taiwan Mandarin `FixedSpan` overrides after phrase lookup and POS rules,
/// before optional neural polyphone disambiguation and clause sandhi.
pub fn apply_taiwan_fixed_overrides(words: &mut [WordUnit]) {
    let map = phrase_map();
    let num_words = words.len();
    if num_words == 0 {
        return;
    }

    // Track tokens locked by Taiwan phrase overrides so later passes leave them intact.
    let mut tw_locked: Vec<Vec<bool>> = words
        .iter()
        .map(|w| vec![false; w.tokens.len()])
        .collect();

    // 1. Cross-word phrase matching (1..=4 adjacent jieba words, max 6 chars).
    let mut wi = 0usize;
    while wi < num_words {
        let mut matched_span = 0usize;
        let max_k = 4.min(num_words - wi);
        for k in (1..=max_k).rev() {
            if words[wi..wi + k]
                .iter()
                .any(|w| w.is_pre_phonemized || w.tokens.is_empty())
            {
                continue;
            }
            let total_chars: usize = words[wi..wi + k].iter().map(|w| w.tokens.len()).sum();
            if !(2..=6).contains(&total_chars) {
                continue;
            }
            let combined: String = words[wi..wi + k]
                .iter()
                .map(|w| w.surface.as_str())
                .collect();
            if let Some(&pys) = map.get(combined.as_str()) {
                if pys.len() == total_chars {
                    let mut pi = 0usize;
                    for off in 0..k {
                        for ti in 0..words[wi + off].tokens.len() {
                            let tok = &mut words[wi + off].tokens[ti];
                            if !tok.no_sandhi {
                                if let Some(parsed) = parse_pinyin(pys[pi]) {
                                    tok.lexical_tone = parsed.tone;
                                    tok.syl = parsed;
                                    tok.source = ResolutionSource::FixedSpan;
                                    tw_locked[wi + off][ti] = true;
                                }
                            }
                            pi += 1;
                        }
                    }
                    matched_span = k;
                    break;
                }
            }
        }
        wi += if matched_span > 0 { matched_span } else { 1 };
    }

    // 2. Intra-word sub-phrase matching for longer glued words (e.g. `办公室里`, `星期三`).
    for (i, w) in words.iter_mut().enumerate() {
        if w.is_pre_phonemized || w.tokens.len() < 3 {
            continue;
        }
        let tlen = w.tokens.len();
        let chars: Vec<char> = w.tokens.iter().map(|t| t.ch).collect();
        let mut ci = 0usize;
        while ci < tlen {
            if tw_locked[i][ci] {
                ci += 1;
                continue;
            }
            let max_sub = (tlen - ci).min(4);
            let mut found = 0usize;
            for sub_len in (2..=max_sub).rev() {
                if sub_len == tlen {
                    continue;
                }
                if tw_locked[i][ci..ci + sub_len].iter().any(|&b| b) {
                    continue;
                }
                let sub: String = chars[ci..ci + sub_len].iter().collect();
                if let Some(&pys) = map.get(sub.as_str()) {
                    if pys.len() == sub_len {
                        for k in 0..sub_len {
                            let tok = &mut w.tokens[ci + k];
                            if !tok.no_sandhi {
                                if let Some(parsed) = parse_pinyin(pys[k]) {
                                    tok.lexical_tone = parsed.tone;
                                    tok.syl = parsed;
                                    tok.source = ResolutionSource::FixedSpan;
                                    tw_locked[i][ci + k] = true;
                                }
                            }
                        }
                        found = sub_len;
                        break;
                    }
                }
            }
            ci += if found > 0 { found } else { 1 };
        }
    }

    // 3. Conjunction `和` -> `han4` in Taiwan Mandarin (never touching `和平`, `和谐`, `温和`, etc.).
    let word_meta: Vec<(String, String)> = words
        .iter()
        .map(|w| (w.surface.clone(), w.pos.clone()))
        .collect();
    for i in 0..num_words {
        if words[i].is_pre_phonemized || words[i].tokens.len() != 1 || tw_locked[i][0] {
            continue;
        }
        let tok = &mut words[i].tokens[0];
        if tok.ch != '和' || tok.no_sandhi || tok.is_locked_phrase() {
            continue;
        }
        let pos = word_meta[i].1.as_str();
        let prev_pos = if i > 0 { word_meta[i - 1].1.as_str() } else { "" };
        let next_pos = if i + 1 < num_words {
            word_meta[i + 1].1.as_str()
        } else {
            ""
        };
        let is_conj = i > 0
            && i + 1 < num_words
            && (pos == "c"
                || (matches!(prev_pos, "n" | "nr" | "ns" | "nt" | "nz" | "r" | "ng")
                    && matches!(
                        next_pos,
                        "n" | "nr" | "ns" | "nt" | "nz" | "r" | "m" | "q" | "ng"
                    )));
        if is_conj {
            if let Some(parsed) = parse_pinyin("han4") {
                tok.lexical_tone = parsed.tone;
                tok.syl = parsed;
                tok.source = ResolutionSource::FixedSpan;
                tw_locked[i][0] = true;
            }
        }
    }

    // 4. Single-character Taiwan overrides & zero-erhua guard locked as `FixedSpan`.
    for (i, w) in words.iter_mut().enumerate() {
        if w.is_pre_phonemized {
            continue;
        }
        let is_single_token = w.tokens.len() == 1;
        for (ti, tok) in w.tokens.iter_mut().enumerate() {
            if tw_locked[i][ti] || tok.no_sandhi {
                continue;
            }
            if tok.ch == '儿' && (tok.is_erhua || tok.syl.tone == 5) {
                if let Some(parsed) = parse_pinyin("er2") {
                    tok.is_erhua = false;
                    tok.lexical_tone = 2;
                    tok.syl = parsed;
                    tok.source = ResolutionSource::FixedSpan;
                }
                continue;
            }
            if tok.ch == '蛤' && is_single_token {
                if let Some(parsed) = parse_pinyin("ha2") {
                    tok.lexical_tone = 2;
                    tok.syl = parsed;
                    tok.source = ResolutionSource::FixedSpan;
                }
                continue;
            }
            if let Some(py) = char_reading(tok.ch) {
                if let Some(parsed) = parse_pinyin(py) {
                    tok.lexical_tone = parsed.tone;
                    tok.syl = parsed;
                    tok.source = ResolutionSource::FixedSpan;
                }
            }
        }
    }
}
