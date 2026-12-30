use zh_frontend::ZhFrontend;

#[cfg(feature = "neural-yomi")]
use std::path::Path;
#[cfg(feature = "neural-yomi")]
use zh_frontend::MiliYomiZh;

fn taiwan_cases() -> Vec<(&'static str, Vec<&'static str>)> {
    vec![
        // Core Mainland-vs-Taiwan lexical divergences
        ("垃圾", vec!["le4", "se4"]),
        ("星期三", vec!["xing1", "qi2", "san1"]),
        ("星期一去", vec!["xing1", "qi2", "yi1", "qu4"]),
        ("研究", vec!["yan2", "jiu4"]),
        ("喜歡", vec!["xi3", "huan1"]),
        ("朋友", vec!["peng2", "you3"]),
        ("企業", vec!["qi4", "ye4"]),
        ("品質", vec!["pin3", "zhi2"]),
        ("危險", vec!["wei2", "xian3"]),
        ("攻擊", vec!["gong1", "ji2"]),
        ("角色", vec!["jiao3", "se4"]),
        ("法國", vec!["fa4", "guo2"]),
        ("俄羅斯", vec!["e4", "luo2", "si1"]),
        ("發酵", vec!["fa1", "xiao4"]),
        ("曝光", vec!["pu4", "guang1"]),
        ("步驟", vec!["bu4", "zou4"]),
        ("儲存", vec!["chu2", "cun2"]),
        ("塑膠", vec!["su4", "jiao1"]),
        ("東西", vec!["dong1", "xi1"]),
        ("我們", vec!["wo3", "men5"]),
        ("桌子", vec!["zhuo1", "zi5"]),
        // Newly audited single-char divergences
        ("突然", vec!["tu2", "ran2"]),
        ("訊息", vec!["xun4", "xi2"]),
        ("珍惜", vec!["zhen1", "xi2"]),
        ("奇蹟", vec!["qi2", "ji1"]),
        ("夕陽", vec!["xi4", "yang2"]),
        ("攜帶", vec!["xi1", "dai4"]),
        ("框架", vec!["kuang1", "jia4"]),
        ("堤防", vec!["ti2", "fang2"]),
        ("諷刺", vec!["feng4", "ci4"]),
        ("脊椎", vec!["ji2", "zhui1"]),
        ("存檔", vec!["cun2", "dang3"]),
        ("拙劣", vec!["zhuo2", "lie4"]),
        ("危機", vec!["wei2", "ji1"]),
        ("酵素", vec!["xiao4", "su4"]),
        ("東南亞", vec!["dong1", "nan2", "ya3"]),
        ("解剖", vec!["jie2", "pou3"]),
        ("綜合", vec!["zong4", "he2"]),
        ("擁抱", vec!["yong3", "bao4"]),
        // Taiwan place names (note 3-3 sandhi: 埔里 pu3 li3 -> pu2 li3)
        ("木柵", vec!["mu4", "zha4"]),
        ("中和", vec!["zhong1", "he2"]),
        ("永和", vec!["yong3", "he2"]),
        ("汐止", vec!["xi4", "zhi3"]),
        ("中壢", vec!["zhong1", "li4"]),
        ("斗六", vec!["dou3", "liu4"]),
        ("大埔", vec!["da4", "pu3"]),
        ("埔里", vec!["pu2", "li3"]),
        ("鹽埕", vec!["yan2", "cheng2"]),
        ("楠梓", vec!["nan2", "zi3"]),
        // 和 conjunction vs protected compounds
        ("我和你", vec!["wo3", "han4", "ni3"]),
        ("和平", vec!["he2", "ping2"]),
        ("和牛", vec!["he2", "niu2"]),
        ("和風", vec!["he2", "feng1"]),
        ("和室", vec!["he2", "shi4"]),
        ("和聲", vec!["he2", "sheng1"]),
        ("和氣", vec!["he2", "qi4"]),
        ("唱和", vec!["chang4", "he4"]),
        // Zero erhua
        ("一點兒", vec!["yi4", "dian3", "er2"]),
        ("花兒", vec!["hua1", "er2"]),
        ("玩兒", vec!["wan2", "er2"]),
        // De-neutralized full-tone words (no Mainland tone-5 leaks)
        ("點心", vec!["dian3", "xin1"]),
        ("麻煩", vec!["ma2", "fan2"]),
        ("護士", vec!["hu4", "shi4"]),
        ("後面", vec!["hou4", "mian4"]),
        ("爽快", vec!["shuang3", "kuai4"]),
        ("核桃", vec!["he2", "tao2"]),
        ("咳嗽", vec!["ke2", "sou4"]),
        ("行李", vec!["xing2", "li3"]),
        ("窗戶", vec!["chuang1", "hu4"]),
        ("尾巴", vec!["wei3", "ba1"]),
        ("嘴巴", vec!["zui3", "ba1"]),
        ("老實", vec!["lao3", "shi2"]),
        // Taiwan food & spoken particles
        ("蚵仔煎", vec!["e2", "a1", "jian1"]),
        ("肉燥飯", vec!["rou4", "zao4", "fan4"]),
        ("蛤蜊", vec!["ge2", "li2"]),
        ("真的假的蛤", vec!["zhen1", "de5", "jia3", "de5", "ha2"]),
        ("好喔", vec!["hao3", "o5"]),
        // Taiwan polyphones
        ("遊說", vec!["you2", "shui4"]),
        ("重創", vec!["zhong4", "chuang1"]),
        ("下載", vec!["xia4", "zai4"]),
        ("教授", vec!["jiao4", "shou4"]),
        // Taiwan Text Normalization (phones without yao1, NT$, units, ℃, 2點, 101)
        (
            "0912-345-678",
            vec!["ling2", "jiu3", "yi1", "er4", "san1", "si4", "wu3", "liu4", "qi1", "ba1"],
        ),
        (
            "02-2345-6789",
            vec!["ling2", "er4", "er4", "san1", "si4", "wu3", "liu4", "qi1", "ba1", "jiu3"],
        ),
        ("打119或110", vec!["da3", "yi1", "yi1", "jiu3", "huo4", "yi1", "yi1", "ling2"]),
        (
            "防疫專線1922",
            vec!["fang2", "yi4", "zhuan1", "xian4", "yi1", "jiu3", "er4", "er4"],
        ),
        ("NT$50", vec!["xin1", "tai2", "bi4", "wu3", "shi2", "yuan2"]),
        ("170cm", vec!["yi4", "bai3", "qi1", "shi2", "gong1", "fen1"]),
        ("60kg", vec!["liu4", "shi2", "gong1", "jin1"]),
        ("25℃", vec!["she4", "shi4", "er4", "shi2", "wu3", "du4"]),
        (
            "下午2點30分",
            vec!["xia4", "wu3", "liang2", "dian3", "san1", "shi2", "fen1"],
        ),
        (
            "台北101大樓",
            vec!["tai2", "bei3", "yi1", "ling2", "yi1", "da4", "lou2"],
        ),
    ]
}

#[test]
fn taiwan_mandarin_rule_only() {
    let fe = ZhFrontend::new();
    for (text, expected) in taiwan_cases() {
        let out = fe.to_zh_l1(text);
        assert_eq!(out.pinyin, expected, "rule-only mismatch for {text}");
        // Ensure no erhua (`er` with tone 5) is emitted
        for (sym, tone) in out.symbols.iter().zip(out.tones.iter()) {
            assert!(
                !(sym == "er" && *tone == 5),
                "unexpected erhua (er5) for {text}: {:?} {:?}",
                out.symbols,
                out.tones
            );
        }
        // Ensure Taiwan phone numbers never emit yao1
        if text.contains("0912") || text.contains("02-") || text.contains("119") || text.contains("1922") {
            assert!(!out.pinyin.iter().any(|p| p == "yao1"), "unexpected yao1 in {text}: {:?}", out.pinyin);
        }
    }
}

#[cfg(feature = "neural-yomi")]
#[test]
fn taiwan_mandarin_with_neural_yomi_fixed_span() {
    let yomi_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("assets_hf/mili-tts/mili-yomi-zh/mili-yomi-zh-q8_0.gguf");
    if !yomi_path.is_file() {
        eprintln!("skipping neural-yomi test: {} not present", yomi_path.display());
        return;
    }
    let fe = ZhFrontend::new();
    let yomi = MiliYomiZh::from_file(&yomi_path).expect("load mili-yomi-zh");

    for (text, expected) in taiwan_cases() {
        let out = fe.to_zh_l1_with_neural(text, &yomi);
        assert_eq!(out.pinyin, expected, "neural-yomi mismatch for {text}");
        for (sym, tone) in out.symbols.iter().zip(out.tones.iter()) {
            assert!(
                !(sym == "er" && *tone == 5),
                "unexpected neural erhua (er5) for {text}: {:?} {:?}",
                out.symbols,
                out.tones
            );
        }
    }

    // Verify neural yomi still disambiguates general polyphones properly
    assert_eq!(fe.to_zh_l1_with_neural("我去銀行領錢", &yomi).pinyin[2..4], ["yin2", "hang2"]);
    assert_eq!(fe.to_zh_l1_with_neural("人在山間行走", &yomi).pinyin[4..6], ["xing2", "zou3"]);
    assert_eq!(fe.to_zh_l1_with_neural("她在台上彈琴", &yomi).pinyin[4..6], ["tan2", "qin2"]);
    assert_eq!(fe.to_zh_l1_with_neural("小心子彈飛過來", &yomi).pinyin[2..4], ["zi3", "dan4"]);
    assert_eq!(fe.to_zh_l1_with_neural("不要重複說", &yomi).pinyin[2..4], ["chong2", "fu4"]);
    assert_eq!(fe.to_zh_l1_with_neural("這個重量很重", &yomi).pinyin[2..4], ["zhong4", "liang4"]);

    // Verify neural yomi emits prosodic breaks on a longer sentence
    let long = fe.to_zh_l1_with_neural(
        "今天星期三我們一起去台北的夜市吃滷肉飯和鹹酥雞然後再把垃圾拿去丟掉",
        &yomi,
    );
    assert!(
        long.symbols.iter().any(|s| s == "#1" || s == "#2"),
        "expected prosodic break #1 or #2 from neural yomi: {:?}",
        long.symbols
    );
    assert!(long.pinyin.windows(2).any(|w| w == ["le4", "se4"]));
    assert!(long.pinyin.windows(2).any(|w| w == ["xing1", "qi2"]));
}
