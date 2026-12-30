#!/usr/bin/env python3
"""Compile MIT/Apache-2.0 upstream Mandarin lexicons into compact binary tables.

Inputs (from data/upstream/ by default):
  - pinyin.txt (mozillazg/pinyin-data, MIT)
  - kMandarin_8105.txt (mozillazg/pinyin-data, MIT)
  - phrase_overwrite.txt (mozillazg/phrase-pinyin-data, MIT)
  - phrase_pinyin.txt (mozillazg/phrase-pinyin-data, MIT)
  - phrase_di.txt (mozillazg/phrase-pinyin-data, MIT)
  - phrase_large_pinyin.txt (mozillazg/phrase-pinyin-data, MIT)
  - TSCharacters.txt (ByVoid/OpenCC, Apache-2.0)
  - TSPhrases.txt (ByVoid/OpenCC, Apache-2.0)
  - jieba_dict.txt (fxsjy/jieba, MIT)

Outputs:
  - data/lexicon.bin
  - data/lexicon.bin.zlib
  - data/opencc_t2s.bin
  - data/opencc_t2s.bin.zlib
  - data/jieba_dict.zlib
  - data/poly_candidates.txt.zlib (when --cpp-polyphones is provided)
"""

from __future__ import annotations

import argparse
import os
import struct
import unicodedata
import zlib
from pathlib import Path

# Exact zh-l1-1 symbol inventory (72 unique symbols)
INITIALS = [
    "b", "p", "m", "f", "d", "t", "n", "l",
    "g", "k", "h", "j", "q", "x",
    "zh", "ch", "sh", "r", "z", "c", "s",
]
INITIAL_OFFSET = 13  # 5 specials + 8 punct/breaks = 13

FINALS = [
    "a", "o", "e", "i", "u", "ü",
    "ai", "ei", "ao", "ou",
    "ia", "ie", "iao", "iu",
    "ua", "uo", "uai", "ui", "üe",
    "an", "en", "ang", "eng", "ong",
    "ian", "in", "iang", "ing", "iong",
    "uan", "un", "uang", "ueng",
    "üan", "ün", "er", "ir", "iz",
]
FINAL_OFFSET = 34  # 13 + 21 = 34

INITIAL_TO_ID = {s: INITIAL_OFFSET + i for i, s in enumerate(INITIALS)}
FINAL_TO_ID = {s: FINAL_OFFSET + i for i, s in enumerate(FINALS)}
INITIAL_MATCH_ORDER = sorted(INITIALS, key=len, reverse=True)

TONE_MAP = {
    "ā": ("a", 1), "á": ("a", 2), "ǎ": ("a", 3), "à": ("a", 4),
    "ō": ("o", 1), "ó": ("o", 2), "ǒ": ("o", 3), "ò": ("o", 4),
    "ē": ("e", 1), "é": ("e", 2), "ě": ("e", 3), "è": ("e", 4),
    "ī": ("i", 1), "í": ("i", 2), "ǐ": ("i", 3), "ì": ("i", 4),
    "ū": ("u", 1), "ú": ("u", 2), "ǔ": ("u", 3), "ù": ("u", 4),
    "ǖ": ("ü", 1), "ǘ": ("ü", 2), "ǚ": ("ü", 3), "ǜ": ("ü", 4),
    "ń": ("n", 2), "ň": ("n", 3), "ǹ": ("n", 4),
    "ḿ": ("m", 2), "m̀": ("m", 4),
    "ế": ("ê", 2), "ề": ("ê", 4),
}

# General standard Mandarin lexical overrides where upstream phrase files miss
# well-known neutral tones or common spoken readings.
# Strictly general Mandarin dictionary entries (not benchmark-specific).
CURATED_OVERRIDES: dict[str, str] = {
    # Standard lexical neutral tones in spoken Mandarin (adapted for Taiwan Mandarin:
    # Mainland-only neutral tones restored to full tones; kinship/particles/true 子·头 kept neutral)
    "东西": "dōng xī",
    "妈妈": "mā ma",
    "爸爸": "bà ba",
    "哥哥": "gē ge",
    "姐姐": "jiě jie",
    "弟弟": "dì di",
    "妹妹": "mèi mei",
    "爷爷": "yé ye",
    "奶奶": "nǎi nai",
    "叔叔": "shū shu",
    "阿姨": "ā yí",
    "喜欢": "xǐ huān",
    "桌子": "zhuō zi",
    "椅子": "yǐ zi",
    "孩子": "hái zi",
    "朋友": "péng yǒu",
    "我们": "wǒ men",
    "你们": "nǐ men",
    "他们": "tā men",
    "她们": "tā men",
    "它们": "tā men",
    "石头": "shí tou",
    "木头": "mù tou",
    "枕头": "zhěn tou",
    "舌头": "shé tou",
    "馒头": "mán tou",
    "骨头": "gǔ tou",
    "拳头": "quán tou",
    "指头": "zhǐ tou",
    "念头": "niàn tou",
    "苗头": "miáo tou",
    "时候": "shí hòu",
    "地方": "dì fāng",
    "明白": "míng bái",
    "清楚": "qīng chǔ",
    "意思": "yì sī",
    "事情": "shì qíng",
    "眼睛": "yǎn jīng",
    "耳朵": "ěr duō",
    "头发": "tóu fà",
    "衣服": "yī fú",
    "先生": "xiān shēng",
    "学生": "xué shēng",
    "消息": "xiāo xí",
    "休息": "xiū xí",
    "便宜": "pián yí",
    "客气": "kè qì",
    "力气": "lì qì",
    "脾气": "pí qì",
    "运气": "yùn qì",
    "暖和": "nuǎn huo",
    "舒服": "shū fú",
    "厉害": "lì hài",
    "热闹": "rè nào",
    "告诉": "gào sù",
    "认识": "rèn shì",
    "知道": "zhī dào",
    "商量": "shāng liáng",
    "打听": "dǎ tīng",
    "答应": "dā yìng",
    "照顾": "zhào gù",
    "收拾": "shōu shí",
    "打算": "dǎ suàn",
    "精神": "jīng shén",
    "讲究": "jiǎng jiù",
    "漂亮": "piào liàng",
    "聪明": "cōng míng",
    "扎实": "zhā shí",
    "老实": "lǎo shí",
    "结实": "jiē shí",
    "踏实": "tà shí",
    "丈夫": "zhàng fū",
    "大夫": "dài fū",
    "关系": "guān xì",
    "太阳": "tài yáng",
    "月亮": "yuè liàng",
    "玻璃": "bō lí",
    "葡萄": "pú táo",
    "萝卜": "luó bō",
    "豆腐": "dòu fǔ",
    "核桃": "hé táo",
    "咳嗽": "ké sòu",
    "行李": "xíng lǐ",
    "窗户": "chuāng hù",
    "钥匙": "yào shi",
    "口袋": "kǒu dài",
    "脑袋": "nǎo dài",
    "尾巴": "wěi bā",
    "嘴巴": "zuǐ bā",
    "下巴": "xià bā",
    "巴掌": "bā zhǎng",
    "一个": "yī ge",
    "舍不得": "shě bù de",
    "老头儿": "lǎo tóu ér",
    "去过": "qù guo",
    "看过": "kàn guo",
    "吃过": "chī guo",
    "听过": "tīng guo",
    "说过": "shuō guo",
    "来过": "lái guo",
    "见过": "jiàn guo",
    # Non-neutral lexical words guaranteed preserved
    "获得": "huò dé",
    "得到": "dé dào",
    "土地": "tǔ dì",
    "了解": "liǎo jiě",
    "着火": "zháo huǒ",
    "过去": "guò qù",
    "电子": "diàn zǐ",
    "原子": "yuán zǐ",
    "种子": "zhǒng zǐ",
    "女子": "nǚ zǐ",
    "分子": "fēn zǐ",
    "粒子": "lì zǐ",
    "哪里": "nǎ lǐ",
    "目的": "mù dì",
    "的确": "dí què",
    "的士": "dī shì",
    "着迷": "zháo mí",
    "沉着": "chén zhuó",
    "过年": "guò nián",
    "过程": "guò chéng",
    "头脑": "tóu nǎo",
    "头痛": "tóu tòng",
    "抬头": "tái tóu",
    "呢喃": "ní nán",
    "酒吧": "jiǔ bā",
    "吗啡": "mǎ fēi",
    # Common polyphone phrases
    "一行人": "yī xíng rén",
    "一行字": "yī háng zì",
    "一行诗": "yī háng shī",
    "一行树": "yī háng shù",
    "一行泪": "yī háng lèi",
    "几行字": "jǐ háng zì",
    "两行字": "liǎng háng zì",
    "两行泪": "liǎng háng lèi",
    "三行字": "sān háng zì",
    "银行": "yín háng",
    "行走": "xíng zǒu",
    "入行": "rù háng",
    "地道": "dì dào",
    "地藏": "dì zàng",
    "朝阳": "zhāo yáng",
    "会计": "kuài jì",
    "开会": "kāi huì",
    "弹琴": "tán qín",
    "子弹": "zǐ dàn",
    "干活": "gàn huó",
    "干净": "gān jìng",
    "率领": "shuài lǐng",
    "效率": "xiào lǜ",
    "落叶": "luò yè",
    "丢三落四": "diū sān là sì",
    "调整": "tiáo zhěng",
    "空调": "kōng tiáo",
    "参与": "cān yù",
    "人参": "rén shēn",
    "差别": "chā bié",
    "出差": "chū chāi",
    "处理": "chǔ lǐ",
    "到处": "dào chù",
    "中间": "zhōng jiān",
    "中奖": "zhòng jiǎng",
    "种类": "zhǒng lèi",
    "种树": "zhòng shù",
    "转身": "zhuǎn shēn",
    "转动": "zhuàn dòng",
    "重来": "chóng lái",
    "重量": "zhòng liàng",
    "成长": "chéng zhǎng",
    "长短": "cháng duǎn",
    "还书": "huán shū",
    "还是": "hái shì",
    "发现": "fā xiàn",
    "数量": "shù liàng",
    "数不清": "shǔ bù qīng",
    "音乐": "yīn yuè",
    "快乐": "kuài lè",
    "都城": "dū chéng",
    "都是": "dōu shì",
}

# Taiwan Mandarin (國語 / zh-TW) lexical overrides, merged with highest priority.
# Keys MUST be Simplified Chinese as produced by OpenCcT2S inside tn::normalize.
TAIWAN_OVERRIDES: dict[str, str] = {
    "垃圾": "lè sè",
    "星期": "xīng qí",
    "星期一": "xīng qí yī",
    "星期二": "xīng qí èr",
    "星期三": "xīng qí sān",
    "星期四": "xīng qí sì",
    "星期五": "xīng qí wǔ",
    "星期六": "xīng qí liù",
    "星期日": "xīng qí rì",
    "星期天": "xīng qí tiān",
    "期待": "qí dài",
    "日期": "rì qí",
    "期间": "qí jiān",
    "定期": "dìng qí",
    "学期": "xué qí",
    "假期": "jià qí",
    "研究": "yán jiù",
    "追究": "zhuī jiù",
    "究竟": "jiù jìng",
    "危险": "wéi xiǎn",
    "微笑": "wéi xiào",
    "微微": "wéi wéi",
    "微生物": "wéi shēng wù",
    "微波": "wéi bō",
    "微妙": "wéi miào",
    "企业": "qì yè",
    "企图": "qì tú",
    "企鹅": "qì é",
    "品质": "pǐn zhí",
    "质量": "zhí liàng",
    "材质": "cái zhí",
    "素质": "sù zhí",
    "体质": "tǐ zhí",
    "本质": "běn zhí",
    "实质": "shí zhí",
    "性质": "xìng zhí",
    "攻击": "gōng jí",
    "打击": "dǎ jí",
    "点击": "diǎn jí",
    "冲击": "chōng jí",
    "射击": "shè jí",
    "反击": "fǎn jí",
    "袭击": "xí jí",
    "游击": "yóu jí",
    "法国": "fà guó",
    "法语": "fà yǔ",
    "法文": "fà wén",
    "俄国": "è guó",
    "俄罗斯": "è luó sī",
    "发酵": "fā xiào",
    "角色": "jiǎo sè",
    "主角": "zhǔ jiǎo",
    "配角": "pèi jiǎo",
    "牛仔裤": "niú zǎi kù",
    "高丽菜": "gāo lí cài",
    "蛤蜊": "gé lí",
    "曝光": "pù guāng",
    "亚洲": "yǎ zhōu",
    "亚军": "yǎ jūn",
    "步骤": "bù zòu",
    "剖析": "pǒu xī",
    "储存": "chú cún",
    "储蓄": "chú xù",
    "储值": "chú zhí",
    "塑胶": "sù jiāo",
    "塑料": "sù liào",
    "暂时": "zàn shí",
    "滑稽": "huá jī",
    "从容": "cōng róng",
    "友谊": "yǒu yí",
    "成绩": "chéng jī",
    "寂寞": "jí mò",
    "欣赏": "xīn shǎng",
    "悬崖": "xuán yá",
    "伪装": "wèi zhuāng",
    "虚伪": "xū wèi",
    "室友": "shì yǒu",
    "教室": "jiào shì",
    "办公室": "bàn gōng shì",
    "休息室": "xiū xí shì",
    "资讯": "zī xùn",
    "讯号": "xùn hào",
    "视讯": "shì xùn",
    "通讯": "tōng xùn",
    "比萨": "bǐ sà",
    "包括": "bāo kuò",
    "应该": "yīng gāi",
    "因为": "yīn wèi",
    "成为": "chéng wéi",
    "行为": "xíng wéi",
    "作为": "zuò wéi",
    "认为": "rèn wéi",
    "以为": "yǐ wéi",
    "混合": "hùn hé",
    "混淆": "hùn yáo",
    "附和": "fù hè",
    "触控": "chù kòng",
    "接触": "jiē chù",
    "提供": "tí gōng",
    "供应": "gōng yìng",
    "绯闻": "fēi wén",
    "脊椎": "jí zhuī",
    "蜗牛": "wō niú",
    "惩罚": "chéng fá",
    "讽刺": "fèng cì",
    "倾斜": "qīng xié",
    "倾听": "qīng tīng",
    "卓越": "zhuó yuè",
    "酝酿": "yùn niàng",
    "氛围": "fēn wéi",
    "潜伏": "qián fú",
    "潜力": "qián lì",
    "潜水": "qián shuǐ",
    "扮演": "bàn yǎn",
    "档案": "dǎng àn",
    "档次": "dǎng cì",
    "捷运": "jié yùn",
    "高铁": "gāo tiě",
    "卤肉饭": "lǔ ròu fàn",
    "凤梨": "fèng lí",
    "咸酥鸡": "xián sū jī",
    "西门町": "xī mén dīng",
    "垦丁": "kěn dīng",
    "澎湖": "péng hú",
    "基隆": "jī lóng",
    "新竹": "xīn zhú",
    "宜兰": "yí lán",
    "屏东": "píng dōng",
    "花莲": "huā lián",
    "嘉义": "jiā yì",
    "彰化": "zhāng huà",
    "桃园": "táo yuán",
    "台中": "tái zhōng",
    "台南": "tái nán",
    "台北": "tái běi",
    "高雄": "gāo xióng",
    "淡水": "dàn shuǐ",
    "九份": "jiǔ fèn",
    "日月潭": "rì yuè tán",
    "阿里山": "ā lǐ shān",
    # Additional audited Taiwan place names
    "木栅": "mù zhà",
    "中和": "zhōng hé",
    "永和": "yǒng hé",
    "汐止": "xì zhǐ",
    "中坜": "zhōng lì",
    "斗六": "dǒu liù",
    "埔里": "pǔ lǐ",
    "大埔": "dà pǔ",
    "新埔": "xīn pǔ",
    "埔心": "pǔ xīn",
    "盐埕": "yán chéng",
    "楠梓": "nán zǐ",
    "苓雅": "líng yǎ",
    "石碇": "shí dìng",
    "太麻里": "tài má lǐ",
    "瑞穗": "ruì suì",
    "头份": "tóu fèn",
    "马祖": "mǎ zǔ",
    # Protected 和-compounds (must stay hé/hè, never conjunction hàn)
    "太和": "tài hé",
    "共和": "gòng hé",
    "共和国": "gòng hé guó",
    "和牛": "hé niú",
    "和风": "hé fēng",
    "和室": "hé shì",
    "和声": "hé shēng",
    "和气": "hé qì",
    "和服": "hé fú",
    "和纸": "hé zhǐ",
    "和食": "hé shí",
    "和弦": "hé xián",
    "和解": "hé jiě",
    "和尚": "hé shàng",
    "和谐": "hé xié",
    "和平": "hé píng",
    "和缓": "hé huǎn",
    "和蔼": "hé ǎi",
    "和睦": "hé mù",
    "温和": "wēn hé",
    "柔和": "róu hé",
    "平和": "píng hé",
    "饱和": "bǎo hé",
    "总和": "zǒng hé",
    "调和": "tiáo hé",
    "唱和": "chàng hè",
    "应和": "yìng hè",
    # Audited Taiwan polyphones, food terms, and lexical divergences
    "游说": "yóu shuì",
    "重创": "zhòng chuāng",
    "教授": "jiào shòu",
    "下载": "xià zài",
    "转载": "zhuǎn zài",
    "载入": "zài rù",
    "抽血": "chōu xiě",
    "验血": "yàn xiě",
    "捐血": "juān xiě",
    "流血": "liú xiě",
    "猪血糕": "zhū xiě gāo",
    "米血糕": "mǐ xiě gāo",
    "蚵仔煎": "é ā jiān",
    "蚵仔面线": "é ā miàn xiàn",
    "蚵仔": "é ā",
    "肉燥饭": "ròu zào fàn",
    "刈包": "guà bāo",
    "甜不辣": "tián bù là",
    "麻糬": "má shǔ",
    "碗粿": "wǎn guǒ",
    "草仔粿": "cǎo ā guǒ",
    "危机": "wéi jī",
    "危害": "wéi hài",
    "危急": "wéi jí",
    "酵素": "xiào sù",
    "酵母": "xiào mǔ",
    "东南亚": "dōng nán yǎ",
    "亚太": "yǎ tài",
    "亚马逊": "yǎ mǎ xùn",
    "解剖": "jiě pǒu",
    "突然": "tú rán",
    "突破": "tú pò",
    "冲突": "chōng tú",
    "珍惜": "zhēn xí",
    "可惜": "kě xí",
    "奇迹": "qí jī",
    "古迹": "gǔ jī",
    "痕迹": "hén jī",
    "足迹": "zú jī",
    "夕阳": "xì yáng",
    "除夕": "chú xì",
    "七夕": "qī xì",
    "昔日": "xí rì",
    "携带": "xī dài",
    "携手": "xī shǒu",
    "框架": "kuāng jià",
    "边框": "biān kuāng",
    "堤防": "tí fáng",
    "河堤": "hé tí",
    "嘲讽": "cháo fèng",
    "脊髓": "jí suǐ",
    "存档": "cún dǎng",
    "搭档": "dā dǎng",
    "档期": "dǎng qí",
    "高档": "gāo dǎng",
    "拙劣": "zhuó liè",
    "讯息": "xùn xí",
    "利息": "lì xí",
    "作息": "zuò xí",
    "综合": "zòng hé",
    "综艺": "zòng yì",
    "拥抱": "yǒng bào",
    "拥有": "yǒng yǒu",
    "拥挤": "yǒng jǐ",
    "拥护": "yǒng hù",
    "点心": "diǎn xīn",
    "麻烦": "má fán",
    "护士": "hù shì",
    "后面": "hòu miàn",
    "爽快": "shuǎng kuài",
    "马虎": "mǎ hǔ",
    "师傅": "shī fù",
    "姑娘": "gū niáng",
    "棉花": "mián huā",
    "芝麻": "zhī má",
    "甘蔗": "gān zhè",
}

# Single-character default readings where Taiwan Mandarin differs across nearly all compounds.
TAIWAN_SINGLE_CHAR_DEFAULTS: dict[str, str] = {
    "期": "qí",
    "微": "wéi",
    "企": "qì",
    "击": "jí",
    "伪": "wèi",
    "谁": "shéi",
    "崖": "yá",
    "筑": "zhú",
    "绩": "jī",
    "谊": "yí",
    "暂": "zàn",
    "塑": "sù",
    "寂": "jí",
    "液": "yè",
    "骤": "zòu",
    "储": "chú",
    "危": "wéi",
    "酵": "xiào",
    "亚": "yǎ",
    "剖": "pǒu",
    "突": "tú",
    "惜": "xí",
    "迹": "jī",
    "夕": "xì",
    "昔": "xí",
    "携": "xī",
    "框": "kuāng",
    "堤": "tí",
    "讽": "fèng",
    "脊": "jí",
    "档": "dǎng",
    "拙": "zhuó",
    "汐": "xì",
    "息": "xí",
    "拥": "yǒng",
    "综": "zòng",
    "喔": "o",
}

# Characters allowed to keep neutral tone 5 in upstream phrase files for Taiwan Mandarin.
TW_NEUTRAL_ALLOWED = set("的了着过吗呢吧啊啦嘛呀哦喔哟们么子头个得地")


def decode_marked_pinyin(token: str) -> tuple[str, int]:
    """Decode tone-marked pinyin like 'nǚ' or 'le' into (base_ascii_or_u_umlaut, tone 1..5)."""
    s = unicodedata.normalize("NFC", token.strip().lower())
    tone = 5
    out: list[str] = []
    for ch in s:
        if ch in TONE_MAP:
            base, t = TONE_MAP[ch]
            out.append(base)
            tone = t
        elif ch == "\u0304":
            tone = 1
        elif ch == "\u0301":
            tone = 2
        elif ch == "\u030c":
            tone = 3
        elif ch == "\u0300":
            tone = 4
        else:
            out.append(ch)
    return "".join(out), tone


def parse_syllable(base: str, tone: int) -> tuple[int, int, int, str]:
    """Return (initial_id_or_255, final_id, tone, cpp_pinyin_str)."""
    assert 1 <= tone <= 5, f"invalid tone {tone} for {base}"
    raw = base.replace("v", "ü").replace("u:", "ü")

    # Canonical CPP pinyin string (uses u: for lü/nü/lüe/nüe, u for ju/qu/xu/yu)
    if raw == "ê":
        cpp_base = "e"
        return 0xFF, FINAL_TO_ID["e"], tone, f"{cpp_base}{tone}"
    if raw == "hm":
        return INITIAL_TO_ID["h"], FINAL_TO_ID["eng"], tone, f"hm{tone}"
    if raw == "hng":
        return INITIAL_TO_ID["h"], FINAL_TO_ID["eng"], tone, f"hng{tone}"
    if raw == "m":
        return INITIAL_TO_ID["m"], FINAL_TO_ID["o"], tone, f"m{tone}"
    if raw == "n":
        return 0xFF, FINAL_TO_ID["en"], tone, f"n{tone}"
    if raw == "ng":
        return 0xFF, FINAL_TO_ID["eng"], tone, f"ng{tone}"
    if raw == "wong":
        return 0xFF, FINAL_TO_ID["ueng"], tone, f"weng{tone}"

    if raw in ("lü", "nü", "lüe", "nüe", "lüan", "nüan", "lün", "nün"):
        cpp_base = raw.replace("ü", "u:")
    else:
        cpp_base = raw.replace("ü", "u")

    init_id = 0xFF
    fin = raw

    if raw.startswith("y"):
        rem = raw[1:]
        if rem in ("i", "in", "ing"):
            fin = rem
        elif rem.startswith("u"):
            fin = "ü" + rem[1:]
        elif rem == "ou":
            fin = "iu"
        elif rem == "o":
            fin = "o"
        else:
            fin = "i" + rem
    elif raw.startswith("w"):
        rem = raw[1:]
        if rem == "u":
            fin = "u"
        elif rem == "ei":
            fin = "ui"
        elif rem == "en":
            fin = "un"
        else:
            fin = "u" + rem
    else:
        matched_init = ""
        for ini in INITIAL_MATCH_ORDER:
            if raw.startswith(ini):
                matched_init = ini
                init_id = INITIAL_TO_ID[ini]
                fin = raw[len(ini):]
                break
        if matched_init in ("j", "q", "x") and fin.startswith("u"):
            fin = "ü" + fin[1:]
        elif matched_init in ("zh", "ch", "sh", "r") and fin == "i":
            fin = "ir"
        elif matched_init in ("z", "c", "s") and fin == "i":
            fin = "iz"
        if fin == "iou":
            fin = "iu"
        elif fin == "uei":
            fin = "ui"
        elif fin == "uen":
            fin = "un"
        elif fin == "io":
            fin = "o"

    if fin not in FINAL_TO_ID:
        raise ValueError(f"Unmapped syllable: base={base!r}, tone={tone}, fin={fin!r}")

    return init_id, FINAL_TO_ID[fin], tone, f"{cpp_base}{tone}"


def normalize_yi_bu(ch: str, base: str, tone: int) -> tuple[str, int]:
    """Normalize pre-baked 一/不 sandhi inside phrase entries back to lexical yi1/bu4,
    and normalize any Mainland erhua `er5` back to Taiwan lexical `er2`."""
    if ch == "一" and base == "yi":
        return "yi", 1
    if ch == "不" and base == "bu":
        return "bu", 4
    if ch == "儿" and base == "er" and tone == 5:
        return "er", 2
    return base, tone


def compile_lexicon(upstream_dir: Path, out_path: Path) -> None:
    # Intern unique syllables -> u16 id
    syl_to_id: dict[tuple[int, int, int, str], int] = {}
    syl_list: list[tuple[int, int, int, str]] = []

    def intern(base: str, tone: int) -> int:
        key = parse_syllable(base, tone)
        sid = syl_to_id.get(key)
        if sid is None:
            sid = len(syl_list)
            assert sid < 0xFFFE, "SyllableId overflow"
            syl_to_id[key] = sid
            syl_list.append(key)
        return sid

    # 1. Load single-char defaults and valid candidate readings from pinyin.txt
    char_default: dict[int, int] = {}
    char_candidates: dict[int, set[int]] = {}
    with open(upstream_dir / "pinyin.txt", encoding="utf-8") as f:
        for line in f:
            s = line.split("#", 1)[0].strip()
            if not s or ":" not in s:
                continue
            k, v = s.split(":", 1)
            cp = int(k.strip()[2:], 16)
            parts = [p.strip() for p in v.strip().split(",") if p.strip()]
            cands = set()
            for idx_p, part in enumerate(parts):
                base, tone = decode_marked_pinyin(part)
                sid = intern(base, tone)
                cands.add(sid)
                if idx_p == 0:
                    char_default[cp] = sid
            char_candidates[cp] = cands

    # Verify kMandarin_8105.txt consistency (override if any entry differs)
    km_path = upstream_dir / "kMandarin_8105.txt"
    if km_path.exists():
        with open(km_path, encoding="utf-8") as f:
            for line in f:
                s = line.split("#", 1)[0].strip()
                if not s or ":" not in s:
                    continue
                k, v = s.split(":", 1)
                cp = int(k.strip()[2:], 16)
                first = v.strip().split(",")[0].strip()
                base, tone = decode_marked_pinyin(first)
                sid = intern(base, tone)
                char_default[cp] = sid
                char_candidates.setdefault(cp, set()).add(sid)

    # 2. Load phrases in ascending priority order so higher priority overwrites lower
    # Priority: curated_overrides > phrase_overwrite.txt > phrase_pinyin.txt > phrase_di.txt > phrase_large_pinyin.txt
    phrases: dict[str, list[int]] = {}
    # Track empirical reading frequency per char across MIT phrase lexicons
    # (excluding phrase_di.txt which is exclusively adverbial `X地 -> de5`).
    from collections import Counter, defaultdict
    char_freq: dict[int, Counter[int]] = defaultdict(Counter)

    def ingest_phrase_file(path: Path, freq_weight: int) -> int:
        added = 0
        deneutralized = 0
        skipped_typo = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                s = line.split("#", 1)[0].strip()
                if not s or ":" not in s:
                    continue
                k, v = s.split(":", 1)
                phrase = k.strip()
                if not phrase or "_" in phrase or len(phrase) < 2:
                    continue
                tokens = v.strip().split()
                if len(tokens) != len(phrase):
                    continue
                # Skip corrupted upstream entries like `一定地: yí deng de`
                if phrase.startswith("一定") and decode_marked_pinyin(tokens[1])[0] == "deng":
                    skipped_typo += 1
                    continue
                sids = []
                for idx_c, (ch, tok) in enumerate(zip(phrase, tokens)):
                    base, tone = decode_marked_pinyin(tok)
                    base, tone = normalize_yi_bu(ch, base, tone)
                    if (
                        tone == 5
                        and ch not in TW_NEUTRAL_ALLOWED
                        and not (idx_c > 0 and phrase[idx_c - 1] == ch)
                        and ord(ch) in char_default
                    ):
                        sid = char_default[ord(ch)]
                        deneutralized += 1
                    else:
                        sid = intern(base, tone)
                    sids.append(sid)
                    if freq_weight > 0:
                        char_freq[ord(ch)][sid] += freq_weight
                phrases[phrase] = sids
                added += 1
        if deneutralized or skipped_typo:
            print(f"    (de-neutralized {deneutralized:,} tone-5 leaks, skipped {skipped_typo} typos in {path.name})")
        return added

    for fname, weight in [
        ("phrase_large_pinyin.txt", 1),
        ("phrase_di.txt", 0),
        ("phrase_pinyin.txt", 2),
        ("phrase_overwrite.txt", 2),
    ]:
        n = ingest_phrase_file(upstream_dir / fname, weight)
        print(f"  loaded {fname}: {n:,} phrases")

    # Re-rank single-char defaults when MIT phrase lexicons show a clear >=2x majority
    # for another valid reading from pinyin.txt (fixing Unihan alphabetical/archaic first-readings
    # like 佛 fu2->fo2, 勒 lei1->le4, 蛤 ha2->ge2, 什 shen2->shi2, 似 shi4->si4, 长 zhang3->chang2).
    # Function particles, high-freq adverbs, & numerals stay anchored at their canonical lexical defaults.
    protected_chars = set("一不的地得了着过吗呢吧啊啦嘛呀们儿个哪子头更还只干曾都和给好看不省正中当应将少便会朝大")
    reranked = 0
    for cp, cands in char_candidates.items():
        if len(cands) < 2 or chr(cp) in protected_chars:
            continue
        freq = char_freq.get(cp)
        if not freq:
            continue
        valid = [(sid, cnt) for sid, cnt in freq.most_common() if sid in cands]
        if not valid:
            continue
        best_sid, best_cnt = valid[0]
        cur_sid = char_default[cp]
        cur_cnt = freq.get(cur_sid, 0)
        if best_sid != cur_sid and best_cnt >= 3 and best_cnt >= 2 * cur_cnt:
            char_default[cp] = best_sid
            reranked += 1
    print(f"  empirical majority re-ranked polyphone defaults: {reranked}")

    for ch, py_tok in TAIWAN_SINGLE_CHAR_DEFAULTS.items():
        base, tone = decode_marked_pinyin(py_tok)
        sid = intern(base, tone)
        cp = ord(ch)
        char_default[cp] = sid
        char_candidates.setdefault(cp, set()).add(sid)
    print(f"  applied Taiwan single-char defaults: {len(TAIWAN_SINGLE_CHAR_DEFAULTS)}")

    for phrase, py_str in {**CURATED_OVERRIDES, **TAIWAN_OVERRIDES}.items():
        tokens = py_str.strip().split()
        assert len(tokens) == len(phrase), f"Mismatch in curated override {phrase}: {py_str}"
        sids = []
        for ch, tok in zip(phrase, tokens):
            base, tone = decode_marked_pinyin(tok)
            base, tone = normalize_yi_bu(ch, base, tone)
            sids.append(intern(base, tone))
        phrases[phrase] = sids
    print(f"  merged unique phrases: {len(phrases):,}")

    # 3. Closure-preserving delta-filter:
    #    - Keep every phrase where >= 1 char differs from char_default (`delta_keys`).
    #    - Also keep any default-matching phrase containing a proper substring in `delta_keys`
    #      so sub-phrase matching can NEVER corrupt a known default-reading phrase!
    delta_keys: set[str] = set()
    for phrase, sids in phrases.items():
        for ch, sid in zip(phrase, sids):
            if char_default.get(ord(ch)) != sid:
                delta_keys.add(phrase)
                break

    shadow_keys: set[str] = set()
    for phrase in phrases:
        if phrase in delta_keys or len(phrase) < 3:
            continue
        plen = len(phrase)
        found_sub = False
        for i in range(plen):
            for l in range(2, min(plen - i, 6) + 1):
                if l == plen:
                    continue
                if phrase[i : i + l] in delta_keys:
                    found_sub = True
                    break
            if found_sub:
                break
        if found_sub:
            shadow_keys.add(phrase)

    kept_keys = delta_keys | shadow_keys
    delta_phrases: list[tuple[bytes, list[int]]] = []
    max_phrase_chars = 0
    for phrase in kept_keys:
        sids = phrases[phrase]
        delta_phrases.append((phrase.encode("utf-8"), sids))
        if len(phrase) > max_phrase_chars:
            max_phrase_chars = len(phrase)

    delta_phrases.sort(key=lambda x: x[0])
    print(
        f"  delta-filtered phrases: {len(delta_keys):,} delta + {len(shadow_keys):,} shadow "
        f"= {len(delta_phrases):,} total (max_chars={max_phrase_chars})"
    )

    # Split char_default into dense BMP URO (0x4E00..=0x9FFF) and sorted rare table
    bmp_table = [0xFFFF] * (0x9FFF - 0x4E00 + 1)
    rare_chars: list[tuple[int, int]] = []
    for cp, sid in sorted(char_default.items()):
        if 0x4E00 <= cp <= 0x9FFF:
            bmp_table[cp - 0x4E00] = sid
        else:
            rare_chars.append((cp, sid))

    print(
        f"  syllables={len(syl_list)}, bmp_uro_filled={sum(1 for x in bmp_table if x != 0xFFFF)}, "
        f"rare_chars={len(rare_chars)}"
    )

    # Build syllable string blob
    cpp_blob = bytearray()
    syl_records = bytearray()
    for init_id, final_id, tone, cpp_str in syl_list:
        b = cpp_str.encode("ascii")
        off = len(cpp_blob)
        assert off <= 0xFFFF and len(b) <= 0xFF
        cpp_blob.extend(b)
        syl_records.extend(struct.pack("<BBBBH", init_id, final_id, tone, len(b), off))

    # Build phrase blobs
    key_blob = bytearray()
    syl_blob = bytearray()
    key_offsets = bytearray()
    syl_offsets = bytearray()
    for key_bytes, sids in delta_phrases:
        key_offsets.extend(struct.pack("<I", len(key_blob)))
        syl_offsets.extend(struct.pack("<I", len(syl_blob) // 2))
        key_blob.extend(key_bytes)
        for sid in sids:
            syl_blob.extend(struct.pack("<H", sid))
    key_offsets.extend(struct.pack("<I", len(key_blob)))
    syl_offsets.extend(struct.pack("<I", len(syl_blob) // 2))

    # Write binary file
    with open(out_path, "wb") as f:
        # Header: magic (8B) + syl_count (u16) + max_phrase_chars (u16) + rare_count (u32) + phrase_count (u32) + cpp_blob_len (u32)
        f.write(b"ZHLEX001")
        f.write(
            struct.pack(
                "<HHIII",
                len(syl_list),
                max_phrase_chars,
                len(rare_chars),
                len(delta_phrases),
                len(cpp_blob),
            )
        )
        f.write(syl_records)
        f.write(cpp_blob)
        f.write(struct.pack(f"<{len(bmp_table)}H", *bmp_table))
        for cp, sid in rare_chars:
            f.write(struct.pack("<IH", cp, sid))
        f.write(key_offsets)
        f.write(syl_offsets)
        f.write(struct.pack("<II", len(key_blob), len(syl_blob)))
        f.write(key_blob)
        f.write(syl_blob)

    print(f"  wrote {out_path} ({out_path.stat().st_size:,} bytes)")


def compile_opencc(upstream_dir: Path, out_path: Path) -> None:
    chars: dict[int, int] = {}
    with open(upstream_dir / "TSCharacters.txt", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split("\t")
            if len(parts) < 2:
                continue
            src = parts[0]
            dst = parts[1].split(" ")[0]
            if len(src) == 1 and len(dst) == 1 and src != dst:
                chars[ord(src)] = ord(dst)

    phrases: dict[str, str] = {}
    max_phrase_chars = 0
    with open(upstream_dir / "TSPhrases.txt", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split("\t")
            if len(parts) < 2:
                continue
            src = parts[0]
            dst = parts[1].split(" ")[0]
            if src and dst and src != dst:
                phrases[src] = dst
                if len(src) > max_phrase_chars:
                    max_phrase_chars = len(src)

    sorted_chars = sorted(chars.items())
    sorted_phrases = sorted((k.encode("utf-8"), v.encode("utf-8")) for k, v in phrases.items())

    src_blob = bytearray()
    dst_blob = bytearray()
    src_offsets = bytearray()
    dst_offsets = bytearray()
    for sb, db in sorted_phrases:
        src_offsets.extend(struct.pack("<I", len(src_blob)))
        dst_offsets.extend(struct.pack("<I", len(dst_blob)))
        src_blob.extend(sb)
        dst_blob.extend(db)
    src_offsets.extend(struct.pack("<I", len(src_blob)))
    dst_offsets.extend(struct.pack("<I", len(dst_blob)))

    with open(out_path, "wb") as f:
        f.write(b"ZHT2S001")
        f.write(struct.pack("<IIHH", len(sorted_chars), len(sorted_phrases), max_phrase_chars, 0))
        for src_cp, dst_cp in sorted_chars:
            f.write(struct.pack("<II", src_cp, dst_cp))
        f.write(src_offsets)
        f.write(dst_offsets)
        f.write(struct.pack("<II", len(src_blob), len(dst_blob)))
        f.write(src_blob)
        f.write(dst_blob)

    print(
        f"  wrote {out_path} ({out_path.stat().st_size:,} bytes; "
        f"chars={len(sorted_chars)}, phrases={len(sorted_phrases)}, max_phrase_chars={max_phrase_chars})"
    )


def normalize_candidate_pinyin(py: str) -> str:
    return py.strip().lower().replace("u:", "v").replace("ü", "v")


def marked_to_candidate_pinyin(token: str) -> str:
    tone = 5
    out: list[str] = []
    for ch in token.strip():
        if ch in TONE_MAP:
            base, t = TONE_MAP[ch]
            out.append(base)
            if t != 5:
                tone = t
        elif ch == "ü":
            out.append("v")
        elif ch == "\u0304":
            tone = 1
        elif ch == "\u0301":
            tone = 2
        elif ch == "\u030c":
            tone = 3
        elif ch == "\u0300":
            tone = 4
        else:
            out.append(ch)
    return normalize_candidate_pinyin("".join(out) + str(tone))


def compile_poly_candidates(
    upstream_dir: Path, cpp_polyphones_path: Path, out_zlib_path: Path
) -> tuple[int, int]:
    """Compile zlib-9 UTF-8 candidate table for supervised multi-reading CPP polyphones.

    Format: `<char>\\t<syl1>,<syl2>,...\\n`, sorted by Unicode codepoint.
    Includes ONLY characters listed in `cpp_polyphones_path` (POLYPHONIC_CHARS.txt)
    that have >= 2 merged candidate readings from MIT `pinyin.txt` + Apache-2.0 CPP.
    """
    from collections import defaultdict

    cands: dict[str, list[str]] = defaultdict(list)
    seen: dict[str, set[str]] = defaultdict(set)

    with open(upstream_dir / "pinyin.txt", encoding="utf-8") as f:
        for line in f:
            left = line.split("#", 1)[0].strip()
            if not left or ":" not in left:
                continue
            cp, pys = left.split(":", 1)
            ch = chr(int(cp.strip().replace("U+", ""), 16))
            for part in pys.split(","):
                part = part.strip()
                if not part:
                    continue
                np = marked_to_candidate_pinyin(part)
                if np not in seen[ch]:
                    seen[ch].add(np)
                    cands[ch].append(np)

    cpp_chars: set[str] = set()
    with open(cpp_polyphones_path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split("\t")
            ch = parts[0].strip()
            if len(ch) != 1:
                continue
            cpp_chars.add(ch)
            if len(parts) >= 2 and parts[1].strip():
                np = normalize_candidate_pinyin(parts[1])
                if np not in seen[ch]:
                    seen[ch].add(np)
                    cands[ch].append(np)

    rows: list[str] = []
    for ch in sorted(cpp_chars):
        readings = cands.get(ch, [])
        if len(readings) >= 2:
            rows.append(f"{ch}\t{','.join(readings)}\n")

    raw = "".join(rows).encode("utf-8")
    compressed = zlib.compress(raw, level=9)
    out_zlib_path.write_bytes(compressed)
    ratio = (len(compressed) / len(raw) * 100.0) if raw else 0.0
    print(
        f"  poly_candidates ({len(rows)} chars): raw={len(raw):,} bytes -> "
        f"compressed={len(compressed):,} bytes ({ratio:.1f}%) -> {out_zlib_path}"
    )
    return len(raw), len(compressed)


def compile_jieba(
    src_path: Path,
    out_path: Path,
    min_freq: int = 50,
    protected_words: set[str] | None = None,
) -> tuple[int, int]:
    """Prune rare multi-char entries from jieba_dict.txt and compress with zlib level 9."""
    protected = protected_words or set()
    raw_text = src_path.read_text(encoding="utf-8")
    kept: list[str] = []
    total_lines = 0
    for line in raw_text.splitlines():
        if not line.strip():
            continue
        total_lines += 1
        parts = line.split()
        if len(parts) < 2:
            continue
        word = parts[0]
        try:
            freq = int(parts[1])
        except ValueError:
            freq = 0
        if len(word) == 1 or freq >= min_freq or word in protected:
            kept.append(line)
    payload = ("\n".join(kept) + "\n").encode("utf-8")
    compressed = zlib.compress(payload, level=9)
    out_path.write_bytes(compressed)
    ratio = (len(compressed) / len(payload) * 100.0) if payload else 0.0
    print(
        f"  zlib-9 jieba_dict.txt (min_freq={min_freq}, kept {len(kept):,}/{total_lines:,}): "
        f"raw={len(payload):,} bytes -> compressed={len(compressed):,} bytes ({ratio:.1f}%) -> {out_path}"
    )
    return len(payload), len(compressed)


def compress_zlib(src_path: Path, dst_path: Path, label: str) -> tuple[int, int]:
    raw = src_path.read_bytes()
    compressed = zlib.compress(raw, level=9)
    dst_path.write_bytes(compressed)
    ratio = (len(compressed) / len(raw) * 100.0) if raw else 0.0
    print(
        f"  zlib-9 {label}: raw={len(raw):,} bytes -> "
        f"compressed={len(compressed):,} bytes ({ratio:.1f}%) -> {dst_path}"
    )
    return len(raw), len(compressed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile zh_frontend binary lexicons")
    parser.add_argument(
        "--upstream",
        type=Path,
        default=Path("data/upstream"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data",
    )
    parser.add_argument(
        "--cpp-polyphones",
        type=Path,
        default=None,
        help="Optional path to Apache-2.0 CPP POLYPHONIC_CHARS.txt to compile poly_candidates.txt.zlib",
    )
    parser.add_argument(
        "--only-poly-candidates",
        action="store_true",
        help="Compile only poly_candidates.txt.zlib (requires --cpp-polyphones)",
    )
    parser.add_argument(
        "--jieba-min-freq",
        type=int,
        default=50,
        help="Minimum frequency to keep multi-char entries in jieba_dict.zlib (0 keeps all)",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.only_poly_candidates:
        if args.cpp_polyphones is None:
            parser.error("--only-poly-candidates requires --cpp-polyphones")
        print("Compiling poly_candidates.txt.zlib...")
        compile_poly_candidates(
            args.upstream, args.cpp_polyphones, args.out_dir / "poly_candidates.txt.zlib"
        )
        return

    lexicon_path = args.out_dir / "lexicon.bin"
    opencc_path = args.out_dir / "opencc_t2s.bin"
    jieba_src_path = args.upstream / "jieba_dict.txt"

    print("Compiling lexicon.bin...")
    compile_lexicon(args.upstream, lexicon_path)
    print("Compiling opencc_t2s.bin...")
    compile_opencc(args.upstream, opencc_path)

    print("Compressing embedded assets (zlib level 9)...")
    protected_jieba = set(CURATED_OVERRIDES) | set(TAIWAN_OVERRIDES) | {"这事", "行得通", "水杯", "背起"}
    totals = [
        compress_zlib(lexicon_path, args.out_dir / "lexicon.bin.zlib", "lexicon.bin"),
        compress_zlib(opencc_path, args.out_dir / "opencc_t2s.bin.zlib", "opencc_t2s.bin"),
        compile_jieba(
            jieba_src_path,
            args.out_dir / "jieba_dict.zlib",
            min_freq=args.jieba_min_freq,
            protected_words=protected_jieba,
        )
        if args.jieba_min_freq > 0
        else compress_zlib(jieba_src_path, args.out_dir / "jieba_dict.zlib", "jieba_dict.txt"),
    ]
    if args.cpp_polyphones is not None:
        print("Compiling poly_candidates.txt.zlib...")
        totals.append(
            compile_poly_candidates(
                args.upstream,
                args.cpp_polyphones,
                args.out_dir / "poly_candidates.txt.zlib",
            )
        )
    total_raw = sum(r for r, _ in totals)
    total_cmp = sum(c for _, c in totals)
    print(
        f"  TOTAL embedded assets: raw={total_raw:,} bytes -> "
        f"compressed={total_cmp:,} bytes ({total_cmp / total_raw * 100.0:.1f}%)"
    )


if __name__ == "__main__":
    main()
