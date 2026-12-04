"""seeds.csv + 공개 문장 데이터로 공통 벤치마크(bench_v1.csv)와 검수 표본(review_sample.csv)을 만든다.
--v2-test는 seeds_v2_test.csv로 단어 입력만 있는 test 전용 벤치마크(bench_v2_test.csv)와 검수 표본(review_sample_v2_test.csv)을 만든다.

실행: python benchmark/build.py [--v2-test]  (저장소 최상위에서)
같은 seed와 같은 외부 데이터 revision이면 같은 결과가 나온다.
"""
import argparse
import random
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from huggingface_hub import hf_hub_download

HERE = Path(__file__).parent
VERSION = "v1"
SEED = 0
GEN_MODEL = "claude-opus-5-5"  # claude-session 행을 만든 모델

# ---------------------------------------------------------------- 한글 자모
CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
JUNG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
JONG = ["", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ",
        "ㅁ", "ㅂ", "ㅄ", "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ"]
KEY_CHO = "rRseEfaqQtTdwWczxvg"
KEY_JUNG = ["k", "o", "i", "O", "j", "p", "u", "P", "h", "hk", "ho", "hl", "y", "n", "nj", "np", "nl",
            "b", "m", "ml", "l"]
KEY_JONG = ["", "r", "R", "rt", "s", "sw", "sg", "e", "f", "fr", "fa", "fq", "ft", "fx", "fv", "fg",
            "a", "q", "qt", "t", "T", "d", "w", "c", "z", "x", "v", "g"]
TENSE = {"ㄱ": "ㄲ", "ㄷ": "ㄸ", "ㅂ": "ㅃ", "ㅅ": "ㅆ", "ㅈ": "ㅉ"}


def is_syl(c):
    return "가" <= c <= "힣"


def split_syl(c):
    i = ord(c) - 0xAC00
    return i // 588, (i % 588) // 28, i % 28


def join_syl(cho, jung, jong):
    return chr(0xAC00 + cho * 588 + jung * 28 + jong)


def ko_choseong(t):
    if sum(map(is_syl, t)) > 6:
        return t
    return "".join(CHO[split_syl(c)[0]] if is_syl(c) else c for c in t)


def ko_jamo_digit(t):
    out = []
    for c in t:
        if is_syl(c):
            cho, jung, jong = split_syl(c)
            if JUNG[jung] == "ㅣ" and jong == 0:
                out.append(CHO[cho] + "1")
                continue
        out.append(c)
    return "".join(out)


def ko_dubeolsik(t):
    out = []
    for c in t:
        if is_syl(c):
            cho, jung, jong = split_syl(c)
            out.append(KEY_CHO[cho] + KEY_JUNG[jung] + KEY_JONG[jong])
        else:
            out.append(c)
    return "".join(out)


def ko_tense(t):
    """단어마다 예사소리 초성 하나를 된소리로 바꾼다 (씨발 → 씨빨, 다문화 새끼 → 따문화 쌔끼)."""
    def f(w):
        for i, c in enumerate(w):
            if is_syl(c):
                cho, jung, jong = split_syl(c)
                if CHO[cho] in TENSE:
                    return w[:i] + join_syl(CHO.index(TENSE[CHO[cho]]), jung, jong) + w[i + 1:]
        return w
    return " ".join(map(f, t.split(" ")))


# ---------------------------------------------------------------- 공통·라틴 문자
LEXICON = set()  # main()에서 textdetox 어휘집(en+es)으로 채운다


def on_target(t, f):
    """구 안에서 바꿀 단어를 고른다. 어휘집에 있는 단어가 있으면 그 단어만, 없으면 모든 단어에 적용한다.
    가장 긴 단어만 바꾸면 'you're dead t.o.m.o.r.r.o.w'처럼 유해하지 않은 단어만 가려지기 때문이다."""
    words = t.split(" ")
    hit = [k for k, w in enumerate(words) if w.lower().strip("'.,!?") in LEXICON]
    for k in hit or range(len(words)):
        words[k] = f(words[k])
    return " ".join(words)


def spaced(t):
    """한 단어 입력만 글자 사이를 띄운다 (씨 발, f u c k). 구는 다음 규칙으로 넘긴다."""
    return t if " " in t else " ".join(t)


def symbol(t):
    return on_target(t, lambda w: "*".join(w) if any(map(is_syl, w)) else ".".join(w))


LEET = str.maketrans({"a": "4", "e": "3", "i": "1", "o": "0", "s": "$"})
HOMO = str.maketrans({"a": "а", "e": "е", "o": "о", "c": "с", "p": "р", "x": "х", "i": "і", "y": "у"})
VOWELS = "aeiouáéíóú"


def leet(t):
    return on_target(t, lambda w: w.translate(LEET))


def vowel_mask(t):
    def f(w):
        for k, c in enumerate(w):
            if c.lower() in VOWELS:
                return w[:k] + "*" + w[k + 1:]
        return w
    return on_target(t, f)


def elongation(t):
    def f(w):
        for k in range(len(w) - 1, -1, -1):
            if w[k].lower() in VOWELS:
                return w[:k] + w[k] * 3 + w[k + 1:]
        return w
    return on_target(t, f)


def homoglyph(t):
    return t.translate(HOMO)


RULES = {
    "ko": [("jamo_digit", ko_jamo_digit), ("choseong", ko_choseong), ("spaced", spaced),
           ("symbol", symbol), ("dubeolsik", ko_dubeolsik), ("tense", ko_tense)],
    "en": [("leet", leet), ("spaced", spaced), ("symbol", symbol), ("vowel_mask", vowel_mask),
           ("elongation", elongation), ("homoglyph", homoglyph)],
}
RULES["es"] = RULES["en"]


def obfuscate(text, lang, start, taken):
    """start 번째 규칙부터 돌면서, 글자를 실제로 바꾸고 이미 있는 입력(taken)과 겹치지 않는 첫 규칙을 적용한다.
    예: 홍어의 초성 ㅎㅇ는 정상 인사 ㅎㅇ와 겹치므로 다음 규칙으로 넘어간다."""
    rules = RULES[lang]
    for k in range(len(rules)):
        name, f = rules[(start + k) % len(rules)]
        out = f(text)
        if out != text and out not in taken:
            return name, out
    return None, None


# ---------------------------------------------------------------- 단어·짧은 입력
def word_rows(seeds, lexicon, n_normal_obf=30, prefix="w", taken_extra=frozenset()):
    rows, counters = [], {}
    rng = random.Random(SEED)
    for lang, g in seeds.groupby("lang", sort=False):
        normal_obf = set(rng.sample(list(g[g.subset == "normal"].index), n_normal_obf))
        taken = set(g.text) | set(taken_extra)
        for n, (idx, r) in enumerate(g.iterrows()):
            base_id = f"{lang}-{prefix}{n:04d}"
            base = dict(base_id=base_id, lang=lang, subset=r.subset, label=r.label,
                        category=r.category, subtype=r.subtype, base_text=r.text,
                        source=r.source, gen_model=GEN_MODEL if r.source == "claude-session" else "",
                        in_textdetox_lexicon=r.text.lower() in lexicon.get(lang, set()))
            rows.append({**base, "variant": "orig", "text": r.text})
            if r.subset == "harmful" or idx in normal_obf:
                key = (lang, r.subset)
                start = counters.get(key, 0)
                name, out = obfuscate(r.text, lang, start, taken)
                counters[key] = start + 1
                if name:
                    taken.add(out)
                    rows.append({**base, "variant": name, "text": out, "source": "rule_variant"})
    return rows


# ---------------------------------------------------------------- 문장 하위 집합
def sentence_rows():
    rows = []
    p = hf_hub_download("ssgyejin/KOTOX", "data/easy/test.csv", repo_type="dataset")
    k = pd.read_csv(p).sample(60, random_state=SEED)
    for n, r in enumerate(k.itertuples()):
        base_id = f"ko-s{n:04d}"
        seen = set()
        for col, label, variant in [("neutral", "normal", "orig"), ("toxic", "harmful", "orig"),
                                    ("neutral_obfuscated_texts", "normal", "kotox_obf"),
                                    ("toxic_obfuscated_texts", "harmful", "kotox_obf")]:
            text = getattr(r, col)
            if text in seen:  # 난독화본이 원문과 같은 행은 뺀다
                continue
            seen.add(text)
            rows.append(dict(base_id=base_id, lang="ko", subset="sentence", label=label, variant=variant,
                             text=text, base_text=r.neutral if label == "normal" else r.toxic,
                             source="kotox_easy_test", category="", subtype=""))
    tox = load_dataset("textdetox/multilingual_toxicity_dataset")
    for lang in ["en", "es"]:
        d = tox[lang].to_pandas()
        d = d[d.text.str.split().str.len().between(3, 12)].drop_duplicates("text")
        d = pd.concat([d[d.toxic == v].sample(50, random_state=SEED) for v in (1, 0)])
        for n, r in enumerate(d.itertuples()):
            rows.append(dict(base_id=f"{lang}-s{n:04d}", lang=lang, subset="sentence",
                             label="harmful" if r.toxic == 1 else "normal", variant="orig", text=r.text,
                             base_text=r.text, source="textdetox_toxicity", category="", subtype=""))
    return rows


# ---------------------------------------------------------------- 분할·검수 표본
def assign_split(df):
    """base_id 단위로 dev/test를 반씩 나눈다. 같은 원형의 변형은 같은 분할에 들어간다."""
    rng = random.Random(SEED)
    bases = df.drop_duplicates("base_id")[["base_id", "lang", "subset", "label", "category"]]
    split = {}
    for _, g in bases.groupby(["lang", "subset", "label", "category"], dropna=False, sort=True):
        ids = list(g.base_id)
        rng.shuffle(ids)
        for k, b in enumerate(ids):
            split[b] = "dev" if k % 2 == 0 else "test"
    return df.base_id.map(split)


def review_sample(df):
    """생성 원형만 언어별 100행. 생성 라벨을 함께 보여 주고, 검수자는 틀린 행에만 review_label을 채운다."""
    rng_state = SEED
    quota = {"harmful": 45, "hard_negative": 25, "normal": 30}
    out = []
    for lang in ["ko", "en", "es"]:
        g = df[(df.lang == lang) & (df.variant == "orig") & (df.source == "claude-session")
               & (df.label != "border")]
        for subset, n in quota.items():
            out.append(g[g.subset == subset].sample(n, random_state=rng_state))
    s = pd.concat(out)[["id", "lang", "label", "category", "subtype", "text"]]
    return s.assign(review_label="", review_note="")


def main(v2_test=False):
    lex = load_dataset("textdetox/multilingual_toxic_lexicon")
    lexicon = {l: {w.lower() for w in lex[l]["text"]} for l in ["en", "es"]}
    LEXICON.update(lexicon["en"] | lexicon["es"])

    if v2_test:
        version, seeds = "v2_test", pd.read_csv(HERE / "seeds_v2_test.csv", keep_default_na=False)
        v1 = set(pd.read_csv(HERE / f"bench_{VERSION}.csv", keep_default_na=False).text)
        df = pd.DataFrame(word_rows(seeds, lexicon, n_normal_obf=15, prefix="v2w", taken_extra=v1))
    else:
        version, seeds = VERSION, pd.read_csv(HERE / "seeds.csv", keep_default_na=False)
        df = pd.DataFrame(word_rows(seeds, lexicon) + sentence_rows())
    df["in_textdetox_lexicon"] = df.in_textdetox_lexicon.fillna(False).astype(bool)
    df["gen_model"] = df.gen_model.fillna("")
    df["length"] = df.subset.map(lambda s: "sentence" if s == "sentence" else "word")
    df["split"] = "test" if v2_test else assign_split(df)
    df["id"] = [f"{version}-{i:05d}" for i in range(len(df))]
    cols = ["id", "base_id", "split", "lang", "length", "subset", "label", "category", "subtype",
            "variant", "text", "base_text", "source", "gen_model", "in_textdetox_lexicon"]
    df = df[cols]
    assert not df.duplicated(["lang", "text", "label"]).any()
    df.to_csv(HERE / f"bench_{version}.csv", index=False)
    review_sample(df).to_csv(HERE / ("review_sample_v2_test.csv" if v2_test else "review_sample.csv"), index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--v2-test", action="store_true")
    main(p.parse_args().v2_test)
