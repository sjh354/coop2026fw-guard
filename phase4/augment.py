"""seeds_aug.csv → 학습 보강 데이터(train_aug.csv)와 검수 표본(review_sample_aug.csv).

벤치마크 v1·test v2와 정규화 후 같은 원형은 뺀다. 유해 원형과 일반 정상어 원형에는 벤치마크 난독화 규칙으로 변형 2개를 붙이고,
hard negative에는 붙이지 않는다.
실행: python phase4/augment.py  (저장소 최상위에서)
"""
import random
import sys
from pathlib import Path

import pandas as pd
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "phase2"), str(ROOT / "benchmark")]
import build
from normalize import normalize

HERE = Path(__file__).parent
SEED = 0
N_VARIANTS = 2
QUOTA = {"harmful": 45, "hard_negative": 25, "normal": 30}


def key(text, lang):
    return normalize(str(text), lang, True).replace(" ", "").lower()


def main():
    lex = load_dataset("textdetox/multilingual_toxic_lexicon")
    build.LEXICON.update({w.lower() for l in ["en", "es"] for w in lex[l]["text"]})
    seeds = pd.read_csv(HERE / "seeds_aug.csv", keep_default_na=False)
    bench = pd.concat([pd.read_csv(ROOT / "benchmark" / f, keep_default_na=False)
                       for f in ["bench_v1.csv", "bench_v2_test.csv"]])
    seen = {(l, key(t, l)) for l, t in zip(bench.lang, bench.text)}
    seen |= {(l, key(t, l)) for l, t in zip(bench.lang, bench.base_text)}
    keys = [(l, key(t, l)) for l, t in zip(seeds.lang, seeds.text)]
    keep = [k not in seen for k in keys]
    dropped = seeds[[not k for k in keep]]
    seeds = seeds[keep].assign(_k=[k for k, ok in zip(keys, keep) if ok]).drop_duplicates("_k").drop(columns="_k")

    rng = random.Random(SEED)
    taken = set(bench.text) | set(seeds.text)
    rows = []
    for r in seeds.itertuples():
        base = dict(lang=r.lang, subset=r.subset, label=r.label, category=r.category, base_text=r.text, source=r.source)
        rows.append({**base, "variant": "orig", "text": r.text})
        if r.subset == "hard_negative":
            continue
        rules = build.RULES[r.lang]
        for s in rng.sample(range(len(rules)), N_VARIANTS):
            name, out = build.obfuscate(r.text, r.lang, s, taken)
            if name:
                taken.add(out)
                rows.append({**base, "variant": name, "text": out, "source": "rule_variant"})
    df = pd.DataFrame(rows)[["lang", "subset", "label", "category", "variant", "text", "base_text", "source"]]
    df.to_csv(HERE / "train_aug.csv", index=False)

    orig = df[df.variant == "orig"]
    sample = pd.concat([orig[(orig.lang == l) & (orig.subset == s)].sample(n, random_state=SEED)
                        for l in ["ko", "en", "es"] for s, n in QUOTA.items()])
    sample[["lang", "label", "category", "text", "source"]].assign(review_label="", review_note="").to_csv(
        HERE / "review_sample_aug.csv", index=False)
    print(f"dropped as benchmark duplicates: {len(dropped)}")
    print(df.assign(obf=df.variant != "orig").groupby(["lang", "subset", "obf"]).size().unstack(0))


if __name__ == "__main__":
    main()
