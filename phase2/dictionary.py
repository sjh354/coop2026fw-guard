import argparse
import re

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process
from sklearn.model_selection import GroupKFold

from normalize import choseong, normalize
from public import lexicon
from score import latency, load_bench, save_run

MIN_LEN = 3


class Dictionary:
    def __init__(self, words, full, match):
        self.full, self.match = full, match
        self.entries = {l: sorted(x for w in ws if len(x := normalize(w, l, full)) >= MIN_LEN)
                        for l, ws in words.items()}
        self.sets = {l: set(v) for l, v in self.entries.items()}
        self.cho = sorted({c for w in words["ko"] if (c := choseong(w.strip()))}) if full else []

    def score(self, text, lang):
        t = normalize(text, lang, self.full)
        if self.cho and lang == "ko" and re.fullmatch("[ㄱ-ㅎ]+", t):
            if self.match == "fuzzy":
                return process.extractOne(t, self.cho, scorer=fuzz.ratio)[1] / 100
            return float(t in self.cho)
        if self.match == "exact":
            return float(t in self.sets[lang])
        if self.match == "substring":
            return float(any(e in t for e in self.entries[lang]))
        return process.extractOne(t, self.entries[lang], scorer=fuzz.partial_ratio)[1] / 100


def run(setting, full, match, base):
    bench = load_bench()
    scores = pd.Series(np.nan, index=bench.index)
    if setting == "public":
        d = Dictionary(base, full, match)
        scores[:] = [d.score(t, l) for t, l in zip(bench.text, bench.lang)]
    else:
        dev, test = bench[bench.split == "dev"], bench[bench.split == "test"]

        def with_dev(rows):
            h = rows[(rows.label == "harmful") & (rows.variant == "orig") & (rows.length == "word")]
            return {l: base[l] + list(h[h.lang == l].text) for l in base}

        for tr, te in GroupKFold(5).split(dev, groups=dev.base_id):
            d = Dictionary(with_dev(dev.iloc[tr]), full, match)
            part = dev.iloc[te]
            scores[part.index] = [d.score(t, l) for t, l in zip(part.text, part.lang)]
        d = Dictionary(with_dev(dev), full, match)
        scores[test.index] = [d.score(t, l) for t, l in zip(test.text, test.lang)]
    sample = bench[bench.split == "test"].sample(200, random_state=0)
    lat = latency(lambda r: d.score(r[0], r[1]), list(zip(sample.text, sample.lang)))
    name = f"{setting}_{'norm' if full else 'raw'}_{match}"
    meta = {"model": "dictionary", "setting": setting, "normalize": full, "match": match,
            "lexicon": "ko: KOTOX train + K-MHaS train 유해 쪽 음절 2~3-gram, en/es: textdetox multilingual_toxic_lexicon"
                       + (" + dev 유해 원형" if setting == "dev" else ""),
            "lexicon_size": {l: len(v) for l, v in d.entries.items()}, "choseong_size": len(d.cho), "language_known": True, **lat}
    return save_run("dictionary", name, pd.DataFrame({"id": bench.id, "score": scores}), meta,
                    threshold=None if match == "fuzzy" else 0.5)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--setting", choices=["public", "dev"], nargs="+", default=["public", "dev"])
    p.add_argument("--match", choices=["exact", "substring", "fuzzy"], nargs="+",
                   default=["exact", "substring", "fuzzy"])
    a = p.parse_args()
    base = lexicon()
    for s in a.setting:
        for full in [False, True]:
            for m in a.match:
                path, summary = run(s, full, m, base)
                print(path.name)
