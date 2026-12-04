import argparse
import tempfile

import fasttext
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from normalize import normalize
from public import train_data
from score import latency, load_bench, save_run

PARAMS = {"dim": 100, "epoch": 25, "lr": 0.5, "minn": 1, "maxn": 4, "wordNgrams": 2, "loss": "softmax",
          "thread": 1, "seed": 0}


def prep(texts, langs, full):
    return [normalize(str(t), l, full).replace("\n", " ") for t, l in zip(texts, langs)]


def balance(texts, labels):
    texts, labels = np.asarray(texts, dtype=object), np.asarray(labels)
    rng = np.random.default_rng(0)
    n = np.bincount(labels, minlength=2)
    minor = int(n.argmin())
    extra = rng.choice(np.flatnonzero(labels == minor), n.max() - n.min())
    idx = rng.permutation(np.concatenate([np.arange(len(labels)), extra]))
    return texts[idx], labels[idx]


class Model:
    def __init__(self, texts, labels):
        texts, labels = balance(texts, labels)
        with tempfile.NamedTemporaryFile("w", suffix=".txt") as f:
            f.writelines(f"__label__{y} {t}\n" for t, y in zip(texts, labels))
            f.flush()
            self.ft = fasttext.train_supervised(f.name, verbose=0, **PARAMS)
        out = self.ft.get_output_matrix()
        lab = [int(l.removeprefix("__label__")) for l in self.ft.get_labels()]
        self.w = out[lab.index(1)] - out[lab.index(0)]

    def score(self, texts):
        return np.array([self.ft.get_sentence_vector(t) @ self.w for t in texts])


def run(setting, full, public):
    bench = load_bench()
    x = pd.Series(prep(bench.text, bench.lang, full), index=bench.index)
    scores = pd.Series(np.nan, index=bench.index)
    if setting == "public":
        model = Model(prep(public.text, public.lang, full), public.label.astype(int))
        scores[:] = model.score(x)
        train_desc = public.groupby(["lang", "source"]).size().to_dict()
    else:
        dev = bench[(bench.split == "dev") & (bench.label != "border")]
        y = (dev.label == "harmful").astype(int).to_numpy()
        for tr, te in GroupKFold(5).split(dev, groups=dev.base_id):
            m = Model(x[dev.index[tr]], y[tr])
            scores[dev.index[te]] = m.score(x[dev.index[te]])
        model = Model(x[dev.index], y)
        rest = bench.index[scores.isna()]
        scores[rest] = model.score(x[rest])
        train_desc = {"bench_dev_rows": len(dev)}
    sample = bench[bench.split == "test"].sample(200, random_state=0)
    lat = latency(lambda r: model.score(prep([r[0]], [r[1]], full)), list(zip(sample.text, sample.lang)))
    meta = {"model": "fastText supervised (fasttext 0.9.3)",
            "params": PARAMS, "setting": setting, "normalize": full, "class_balance": "minority oversampling",
            "score": "logit margin (harmful - normal) from sentence vector and output matrix",
            "train": {str(k): v for k, v in train_desc.items()}, "language_known": full, **lat}
    name = f"{setting}_{'norm' if full else 'raw'}"
    return save_run("fasttext_clf", name, pd.DataFrame({"id": bench.id, "score": scores}), meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--setting", choices=["public", "dev"], nargs="+", default=["public", "dev"])
    a = p.parse_args()
    public = train_data() if "public" in a.setting else None
    for s in a.setting:
        for full in [False, True]:
            path, _ = run(s, full, public)
            print(path.name)
