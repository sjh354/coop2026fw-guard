import argparse

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline

from normalize import normalize
from public import train_data
from score import latency, load_bench, save_run


def prep(texts, langs, full):
    return [normalize(str(t), l, full) for t, l in zip(texts, langs)]


def fit(texts, labels):
    model = make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), min_df=2, sublinear_tf=True, max_features=300_000),
        LogisticRegression(max_iter=2000, class_weight="balanced"))
    return model.fit(texts, labels)


def run(setting, full, public):
    bench = load_bench()
    x = prep(bench.text, bench.lang, full)
    scores = pd.Series(np.nan, index=bench.index)
    if setting == "public":
        model = fit(prep(public.text, public.lang, full), public.label)
        scores[:] = model.predict_proba(x)[:, 1]
        train_desc = public.groupby(["lang", "source"]).size().to_dict()
    else:
        dev = bench[(bench.split == "dev") & (bench.label != "border")]
        y = (dev.label == "harmful").astype(int).to_numpy()
        xs = pd.Series(x, index=bench.index)
        for tr, te in GroupKFold(5).split(dev, groups=dev.base_id):
            m = fit(xs[dev.index[tr]], y[tr])
            scores[dev.index[te]] = m.predict_proba(xs[dev.index[te]])[:, 1]
        model = fit(xs[dev.index], y)
        rest = bench.index[scores.isna()]
        scores[rest] = model.predict_proba(xs[rest])[:, 1]
        train_desc = {"bench_dev_rows": len(dev)}
    sample = bench[bench.split == "test"].sample(200, random_state=0)
    lat = latency(lambda r: model.predict_proba([normalize(r[0], r[1], full)]), list(zip(sample.text, sample.lang)))
    meta = {"model": "char_wb 1-4gram TF-IDF + logistic regression (class_weight=balanced)", "setting": setting,
            "normalize": full, "train": {str(k): v for k, v in train_desc.items()}, "language_known": full, **lat}
    name = f"{setting}_{'norm' if full else 'raw'}"
    return save_run("tfidf_lr", name, pd.DataFrame({"id": bench.id, "score": scores}), meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--setting", choices=["public", "dev"], nargs="+", default=["public", "dev"])
    a = p.parse_args()
    public = train_data() if "public" in a.setting else None
    for s in a.setting:
        for full in [False, True]:
            path, _ = run(s, full, public)
            print(path.name)
