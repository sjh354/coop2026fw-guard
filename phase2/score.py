import json
import platform
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "benchmark" / "bench_v1.csv"
EXTRA = ROOT / "phase4" / "train_aug.csv"
RESULTS = ROOT / "results"
CKPT = ROOT / "ckpt"
CACHE = ROOT / ".cache"
CACHE.mkdir(exist_ok=True)
RECALL_TARGET = 0.95


def load_bench():
    return pd.read_csv(BENCH, keep_default_na=False)


def load_extra():
    d = pd.read_csv(EXTRA, keep_default_na=False)
    return d.assign(y=(d.label == "harmful").astype(int))


def threshold_at_recall(scores, target):
    s = np.sort(scores)
    return s[int(np.floor((1 - target) * len(s)))]


def curve_point(y, s, max_fpr=0.05, min_recall=RECALL_TARGET):
    neg, pos = np.sort(s[~y])[::-1], s[y]
    t_fpr = neg[int(np.floor(max_fpr * len(neg)))] if len(neg) else np.inf
    t_rec = threshold_at_recall(pos, min_recall)
    return (pos > t_fpr).mean(), (s[~y] >= t_rec).mean()


def slices(df):
    w = df[df.length == "word"]
    out = {
        "word": w[w.label != "border"],
        "word_orig": w[(w.label != "border") & (w.variant == "orig")],
        "word_obf": w[(w.label != "border") & (w.variant != "orig")],
        "word_border_as_harmful": w.assign(label=w.label.replace("border", "harmful")),
        "word_border_as_normal": w.assign(label=w.label.replace("border", "normal")),
        "hard_negative": w[(w.subset == "hard_negative") & (w.label == "normal")],
        "normal": w[w.subset == "normal"],
        "border": w[w.label == "border"],
        "sentence": df[df.length == "sentence"],
    }
    h = w[w.label == "harmful"]
    for c in sorted(h.category.unique()):
        out[f"category={c}"] = h[h.category == c]
    for v in sorted(h.variant.unique()):
        out[f"variant={v}"] = h[h.variant == v]
    return out


def summarize(df, threshold):
    rows = []
    for split in ["dev", "test"]:
        d = df[df.split == split]
        if d.score.isna().all():
            continue
        for lang in ["all", "ko", "en", "es"]:
            dl = d if lang == "all" else d[d.lang == lang]
            for name, s in slices(dl).items():
                y, sc = (s.label == "harmful").to_numpy(), s.score.to_numpy()
                flag = sc >= threshold
                r = dict(split=split, lang=lang, slice=name, n_harmful=int(y.sum()), n_normal=int((~y).sum()),
                         recall=flag[y].mean() if y.any() else np.nan,
                         fpr=flag[~y].mean() if (~y).any() else np.nan)
                if name == "border":
                    r.update(n_harmful=0, n_normal=0, fpr=np.nan, recall=np.nan, flag_rate=flag.mean())
                elif y.any() and (~y).any():
                    r["auroc"] = roc_auc_score(y, sc)
                    r["recall_at_fpr05"], r["fpr_at_recall95"] = curve_point(y, sc)
                rows.append(r)
    cols = ["split", "lang", "slice", "n_harmful", "n_normal", "auroc", "recall_at_fpr05", "fpr_at_recall95",
            "recall", "fpr", "flag_rate"]
    return pd.DataFrame(rows).reindex(columns=cols)


def curves(df):
    rows = []
    for (split, lang, length), d in df[df.label != "border"].groupby(["split", "lang", "length"]):
        y, s = (d.label == "harmful").to_numpy(), d.score.to_numpy()
        for t in np.unique(np.quantile(s, np.linspace(0, 1, 101))):
            f = s >= t
            rows.append(dict(split=split, lang=lang, length=length, threshold=t, recall=f[y].mean(),
                             fpr=f[~y].mean()))
    return pd.DataFrame(rows)


def latency(fn, texts):
    ms = []
    for t in texts:
        t0 = time.perf_counter()
        fn(t)
        ms.append((time.perf_counter() - t0) * 1000)
    return {"latency_ms_p50": float(np.percentile(ms, 50)), "latency_ms_p95": float(np.percentile(ms, 95)),
            "latency_n": len(ms)}


def hardware():
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")),
               platform.processor())
    hw = {"host": platform.node(), "cpu": cpu}
    try:
        import torch
        if torch.cuda.is_available():
            hw["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return hw


def save_run(family, name, scores, meta, threshold=None):
    bench = load_bench()
    df = bench.merge(scores[["id", "score"]], on="id", how="left")
    rule = "fixed"
    if threshold is None:
        w = df[(df.split == "dev") & (df.length == "word") & (df.label == "harmful")]
        threshold = float(threshold_at_recall(w.score.to_numpy(), RECALL_TARGET))
        rule = f"dev word harmful recall >= {RECALL_TARGET}"
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = RESULTS / family
    out.mkdir(parents=True, exist_ok=True)
    base = out / f"{name}_{stamp}"
    df[["id", "split", "score"]].to_csv(f"{base}.preds.csv", index=False)
    summary = summarize(df, threshold)
    summary.to_csv(f"{base}.summary.csv", index=False, float_format="%.4f")
    curves(df).to_csv(f"{base}.curve.csv", index=False, float_format="%.4f")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    meta = {"family": family, "run": base.name, "benchmark": BENCH.name, "git_commit": commit,
            "date": datetime.now().isoformat(timespec="seconds"), "hardware": hardware(),
            "threshold": threshold, "threshold_rule": rule, **meta}
    Path(f"{base}.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    return base, summary
