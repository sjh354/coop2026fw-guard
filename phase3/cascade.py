import itertools
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2"))
from score import RECALL_TARGET, RESULTS, ROOT, load_bench, threshold_at_recall

DICT = ("사전 정확 매칭 (정규화)", "dictionary/public_norm_exact_20261203-165506")
ENCODERS = {
    "bge-m3 fine-tuning (ONNX int8)": "finetune/bge_m3_dev_onnx_int8_20261204-165533",
    "mDeBERTa-v3-base fine-tuning (ONNX float32)": "finetune/mdeberta_base_dev_20261204-141834",
    "embeddinggemma-300m + LR (ONNX int8)": "embedding_lr/embeddinggemma_dev_onnx_int8_20261204-165307",
    "bge-m3 fine-tuning + 보강 (ONNX int8)": "finetune/bge_m3_dev_p4_onnx_int8_20261204-170630",
    "embeddinggemma-300m + LR + 보강 (ONNX int8)": "embedding_lr/embeddinggemma_dev_p4_onnx_int8_20261204-165313",
}
GUARD = ("Qwen3Guard-Gen-4B (GPU)", "guard_models/qwen3guard_4b_20261204-132731")
LATENCY = {
    "finetune/bge_m3_dev_onnx_int8_20261204-165533": ("finetune/onnx_latency_20261204-135427.csv", "bge_m3", "int8"),
    "finetune/bge_m3_dev_p4_onnx_int8_20261204-170630": ("finetune/onnx_latency_20261204-135427.csv", "bge_m3", "int8"),
    "finetune/mdeberta_base_dev_20261204-141834": ("finetune/onnx_latency_20261204-135217.csv", "mdeberta_base",
                                                   "float32"),
}
BUDGETS = [0.1, 0.2, 0.3]
GRID = np.linspace(0, 1, 41)


def scores(run):
    return pd.read_csv(RESULTS / f"{run}.preds.csv").set_index("id").score


def latency(run):
    if run in LATENCY:
        f, key, dtype = LATENCY[run]
        t = pd.read_csv(RESULTS / f)
        r = t[(t.model_key == key) & (t.dtype == dtype)].iloc[0]
        return float(r.latency_ms_p50), f"{f} ({r.cpu}, {r.threads} threads)"
    m = json.loads((RESULTS / f"{run}.meta.json").read_text())
    return float(m["latency_ms_p50"]), f"{run}.meta.json ({m['hardware'].get('cpu')}, {m.get('latency_device', 'cpu')})"


def metrics(df, flag, deferred, ms):
    rows = []
    for split in ["dev", "test"]:
        m = (df.split == split).to_numpy()
        d, f, q = df[m], flag[m], deferred[m]
        y = d.harmful.to_numpy()
        r = {"split": split, "recall": f[y].mean(), "fpr": f[~y].mean()}
        for lang in ["ko", "en", "es"]:
            l = (d.lang == lang).to_numpy()
            r[f"recall_{lang}"], r[f"fpr_{lang}"] = f[y & l].mean(), f[~y & l].mean()
        obf = (d.variant != "orig").to_numpy()
        hn = (d.subset == "hard_negative").to_numpy()
        r.update(recall_obf=f[y & obf].mean(), fpr_hard_negative=f[~y & hn].mean(), deferral=q.mean(),
                 latency_ms_mean=ms(m, q))
        rows.append(r)
    return rows


def main():
    bench = load_bench()
    df = bench[(bench.length == "word") & (bench.label != "border")].reset_index(drop=True)
    df["harmful"] = df.label == "harmful"
    dv = (df.split == "dev").to_numpy()
    y = df.harmful.to_numpy()
    s = {name: scores(run).reindex(df.id).to_numpy() for name, run in [DICT, GUARD, *ENCODERS.items()]}
    lat = {name: latency(run) for name, run in [DICT, GUARD, *ENCODERS.items()]}
    out, params, preds = [], {}, []

    def at_recall(score):
        return float(threshold_at_recall(score[dv & y], RECALL_TARGET))

    no_defer = np.zeros(len(df), bool)

    def add(combo, kind, flag, deferred, ms, p):
        params[combo] = p
        preds.append(pd.DataFrame({"id": df.id, "split": df.split, "combo": combo, "flag": flag.astype(int),
                                   "deferred": deferred.astype(int)}))
        for r in metrics(df, flag, deferred, ms):
            out.append({"combo": combo, "kind": kind, **r})

    for name in [*ENCODERS, GUARD[0]]:
        t = at_recall(s[name])
        add(name, "single", s[name] >= t, no_defer, lambda m, q, n=name: lat[n][0], {"threshold": t})

    hit = s[DICT[0]] >= 0.5
    for name in ENCODERS:
        sc = np.where(hit, np.inf, s[name])
        t = at_recall(sc)
        add(f"{DICT[0]} → {name}", "a", sc >= t, no_defer,
            lambda m, q, n=name: lat[DICT[0]][0] + (1 - hit[m].mean()) * lat[n][0],
            {"threshold": t, "dictionary_hit_rate_dev": float(hit[dv].mean())})

    z = {}
    for name in ENCODERS:
        ref = s[name][dv]
        z[name] = (s[name] - ref.mean()) / ref.std()
    for a, b in itertools.combinations(ENCODERS, 2):
        sc = (z[a] + z[b]) / 2
        t = at_recall(sc)
        add(f"{a} + {b}", "c", sc >= t, no_defer, lambda m, q, a=a, b=b: lat[a][0] + lat[b][0],
            {"threshold": t, "z_score": "dev word mean/std per model"})
        sc = np.where(hit, np.inf, sc)
        t = at_recall(sc)
        add(f"{DICT[0]} → {a} + {b}", "a+c", sc >= t, no_defer,
            lambda m, q, a=a, b=b: lat[DICT[0]][0] + (1 - hit[m].mean()) * (lat[a][0] + lat[b][0]),
            {"threshold": t, "z_score": "dev word mean/std per model"})

    g = s[GUARD[0]]
    for name in ENCODERS:
        e = s[name]
        cut = np.quantile(e[dv], GRID)
        tq = np.quantile(g[dv], GRID)
        ed, gd, yd = e[dv], g[dv], y[dv]
        for budget in BUDGETS:
            best = None
            for i, lo in enumerate(cut):
                for hi in cut[i:]:
                    band = (ed >= lo) & (ed < hi)
                    if band.mean() > budget:
                        break
                    flag = (ed >= hi)[:, None] | (band[:, None] & (gd[:, None] >= tq[None, :]))
                    rec, fpr = flag[yd].mean(0), flag[~yd].mean(0)
                    for j in np.flatnonzero(rec >= RECALL_TARGET):
                        key = (fpr[j], band.mean())
                        if best is None or key < best[0]:
                            best = (key, float(lo), float(hi), float(tq[j]))
            _, lo, hi, t = best
            band = (e >= lo) & (e < hi)
            add(f"{name} → {GUARD[0]} (넘김 ≤{budget:.0%})", "b", (e >= hi) | (band & (g >= t)), band,
                lambda m, q, n=name: lat[n][0] + q.mean() * lat[GUARD[0]][0],
                {"band_low": lo, "band_high": hi, "guard_threshold": t, "deferral_budget_dev": budget})

    res = pd.DataFrame(out)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    d = RESULTS / "cascade"
    d.mkdir(parents=True, exist_ok=True)
    base = d / f"cascade_{stamp}"
    res.to_csv(f"{base}.csv", index=False, float_format="%.4f")
    pd.concat(preds).to_csv(f"{base}.preds.csv", index=False)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    meta = {"run": base.name, "benchmark": "bench_v1.csv", "git_commit": commit,
            "date": datetime.now().isoformat(timespec="seconds"),
            "rows": "word inputs, border excluded", "selection": f"dev only, dev word harmful recall >= {RECALL_TARGET}",
            "inputs": dict([DICT, GUARD, *ENCODERS.items()]),
            "latency_ms_p50": {k: {"ms": v[0], "source": v[1]} for k, v in lat.items()},
            "latency_ms_mean": "expected value from stage p50s weighted by the share of inputs reaching each stage",
            "band_search": f"{len(GRID)} dev quantiles for band edges and guard threshold, minimize dev FPR "
                           "subject to recall and deferral budget",
            "params": params}
    Path(f"{base}.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(base.name)
    print(res[res.split == "test"].drop(columns="split").to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
