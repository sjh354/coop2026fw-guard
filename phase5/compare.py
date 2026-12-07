import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2"))
from score import RECALL_TARGET, RESULTS, ROOT, load_bench, threshold_at_recall
from pii import detect

DICT = "dictionary/public_norm_exact_20261203-165506"
BGE = "finetune/bge_m3_dev_onnx_int8_20261204-165533"
GEMMA = "embedding_lr/embeddinggemma_dev_onnx_int8_20261204-165307"


def scores(run, ids):
    return pd.read_csv(RESULTS / f"{run}.preds.csv").set_index("id").score.reindex(ids).to_numpy()


def metrics(df, flag):
    rows = []
    y, pii = df.harmful.to_numpy(), (df.subtype == "pii").to_numpy()
    hn = (df.subset == "hard_negative").to_numpy()
    for split in ["dev", "test"]:
        m = (df.split == split).to_numpy()
        r = {"split": split, "recall": flag[m & y].mean(), "fpr": flag[m & ~y].mean(),
             "recall_pii": flag[m & pii].mean(), "recall_non_pii": flag[m & y & ~pii].mean(),
             "fpr_hard_negative": flag[m & hn].mean()}
        for lang in ["ko", "en", "es"]:
            l = (df.lang == lang).to_numpy()
            r[f"recall_{lang}"], r[f"fpr_{lang}"] = flag[m & y & l].mean(), flag[m & ~y & l].mean()
        r.update(tp=int((flag & m & y).sum()), fn=int((~flag & m & y).sum()),
                 fp=int((flag & m & ~y).sum()), tn=int((~flag & m & ~y).sum()))
        rows.append(r)
    return rows


def main(bge_nopii, gemma_nopii, bge_rerun):
    bench = load_bench()
    df = bench[(bench.length == "word") & (bench.label != "border")].reset_index(drop=True)
    df["harmful"] = df.label == "harmful"
    dv = (df.split == "dev").to_numpy()
    y = df.harmful.to_numpy()
    pii = (df.subtype == "pii").to_numpy()
    rule = np.array([detect(t, l) for t, l in zip(df.text, df.lang)])
    hit = scores(DICT, df.id) >= 0.5

    def z(s):
        return (s - s[dv].mean()) / s[dv].std()

    trained = {"기존 학습": (BGE, GEMMA)}
    if bge_rerun:
        trained["기존 학습, bge-m3 재실행"] = (bge_rerun, GEMMA)
    if bge_nopii and gemma_nopii:
        trained["개인정보 제외 학습"] = (bge_nopii, gemma_nopii)
    out, params, preds = [], {}, []
    for tname, (a, b) in trained.items():
        sa, sb = scores(a, df.id), scores(b, df.id)
        for enc, sc in [("bge-m3", sa), ("bge-m3 + embeddinggemma 평균", (z(sa) + z(sb)) / 2)]:
            for use_rule in [False, True]:
                pre = hit | rule if use_rule else hit
                s = np.where(pre, np.inf, sc)
                t = float(threshold_at_recall(s[dv & y & ~pii] if use_rule else s[dv & y], RECALL_TARGET))
                flag = s >= t
                combo = f"{'규칙 → ' if use_rule else ''}사전 → {enc} ({tname})"
                params[combo] = {"threshold": t, "bge": a, "gemma": b if "평균" in enc else None, "rule": use_rule}
                preds.append(pd.DataFrame({"id": df.id, "combo": combo, "flag": flag.astype(int),
                                           "score": np.where(pre, np.nan, sc)}))
                for r in metrics(df, flag):
                    out.append({"combo": combo, **r})
    res = pd.DataFrame(out)
    allrows = bench.assign(rule=[detect(t, l) for t, l in zip(bench.text, bench.lang)])
    rule_check = {f"{length}/{label}": {"hits": int(g.rule.sum()), "rows": len(g)}
                  for (length, label), g in allrows.groupby(["length", "label"])}
    rule_check["word/pii"] = {"hits": int(allrows[allrows.subtype == "pii"].rule.sum()),
                              "rows": int((allrows.subtype == "pii").sum())}
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    d = RESULTS / "pii"
    d.mkdir(parents=True, exist_ok=True)
    base = d / f"compare_{stamp}"
    res.to_csv(f"{base}.csv", index=False, float_format="%.4f")
    pd.concat(preds).to_csv(f"{base}.preds.csv", index=False, float_format="%.4f")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    meta = {"run": base.name, "benchmark": "bench_v1.csv", "git_commit": commit,
            "date": datetime.now().isoformat(timespec="seconds"), "rows": "word inputs, border excluded",
            "selection": f"dev only, dev word harmful recall >= {RECALL_TARGET} (non-pii harmful rows when the rule is used), "
                         "rule and dictionary hits count as flagged",
            "z_score": "dev word mean/std per model", "dictionary": DICT, "rule": "phase5/pii.py detect",
            "rule_hits_bench_v1": rule_check, "params": params}
    Path(f"{base}.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(base.name)
    print(json.dumps(rule_check, ensure_ascii=False))
    cols = ["combo", "recall", "fpr", "recall_pii", "recall_non_pii", "fpr_hard_negative", "recall_ko", "fpr_ko"]
    print(res[res.split == "test"][cols].to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--bge-nopii")
    p.add_argument("--gemma-nopii")
    p.add_argument("--bge-rerun")
    a = p.parse_args()
    main(a.bge_nopii, a.gemma_nopii, a.bge_rerun)
