"""벤치마크 test v2 최종 채점.

저장한 체크포인트로 test v2를 채점한다. threshold와 점수 표준화(평균 조합)는 cascade 결과에서 v1 dev로 정한 값을 그대로 쓴다.
채점 전에 같은 체크포인트로 v1 test를 다시 채점해, cascade에 쓴 run의 저장 점수와 같은지 확인한다.
실행: python phase4/score_v2.py --bge-p4 CKPT --bge CKPT --gemma CKPT  (저장소 최상위에서)
"""
import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "phase2"))
from dictionary import Dictionary
from public import lexicon
from quant import run_batches, session
from score import RECALL_TARGET, RESULTS, curve_point, hardware, load_bench

from sklearn.metrics import roc_auc_score

CASCADE = "cascade/cascade_20261204-171116"
V2 = ROOT / "benchmark" / "bench_v2_test.csv"
DICT = "사전 정확 매칭 (정규화)"
BGE_P4 = "bge-m3 fine-tuning + 보강 (ONNX int8)"
BGE = "bge-m3 fine-tuning (ONNX int8)"
GEMMA = "embeddinggemma-300m + LR (ONNX int8)"
COMBOS = {
    f"{DICT} → {BGE_P4}": ("dict", [BGE_P4]),
    f"{DICT} → {BGE} + {GEMMA}": ("dict", [BGE, GEMMA]),
    BGE_P4: ("single", [BGE_P4]),
    BGE: ("single", [BGE]),
}
FINAL, PHASE3 = list(COMBOS)[:2]
N_BOOT = 2000


def encoder(ckpt):
    info = json.loads((ckpt / "info.json").read_text())
    st = SentenceTransformer(info["model"], revision=info["revision"], device="cpu")
    st.max_seq_length = info["max_length"]
    run = session(str(ckpt / "model_int8.onnx"))

    def tokenize(texts):
        return st.tokenize([(info["prompt"] or "") + t for t in texts])

    if info["model_key"] == "embeddinggemma":
        clf = joblib.load(ckpt / "logistic_regression.joblib")

        def score(texts):
            x = run_batches(run, tokenize, texts, 1)
            return clf.predict_proba(x / np.linalg.norm(x, axis=1, keepdims=True))[:, 1]
    else:
        def score(texts):
            lg = run_batches(run, tokenize, texts, 1)
            return lg[:, 1] - lg[:, 0]
    return score, info


def metrics(d, flag):
    y, hn, obf = d.harmful.to_numpy(), (d.subset == "hard_negative").to_numpy(), (d.variant != "orig").to_numpy()
    r = {"recall": flag[y].mean(), "fpr": flag[~y].mean()}
    for lang in ["ko", "en", "es"]:
        l = (d.lang == lang).to_numpy()
        r[f"recall_{lang}"], r[f"fpr_{lang}"] = flag[y & l].mean(), flag[~y & l].mean()
    r.update(recall_obf=flag[y & obf].mean(), fpr_normal_obf=flag[~y & obf].mean(), fpr_hard_negative=flag[hn].mean())
    for c in sorted(d.category[hn].unique()):
        m = hn & (d.category == c).to_numpy()
        r[f"fpr_hard_negative_{c}"] = flag[m].mean()
    return r


def main(ckpts):
    meta_c = json.loads((RESULTS / f"{CASCADE}.meta.json").read_text())
    params, inputs = meta_c["params"], meta_c["inputs"]
    v1 = load_bench()
    v1w = v1[(v1.length == "word") & (v1.label != "border")].reset_index(drop=True)
    v2 = pd.read_csv(V2, keep_default_na=False).assign(harmful=lambda d: d.label == "harmful")
    test1 = v1w[v1w.split == "test"]

    d = Dictionary(lexicon(), True, "exact")
    scorers = {DICT: (lambda texts, langs: np.array([d.score(t, l) for t, l in zip(texts, langs)]), None)}
    for name, path in ckpts.items():
        fn, info = encoder(Path(path).expanduser())
        scorers[name] = (lambda texts, langs, fn=fn: fn(list(texts)), info)

    check, s2, zs = {}, {}, {}
    for name, (fn, info) in scorers.items():
        saved = pd.read_csv(RESULTS / f"{inputs[name]}.preds.csv").set_index("id").score
        again = fn(test1.text, test1.lang)
        diff = np.abs(again - saved.reindex(test1.id).to_numpy())
        check[name] = {"saved_run": inputs[name], "checkpoint": ckpts.get(name), "v1_test_rows": len(test1),
                       "max_abs_diff": float(diff.max()), "rows_diff_over_1e-3": int((diff > 1e-3).sum())}
        print(name, check[name], flush=True)
        dev = saved.reindex(v1w.id[v1w.split == "dev"]).to_numpy()
        zs[name] = (float(dev.mean()), float(dev.std()))
    if any(c["rows_diff_over_1e-3"] for c in check.values()):
        sys.exit("checkpoint scores do not reproduce the saved v1 test scores; test v2 not scored")
    for name, (fn, info) in scorers.items():
        s2[name] = fn(v2.text, v2.lang)

    hit = s2[DICT] >= 0.5
    flags, rows, scores = {}, [], {}
    for combo, (kind, encs) in COMBOS.items():
        p = params[combo]
        if len(encs) == 1:
            sc = s2[encs[0]]
        else:
            sc = np.mean([(s2[e] - zs[e][0]) / zs[e][1] for e in encs], axis=0)
        if kind == "dict":
            sc = np.where(hit, np.inf, sc)
        scores[combo], flags[combo] = sc, sc >= p["threshold"]
        r = {"combo": combo, "threshold_from_v1_dev": p["threshold"], **metrics(v2, flags[combo])}
        if kind == "dict":
            r["dictionary_hit_rate"] = hit.mean()
        if kind == "single":
            y = v2.harmful.to_numpy()
            r["auroc"] = roc_auc_score(y, sc)
            r["fpr_at_recall95_v2_threshold"] = curve_point(y, sc)[1]
        rows.append(r)
    res = pd.DataFrame(rows)

    y, hn = v2.harmful.to_numpy(), (v2.subset == "hard_negative").to_numpy()
    groups = v2.base_id.to_numpy()
    ug = np.unique(groups)
    gi = {g: np.flatnonzero(groups == g) for g in ug}
    rng = np.random.default_rng(0)
    idx = [np.concatenate([gi[g] for g in rng.choice(ug, len(ug))]) for _ in range(N_BOOT)]
    boot = {}
    for a, b in [(PHASE3, FINAL), (BGE, BGE_P4)]:
        fa, fb = flags[a], flags[b]
        for m, nm in [(y, "recall"), (~y, "fpr"), (hn, "fpr_hard_negative")]:
            diff = [fb[i][m[i]].mean() - fa[i][m[i]].mean() for i in idx]
            boot[f"{b} vs {a}: {nm}"] = {"diff": float(fb[m].mean() - fa[m].mean()),
                                        "ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]}

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = RESULTS / "test_v2"
    out.mkdir(parents=True, exist_ok=True)
    base = out / f"test_v2_{stamp}"
    res.to_csv(f"{base}.csv", index=False, float_format="%.4f")
    pd.concat([pd.DataFrame({"id": v2.id, "combo": c, "score": scores[c], "flag": flags[c].astype(int)})
               for c in COMBOS]).to_csv(f"{base}.preds.csv", index=False)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    meta = {"run": base.name, "benchmark": V2.name, "rows": len(v2), "git_commit": commit,
            "date": datetime.now().isoformat(timespec="seconds"), "hardware": hardware(),
            "selection": f"thresholds and z-score stats from v1 dev ({CASCADE}), dev word harmful recall >= "
                         f"{RECALL_TARGET}; nothing tuned on test v2",
            "checkpoints": ckpts, "v1_reproduction_check": check, "z_score_v1_dev": zs,
            "bootstrap": {"unit": "base_id", "n": N_BOOT, "results": boot}}
    Path(f"{base}.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(base.name)
    print(res.set_index("combo").T.to_string(float_format=lambda x: f"{x:.3f}"))
    print(json.dumps(boot, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--bge-p4", required=True)
    p.add_argument("--bge", required=True)
    p.add_argument("--gemma", required=True)
    a = p.parse_args()
    main({BGE_P4: a.bge_p4, BGE: a.bge, GEMMA: a.gemma})
