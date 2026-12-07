import argparse
import json
import shutil
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from huggingface_hub import HfApi
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from public import train_data
from quant import EXAMPLE, QUANT, export_int8, run_batches, session
from score import CACHE, CKPT, EXTRA, ROOT, latency, load_bench, load_extra, save_run

MODELS = {
    "e5_small": ("intfloat/multilingual-e5-small", "query: "),
    "granite_97m_r2": ("ibm-granite/granite-embedding-97m-multilingual-r2", ""),
    "embeddinggemma": ("google/embeddinggemma-300m", "task: classification | query: "),
    "bge_m3": ("BAAI/bge-m3", ""),
    "potion": ("minishlab/potion-multilingual-128M", ""),
}
MAX_LEN = 128


def fit(x, y):
    return LogisticRegression(max_iter=3000, class_weight="balanced").fit(x, y)


def int8_embedder(st, prompt, d):
    def tokenize(texts):
        return st.tokenize([prompt + t for t in texts])

    _, path = export_int8(lambda f: st(f)["sentence_embedding"], st, tokenize(EXAMPLE),
                          MAX_LEN, d)
    run_q = session(path)

    def embed(texts, dev=None):
        x = run_batches(run_q, tokenize, texts, 1)
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    return embed


def run(key, settings, public, int8=False, save=False, extra=None):
    model_id, prompt = MODELS[key]
    device = "cpu" if int8 or not torch.cuda.is_available() else "cuda"
    st = SentenceTransformer(model_id, device=device)
    if key != "potion":
        st.max_seq_length = MAX_LEN

    def embed(texts, dev=None):
        return st.encode(list(texts), prompt=prompt, batch_size=64, normalize_embeddings=True,
                         convert_to_numpy=True, device=dev)

    tmp = tempfile.TemporaryDirectory(dir=CACHE)
    if int8:
        embed = int8_embedder(st.eval(), prompt, tmp.name)
    bench = load_bench()
    xb = embed(bench.text)
    xp = embed(public.text.astype(str)) if "public" in settings else None
    xe = embed(extra.text) if "dev_p4" in settings else None
    st.to("cpu")
    revision = HfApi().model_info(model_id).sha
    sample = bench[bench.split == "test"].sample(200, random_state=0)
    out = []
    for setting in settings:
        scores = pd.Series(np.nan, index=bench.index)
        if setting == "public":
            clf = fit(xp, public.label.to_numpy())
            scores[:] = clf.predict_proba(xb)[:, 1]
            train = {f"{l}/{s}": int(n) for (l, s), n in public.groupby(["lang", "source"]).size().items()}
        else:
            dev = np.flatnonzero((bench.split == "dev") & (bench.label != "border"))
            y = (bench.label.iloc[dev] == "harmful").astype(int).to_numpy()
            keep = bench.subtype.iloc[dev].to_numpy() != "pii" if setting == "dev_nopii" else np.ones(len(dev), bool)
            if setting == "dev_p4":
                def fit_dev(i):
                    i = i[keep[i]]
                    return fit(np.vstack([xb[dev[i]], xe]), np.concatenate([y[i], extra.y.to_numpy()]))
            else:
                def fit_dev(i):
                    i = i[keep[i]]
                    return fit(xb[dev[i]], y[i])
            for tr, te in GroupKFold(5).split(dev, groups=bench.base_id.iloc[dev]):
                scores.iloc[dev[te]] = fit_dev(tr).predict_proba(xb[dev[te]])[:, 1]
            clf = fit_dev(np.arange(len(dev)))
            rest = np.flatnonzero(scores.isna())
            scores.iloc[rest] = clf.predict_proba(xb[rest])[:, 1]
            train = {"bench_dev_rows": int(keep.sum())}
            if setting == "dev_nopii":
                train["excluded"] = f"{int((~keep).sum())} subtype=pii rows (handled by phase5/pii.py rule)"
            if setting == "dev_p4":
                train["extra"] = {"file": str(EXTRA.relative_to(ROOT)), "rows": len(extra),
                                  "used_in": "every training fold and the final fit, never in validation folds"}
        lat = latency(lambda t: clf.predict_proba(embed([t], "cpu")), list(sample.text))
        meta = {"model": model_id, "revision": revision, "setting": setting, "prompt": prompt,
                "classifier": "logistic regression (class_weight=balanced) on normalized embedding",
                "embedding_dim": int(xb.shape[1]), "dtype": "int8 weights" if int8 else "float32",
                "max_length": MAX_LEN, "train": train, "embedding_device": "cpu (onnxruntime)" if int8 else device,
                "quantization": QUANT if int8 else None, "int8_batch": 1 if int8 else None, "latency_device": "cpu",
                "torch_threads": torch.get_num_threads(), **lat}
        name = f"{key}_{setting}{'_onnx_int8' if int8 else ''}"
        out.append(save_run("embedding_lr", name, pd.DataFrame({"id": bench.id, "score": scores}), meta))
        if save:
            d = CKPT / out[-1][0].name
            d.mkdir(parents=True)
            joblib.dump(clf, d / "logistic_regression.joblib")
            for f in Path(tmp.name).glob("model_int8.onnx*"):
                shutil.copy(f, d)
            info = {"model_key": key, "results_run": out[-1][0].name,
                    "files": {"logistic_regression.joblib": "sklearn LogisticRegression on normalized embedding",
                              **({"model_int8.onnx": f"{QUANT}, sentence embedding"} if int8 else {})},
                    **{k: meta[k] for k in ("model", "revision", "setting", "prompt", "max_length", "dtype", "train")}}
            (d / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2))
            print("checkpoint", d, flush=True)
    tmp.cleanup()
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(MODELS), nargs="+", default=list(MODELS))
    p.add_argument("--setting", choices=["public", "dev", "dev_p4", "dev_nopii"], nargs="+", default=["public", "dev"])
    p.add_argument("--onnx-int8", action="store_true")
    p.add_argument("--save", action="store_true")
    a = p.parse_args()
    public = train_data() if "public" in a.setting else None
    extra = load_extra() if "dev_p4" in a.setting else None
    for key in a.model:
        for path, _ in run(key, a.setting, public, a.onnx_int8, a.save, extra):
            print(path.name, flush=True)
