import argparse

import numpy as np
import pandas as pd
import torch
from huggingface_hub import HfApi
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from public import train_data
from score import latency, load_bench, save_run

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


def run(key, settings, public):
    model_id, prompt = MODELS[key]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    st = SentenceTransformer(model_id, device=device)
    if key != "potion":
        st.max_seq_length = MAX_LEN

    def embed(texts, dev=None):
        return st.encode(list(texts), prompt=prompt, batch_size=64, normalize_embeddings=True,
                         convert_to_numpy=True, device=dev)

    bench = load_bench()
    xb = embed(bench.text)
    xp = embed(public.text.astype(str)) if "public" in settings else None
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
            for tr, te in GroupKFold(5).split(dev, groups=bench.base_id.iloc[dev]):
                scores.iloc[dev[te]] = fit(xb[dev[tr]], y[tr]).predict_proba(xb[dev[te]])[:, 1]
            clf = fit(xb[dev], y)
            rest = np.flatnonzero(scores.isna())
            scores.iloc[rest] = clf.predict_proba(xb[rest])[:, 1]
            train = {"bench_dev_rows": len(dev)}
        lat = latency(lambda t: clf.predict_proba(embed([t], "cpu")), list(sample.text))
        meta = {"model": model_id, "revision": revision, "setting": setting, "prompt": prompt,
                "classifier": "logistic regression (class_weight=balanced) on normalized embedding",
                "embedding_dim": int(xb.shape[1]), "dtype": "float32", "max_length": MAX_LEN, "train": train,
                "embedding_device": device, "latency_device": "cpu", "torch_threads": torch.get_num_threads(), **lat}
        out.append(save_run("embedding_lr", f"{key}_{setting}", pd.DataFrame({"id": bench.id, "score": scores}), meta))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(MODELS), nargs="+", default=list(MODELS))
    p.add_argument("--setting", choices=["public", "dev"], nargs="+", default=["public", "dev"])
    a = p.parse_args()
    public = train_data() if "public" in a.setting else None
    for key in a.model:
        for path, _ in run(key, a.setting, public):
            print(path.name, flush=True)
