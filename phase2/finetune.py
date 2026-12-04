import argparse
import random
import sys

import numpy as np
import pandas as pd
import torch
from huggingface_hub import HfApi
from sklearn.model_selection import GroupKFold
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from public import train_data
from score import ROOT, latency, load_bench, save_run

sys.path.insert(0, str(ROOT / "benchmark"))
from build import obfuscate, RULES

MODELS = {
    "mmbert_small": ("jhu-clsp/mmBERT-small", 5e-5, 64),
    "xlmr_base": ("FacebookAI/xlm-roberta-base", 2e-5, 64),
    "mdeberta_base": ("microsoft/mdeberta-v3-base", 3e-5, 64),
    "byt5_small": ("google/byt5-small", 1e-4, 128),
    "canine_c": ("google/canine-c", 5e-5, 128),
}
BATCH = 32
EPOCHS = {"public": 2, "dev": 8}
N_AUG = 2


def augment(df):
    rng = random.Random(0)
    rows = []
    for r in df.itertuples():
        if r.length != "word" or r.variant != "orig":
            continue
        starts = rng.sample(range(len(RULES[r.lang])), N_AUG)
        for s in starts:
            _, out = obfuscate(r.text, r.lang, s, set())
            if out:
                rows.append({"text": out, "y": r.y})
    return pd.concat([df[["text", "y"]], pd.DataFrame(rows)], ignore_index=True)


class Model:
    def __init__(self, key, device):
        self.model_id, self.lr, self.max_len = MODELS[key]
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(self.model_id)

    def encode(self, texts):
        return self.tok(list(texts), padding=True, truncation=True, max_length=self.max_len, return_tensors="pt",
                        pad_to_multiple_of=4 if "canine" in self.model_id else None)

    def fit(self, texts, y, epochs):
        torch.manual_seed(0)
        self.net = AutoModelForSequenceClassification.from_pretrained(self.model_id, num_labels=2, dtype=torch.float32).to(self.device)
        texts, y = np.asarray(texts, dtype=object), np.asarray(y)
        w = torch.tensor(len(y) / (2 * np.bincount(y, minlength=2)), dtype=torch.float, device=self.device)
        steps = epochs * int(np.ceil(len(y) / BATCH))
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=0.01, fused=True)
        sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
        rng = np.random.default_rng(0)
        self.net.train()
        for _ in range(epochs):
            for idx in np.array_split(rng.permutation(len(y)), int(np.ceil(len(y) / BATCH))):
                enc = self.encode(texts[idx]).to(self.device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = self.net(**enc).logits
                loss = torch.nn.functional.cross_entropy(logits.float(), torch.tensor(y[idx], device=self.device),
                                                         weight=w)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
        self.net.eval()
        return self

    @torch.inference_mode()
    def predict(self, texts, batch=128):
        out = []
        texts = list(texts)
        for i in range(0, len(texts), batch):
            enc = self.encode(texts[i:i + batch]).to(self.device)
            with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
                out.append(self.net(**enc).logits.float().softmax(-1)[:, 1].cpu())
        return torch.cat(out).numpy()


def run(key, setting, aug, public):
    bench = load_bench()
    m = Model(key, "cuda")
    scores = pd.Series(np.nan, index=bench.index)
    if setting == "public":
        tr = pd.DataFrame({"text": public.text.astype(str), "y": public.label.astype(int)})
        m.fit(tr.text, tr.y, EPOCHS[setting])
        scores[:] = m.predict(bench.text)
        train = {f"{l}/{s}": int(n) for (l, s), n in public.groupby(["lang", "source"]).size().items()}
    else:
        dev = bench[(bench.split == "dev") & (bench.label != "border")].assign(
            y=lambda d: (d.label == "harmful").astype(int))
        prep = augment if aug else (lambda d: d[["text", "y"]])
        for tr, te in GroupKFold(5).split(dev, groups=dev.base_id):
            t = prep(dev.iloc[tr])
            m.fit(t.text, t.y, EPOCHS[setting])
            scores[dev.index[te]] = m.predict(dev.text.iloc[te])
        t = prep(dev)
        m.fit(t.text, t.y, EPOCHS[setting])
        rest = bench.index[scores.isna()]
        scores[rest] = m.predict(bench.text[rest])
        train = {"bench_dev_rows": len(dev), "train_rows_final": len(t)}
    cpu = AutoModelForSequenceClassification.from_pretrained(m.model_id, num_labels=2, dtype=torch.float32)
    cpu.load_state_dict({k: v.float().cpu() for k, v in m.net.state_dict().items()})
    m.net, m.device = cpu.eval(), "cpu"
    sample = bench[bench.split == "test"].sample(200, random_state=0)
    lat = latency(lambda x: m.predict([x]), list(sample.text))
    meta = {"model": m.model_id, "revision": HfApi().model_info(m.model_id).sha, "setting": setting,
            "augment": f"{N_AUG} obfuscated variants per orig word row (benchmark/build.py rules)" if aug else None,
            "optimizer": "AdamW fused, weight_decay 0.01, linear warmup 10%", "lr": m.lr, "epochs": EPOCHS[setting], "batch": BATCH, "max_length": m.max_len,
            "train_dtype": "bfloat16 autocast", "loss": "cross entropy, balanced class weight", "seed": 0,
            "train": train, "latency_device": "cpu", "latency_dtype": "float32",
            "torch_threads": torch.get_num_threads(), **lat}
    name = f"{key}_{setting}{'_aug' if aug else ''}"
    return save_run("finetune", name, pd.DataFrame({"id": bench.id, "score": scores}), meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(MODELS), nargs="+", default=list(MODELS))
    p.add_argument("--setting", choices=["public", "dev", "dev_aug"], nargs="+", default=["dev", "dev_aug", "public"])
    a = p.parse_args()
    public = train_data() if "public" in a.setting else None
    for key in a.model:
        for s in a.setting:
            base, _ = run(key, s.removesuffix("_aug"), s.endswith("_aug"), public)
            print(base.name, flush=True)
