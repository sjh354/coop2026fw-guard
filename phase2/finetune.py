import argparse
import copy
import json
import random
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import HfApi
from safetensors.torch import load_model, save_model
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from embedding_lr import MODELS as EMB
from public import train_data
from quant import EXAMPLE, INPUTS, QUANT, export_int8, run_batches, session
from score import CACHE, CKPT, EXTRA, RESULTS, ROOT, hardware, latency, load_bench, load_extra, save_run
from toxicity_clf import MODELS as TOX

sys.path.insert(0, str(ROOT / "benchmark"))
from build import obfuscate, RULES

MODELS = {
    "mmbert_small": ("jhu-clsp/mmBERT-small", 5e-5, 64, "cls"),
    "xlmr_base": ("FacebookAI/xlm-roberta-base", 2e-5, 64, "cls"),
    "mdeberta_base": ("microsoft/mdeberta-v3-base", 3e-5, 64, "cls"),
    "byt5_small": ("google/byt5-small", 1e-4, 128, "cls"),
    "canine_c": ("google/canine-c", 5e-5, 128, "cls"),
    "horizon_small": (TOX["horizon_small"][0], 5e-5, 64, "cls"),
    "horizon_base": (TOX["horizon_base"][0], 3e-5, 64, "cls"),
    "textdetox_mbert": (TOX["textdetox_mbert"][0], 2e-5, 64, "cls"),
    "kor_unsmile": (TOX["kor_unsmile"][0], 2e-5, 64, "cls"),
    "korean_curse": (TOX["korean_curse"][0], 2e-5, 64, "cls"),
    "e5_small": (EMB["e5_small"][0], 5e-5, 64, "st"),
    "granite_97m_r2": (EMB["granite_97m_r2"][0], 5e-5, 64, "st"),
    "embeddinggemma": (EMB["embeddinggemma"][0], 2e-5, 64, "st"),
    "bge_m3": (EMB["bge_m3"][0], 1e-5, 64, "st"),
    "potion": (EMB["potion"][0], 1e-3, 64, "st"),
}
HEAD_LR = 1e-3
HEAD = {"cls": "AutoModelForSequenceClassification, 2-class head (new head when label count differs)",
        "st": f"sentence-transformers pipeline (same prompt and pooling as embedding_lr, final Normalize removed) "
              f"+ linear head (lr {HEAD_LR})"}
BATCH = 32
EPOCHS = {"public": 2, "dev": 8, "dev_nopii": 8}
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


class STHead(torch.nn.Module):
    def __init__(self, st):
        super().__init__()
        self.st = st
        self.head = torch.nn.Linear(st.get_sentence_embedding_dimension(), 2)

    def forward(self, **features):
        return self.head(self.st(features)["sentence_embedding"])


class Model:
    def __init__(self, key, device):
        self.key = key
        self.model_id, self.lr, self.max_len, self.kind = MODELS[key]
        self.device = device
        self.log = []
        if self.kind == "cls":
            self.tok = AutoTokenizer.from_pretrained(self.model_id)
        else:
            self.prompt = EMB[key][1]

    def build(self, device):
        if self.kind == "cls":
            return AutoModelForSequenceClassification.from_pretrained(
                self.model_id, num_labels=2, dtype=torch.float32, ignore_mismatched_sizes=True).to(device)
        st = SentenceTransformer(self.model_id, device=device).float()
        if self.key != "potion":
            st.max_seq_length = self.max_len
        head = STHead(st)
        if type(st[len(st) - 1]).__name__ == "Normalize":
            del st[len(st) - 1]
        return head.to(device)

    def encode(self, texts):
        if self.kind == "st":
            enc = self.net.st.tokenize([self.prompt + t for t in texts])
            return {k: v.to(self.device) for k, v in enc.items() if torch.is_tensor(v)}
        return self.tok(list(texts), padding=True, truncation=True, max_length=self.max_len, return_tensors="pt",
                        pad_to_multiple_of=4 if "canine" in self.model_id else None).to(self.device)

    def logits(self, enc):
        out = self.net(**enc)
        return out if self.kind == "st" else out.logits

    def fit(self, texts, y, epochs, tag="final", val=None):
        torch.manual_seed(0)
        self.net = self.build(self.device)
        texts, y = np.asarray(texts, dtype=object), np.asarray(y)
        w = torch.tensor(len(y) / (2 * np.bincount(y, minlength=2)), dtype=torch.float, device=self.device)
        steps = epochs * int(np.ceil(len(y) / BATCH))
        groups = [{"params": self.net.parameters()}]
        if self.kind == "st":
            groups = [{"params": self.net.st.parameters()}, {"params": self.net.head.parameters(), "lr": HEAD_LR}]
        opt = torch.optim.AdamW(groups, lr=self.lr, weight_decay=0.01, fused=True)
        sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
        rng = np.random.default_rng(0)
        self.net.train()
        step = 0
        for ep in range(1, epochs + 1):
            losses = []
            for idx in np.array_split(rng.permutation(len(y)), int(np.ceil(len(y) / BATCH))):
                enc = self.encode(list(texts[idx]))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = self.logits(enc)
                loss = torch.nn.functional.cross_entropy(logits.float(), torch.tensor(y[idx], device=self.device),
                                                         weight=w)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                losses.append(loss.item())
                self.log.append({"fit": tag, "kind": "step", "epoch": ep, "step": step, "train_loss": losses[-1],
                                 "lr": sched.get_last_lr()[0]})
            row = {"fit": tag, "kind": "epoch", "epoch": ep, "step": step, "train_loss": float(np.mean(losses))}
            if val is not None:
                self.net.eval()
                vy = np.asarray(val[1])
                margin = self.predict(val[0])
                vw = w.cpu().numpy()[vy]
                row["val_loss"] = float(np.sum(vw * np.logaddexp(0, -(2 * vy - 1) * margin)) / vw.sum())
                row["val_auroc"] = roc_auc_score(vy, margin)
                self.net.train()
            self.log.append(row)
        self.net.eval()
        return self

    @torch.inference_mode()
    def predict(self, texts, batch=128):
        out = []
        texts = list(texts)
        for i in range(0, len(texts), batch):
            logits = self.logits(self.encode(texts[i:i + batch])).float()
            out.append((logits[:, 1] - logits[:, 0]).cpu())
        return torch.cat(out).numpy()


def to_cpu(m):
    cpu = m.build("cpu")
    cpu.load_state_dict({k: v.float().cpu() for k, v in m.net.state_dict().items()})
    c = copy.copy(m)
    c.net, c.device = cpu.eval(), "cpu"
    return c


def int8_predict(m, texts):
    c = to_cpu(m)
    with tempfile.TemporaryDirectory(dir=CACHE) as d:
        _, path = export_int8(c.logits, c.net, c.encode(EXAMPLE), c.max_len, d)
        lg = run_batches(session(path), c.encode, texts, 1)
    return lg[:, 1] - lg[:, 0]


def save_checkpoint(c, base, meta):
    d = CKPT / base.name
    d.mkdir(parents=True)
    save_model(c.net, str(d / "model.safetensors"))
    export_int8(c.logits, c.net, c.encode(EXAMPLE), c.max_len, d)
    info = {"model_key": c.key, "results_run": base.name, "load": "finetune.load_checkpoint(path)",
            "files": {"model.safetensors": "float32 state_dict", "model.onnx": "ONNX float32",
                      "model_int8.onnx": QUANT},
            **{k: meta[k] for k in ("model", "revision", "setting", "prompt", "max_length", "augment", "train")}}
    (d / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2))
    return d


def load_checkpoint(path):
    info = json.loads((Path(path) / "info.json").read_text())
    m = Model(info["model_key"], "cpu")
    m.net = m.build("cpu").eval()
    load_model(m.net, str(Path(path) / "model.safetensors"))
    return m


def run(key, setting, aug, public, int8=False, save=False, extra=None):
    bench = load_bench()
    m = Model(key, "cuda")
    scores = pd.Series(np.nan, index=bench.index)
    q = pd.Series(np.nan, index=bench.index)

    def predict(idx, texts):
        scores[idx] = m.predict(texts)
        if int8:
            q[idx] = int8_predict(m, texts)

    if setting == "public":
        tr = pd.DataFrame({"text": public.text.astype(str), "y": public.label.astype(int)})
        m.fit(tr.text, tr.y, EPOCHS[setting], "public")
        predict(bench.index, bench.text)
        train = {f"{l}/{s}": int(n) for (l, s), n in public.groupby(["lang", "source"]).size().items()}
    else:
        dev = bench[(bench.split == "dev") & (bench.label != "border")].assign(
            y=lambda d: (d.label == "harmful").astype(int))
        base = augment if aug else (lambda d: d[["text", "y"]])
        keep = (lambda d: d[d.subtype != "pii"]) if setting == "dev_nopii" else (lambda d: d)
        prep = base if extra is None else (lambda d: pd.concat([base(d), extra[["text", "y"]]], ignore_index=True))
        for k, (tr, te) in enumerate(GroupKFold(5).split(dev, groups=dev.base_id)):
            t = prep(keep(dev.iloc[tr]))
            m.fit(t.text, t.y, EPOCHS[setting], f"fold{k}", (list(dev.text.iloc[te]), dev.y.iloc[te].to_numpy()))
            predict(dev.index[te], dev.text.iloc[te])
        t = prep(keep(dev))
        m.fit(t.text, t.y, EPOCHS[setting])
        rest = bench.index[scores.isna()]
        predict(rest, bench.text[rest])
        train = {"bench_dev_rows": len(keep(dev)), "train_rows_final": len(t)}
        if setting == "dev_nopii":
            train["excluded"] = f"{len(dev) - len(keep(dev))} subtype=pii rows (handled by phase5/pii.py rule)"
        if extra is not None:
            train["extra"] = {"file": str(EXTRA.relative_to(ROOT)), "rows": len(extra),
                              "used_in": "every training fold and the final fit, never in validation folds"}
    c = to_cpu(m)
    sample = bench[bench.split == "test"].sample(200, random_state=0)
    lat = latency(lambda x: c.predict([x]), list(sample.text))
    meta = {"model": m.model_id, "revision": HfApi().model_info(m.model_id).sha, "setting": setting,
            "head": HEAD[m.kind], "prompt": getattr(m, "prompt", None),
            "augment": f"{N_AUG} obfuscated variants per orig word row (benchmark/build.py rules)" if aug else None,
            "optimizer": "AdamW fused, weight_decay 0.01, linear warmup 10%", "lr": m.lr, "epochs": EPOCHS[setting], "batch": BATCH, "max_length": m.max_len,
            "train_dtype": "bfloat16 autocast", "predict_dtype": "float32", "score": "logit margin (harmful - normal)", "loss": "cross entropy, balanced class weight", "seed": 0,
            "train": train, "latency_device": "cpu", "latency_dtype": "float32",
            "torch_threads": torch.get_num_threads(), **lat}
    name = f"{key}_{setting}{'_aug' if aug else ''}{'_p4' if extra is not None else ''}"
    out = [save_run("finetune", name, pd.DataFrame({"id": bench.id, "score": scores}), meta)]
    pd.DataFrame(m.log).to_csv(f"{out[0][0]}.trainlog.csv", index=False, float_format="%.6g")
    if int8:
        meta_q = {k: v for k, v in meta.items() if not k.startswith("latency")}
        meta_q.update(predict_dtype="int8 weights", runtime="onnxruntime (CPU)", quantization=QUANT, int8_batch=1,
                      paired_float32_run=out[0][0].name)
        out.append(save_run("finetune", f"{name}_onnx_int8", pd.DataFrame({"id": bench.id, "score": q}), meta_q))
    if save:
        print("checkpoint", save_checkpoint(c, out[0][0], meta), flush=True)
    return out


def latency_only(keys):
    sample = load_bench().pipe(lambda b: b[b.split == "test"]).sample(200, random_state=0)
    rows = []
    for key in keys:
        m = Model(key, "cpu")
        m.net = m.build("cpu").eval()
        rows.append({"model_key": key, "model": m.model_id, **latency(lambda x: m.predict([x]), list(sample.text))})
        print(rows[-1], flush=True)
    hw = hardware()
    out = RESULTS / "finetune" / f"latency_{datetime.now().strftime('%Y%m%d-%H%M%S')}.csv"
    pd.DataFrame(rows).assign(host=hw["host"], cpu=hw["cpu"], torch_threads=torch.get_num_threads(),
                              dtype="float32").to_csv(out, index=False, float_format="%.3f")
    return out


def onnx_latency(keys):
    sample = load_bench().pipe(lambda b: b[b.split == "test"]).sample(200, random_state=0)
    rows = []
    for key in keys:
        m = Model(key, "cpu")
        m.net = m.build("cpu").eval()
        enc = m.encode(EXAMPLE)
        enc = {k: enc[k] for k in INPUTS}
        with tempfile.TemporaryDirectory(dir=CACHE) as d:
            paths = dict(zip(["float32", "int8"], export_int8(m.logits, m.net, enc, m.max_len, d)))
            with torch.inference_mode():
                ref = m.logits(enc).float().numpy()
            for dtype, path in paths.items():
                run_q = session(path)
                diff = float(np.abs(run_q(enc) - ref).max())
                rows.append({"model_key": key, "model": m.model_id, "runtime": "onnxruntime", "dtype": dtype,
                             "max_abs_logit_diff_vs_torch": diff,
                             **latency(lambda x: run_q(m.encode([x])), list(sample.text))})
                print(rows[-1], flush=True)
    hw = hardware()
    out = RESULTS / "finetune" / f"onnx_latency_{datetime.now().strftime('%Y%m%d-%H%M%S')}.csv"
    pd.DataFrame(rows).assign(host=hw["host"], cpu=hw["cpu"], threads=torch.get_num_threads(),
                              quantization=QUANT).to_csv(out, index=False, float_format="%.4g")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(MODELS), nargs="+", default=list(MODELS))
    p.add_argument("--setting", choices=["public", "dev", "dev_aug", "dev_p4", "dev_nopii"], nargs="+", default=["dev", "dev_aug", "public"])
    p.add_argument("--latency-only", action="store_true")
    p.add_argument("--onnx-int8", action="store_true")
    p.add_argument("--save", action="store_true")
    a = p.parse_args()
    if a.latency_only:
        print(onnx_latency(a.model) if a.onnx_int8 else latency_only(a.model))
        sys.exit()
    public = train_data() if "public" in a.setting else None
    extra = load_extra() if "dev_p4" in a.setting else None
    for key in a.model:
        for s in a.setting:
            for base, _ in run(key, s if s == "dev_nopii" else s.split("_")[0], s == "dev_aug", public, a.onnx_int8, a.save,
                               extra if s == "dev_p4" else None):
                print(base.name, flush=True)
