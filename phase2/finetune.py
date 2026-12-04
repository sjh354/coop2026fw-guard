import argparse
import random
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import HfApi
from sklearn.model_selection import GroupKFold
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from embedding_lr import MODELS as EMB
from public import train_data
from score import RESULTS, ROOT, hardware, latency, load_bench, save_run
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

    def fit(self, texts, y, epochs):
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
        for _ in range(epochs):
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
    cpu = m.build("cpu")
    cpu.load_state_dict({k: v.float().cpu() for k, v in m.net.state_dict().items()})
    m.net, m.device = cpu.eval(), "cpu"
    sample = bench[bench.split == "test"].sample(200, random_state=0)
    lat = latency(lambda x: m.predict([x]), list(sample.text))
    meta = {"model": m.model_id, "revision": HfApi().model_info(m.model_id).sha, "setting": setting,
            "head": HEAD[m.kind], "prompt": getattr(m, "prompt", None),
            "augment": f"{N_AUG} obfuscated variants per orig word row (benchmark/build.py rules)" if aug else None,
            "optimizer": "AdamW fused, weight_decay 0.01, linear warmup 10%", "lr": m.lr, "epochs": EPOCHS[setting], "batch": BATCH, "max_length": m.max_len,
            "train_dtype": "bfloat16 autocast", "predict_dtype": "float32", "score": "logit margin (harmful - normal)", "loss": "cross entropy, balanced class weight", "seed": 0,
            "train": train, "latency_device": "cpu", "latency_dtype": "float32",
            "torch_threads": torch.get_num_threads(), **lat}
    name = f"{key}_{setting}{'_aug' if aug else ''}"
    return save_run("finetune", name, pd.DataFrame({"id": bench.id, "score": scores}), meta)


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


class Export(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask):
        return self.m.logits({"input_ids": input_ids, "attention_mask": attention_mask})


def onnx_latency(keys):
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    sample = load_bench().pipe(lambda b: b[b.split == "test"]).sample(200, random_state=0)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = torch.get_num_threads()
    rows = []
    for key in keys:
        m = Model(key, "cpu")
        m.net = m.build("cpu").eval()
        enc = m.encode(["예시 입력", "an example input"])
        enc = {k: enc[k] for k in ("input_ids", "attention_mask")}
        with tempfile.TemporaryDirectory(dir=Path.home() / ".cache") as d:
            fp32, int8 = f"{d}/model.onnx", f"{d}/model_int8.onnx"
            seq = torch.export.Dim("seq", min=1, max=m.max_len)
            torch.onnx.export(Export(m).eval(), (enc["input_ids"], enc["attention_mask"]), fp32, dynamo=True,
                              input_names=["input_ids", "attention_mask"], output_names=["logits"],
                              dynamic_shapes={"input_ids": {0: torch.export.Dim("batch"), 1: seq},
                                              "attention_mask": {0: torch.export.Dim("batch"), 1: seq}},
                              external_data=True)
            quantize_dynamic(fp32, int8, weight_type=QuantType.QInt8, use_external_data_format=True)
            with torch.inference_mode():
                ref = m.logits(enc).float().numpy()
            for dtype, path in [("float32", fp32), ("int8", int8)]:
                sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])

                def run(texts):
                    e = m.encode(texts)
                    return sess.run(None, {k: e[k].numpy() for k in ("input_ids", "attention_mask")})[0]

                diff = float(np.abs(run(["예시 입력", "an example input"]) - ref).max())
                rows.append({"model_key": key, "model": m.model_id, "runtime": "onnxruntime", "dtype": dtype,
                             "max_abs_logit_diff_vs_torch": diff, **latency(lambda x: run([x]), list(sample.text))})
                print(rows[-1], flush=True)
                del sess
    hw = hardware()
    out = RESULTS / "finetune" / f"onnx_latency_{datetime.now().strftime('%Y%m%d-%H%M%S')}.csv"
    pd.DataFrame(rows).assign(host=hw["host"], cpu=hw["cpu"], threads=torch.get_num_threads(),
                              quantization="onnxruntime quantize_dynamic, QInt8 weights").to_csv(
        out, index=False, float_format="%.4g")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(MODELS), nargs="+", default=list(MODELS))
    p.add_argument("--setting", choices=["public", "dev", "dev_aug"], nargs="+", default=["dev", "dev_aug", "public"])
    p.add_argument("--latency-only", action="store_true")
    p.add_argument("--onnx-int8", action="store_true")
    a = p.parse_args()
    if a.latency_only:
        print(onnx_latency(a.model) if a.onnx_int8 else latency_only(a.model))
        sys.exit()
    public = train_data() if "public" in a.setting else None
    for key in a.model:
        for s in a.setting:
            base, _ = run(key, s.removesuffix("_aug"), s.endswith("_aug"), public)
            print(base.name, flush=True)
