import argparse

import pandas as pd
import torch
from huggingface_hub import HfApi
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from score import latency, load_bench, save_run

MODELS = {
    "horizon_small": ("Horizon-Labs/multilingual-toxicity-small", "max_sigmoid"),
    "horizon_base": ("Horizon-Labs/multilingual-toxicity-base", "max_sigmoid"),
    "textdetox_mbert": ("textdetox/bert-multilingual-toxicity-classifier", "softmax_1"),
    "kor_unsmile": ("smilegate-ai/kor_unsmile", "1-sigmoid_clean"),
    "korean_curse": ("2tle/korean-curse-detection", "softmax_1"),
}
MAX_LEN = 128


def to_score(logits, rule, model):
    if rule == "max_sigmoid":
        return logits.sigmoid().max(-1).values
    if rule == "softmax_1":
        return logits.softmax(-1)[:, 1]
    return 1 - logits.sigmoid()[:, model.config.label2id["clean"]]


@torch.inference_mode()
def predict(model, tok, rule, texts, device, batch=64):
    out = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
        out.append(to_score(model(**enc.to(device)).logits.float(), rule, model).cpu())
    return torch.cat(out).numpy()


def run(key):
    model_id, rule = MODELS[key]
    bench = load_bench()
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id).eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    scores = predict(model.to(device), tok, rule, list(bench.text), device)
    model.to("cpu")
    sample = bench[bench.split == "test"].sample(200, random_state=0)
    lat = latency(lambda t: predict(model, tok, rule, [t], "cpu"), list(sample.text))
    meta = {"model": model_id, "revision": HfApi().model_info(model_id).sha, "setting": "pretrained",
            "score_rule": rule, "labels": model.config.id2label, "dtype": "float32", "max_length": MAX_LEN,
            "scoring_device": device, "latency_device": "cpu", "torch_threads": torch.get_num_threads(), **lat}
    return save_run("toxicity_clf", key, pd.DataFrame({"id": bench.id, "score": scores}), meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(MODELS), nargs="+", default=list(MODELS))
    for key in p.parse_args().model:
        path, _ = run(key)
        print(path.name)
