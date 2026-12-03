import re
import urllib.request
from collections import Counter
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from huggingface_hub import hf_hub_download

from score import load_bench

CACHE = Path.home() / ".cache" / "guard"
KMHAS_URL = "https://raw.githubusercontent.com/adlnlp/K-MHaS/main/data/kmhas_train.txt"


def kotox_train():
    d = pd.read_csv(hf_hub_download("ssgyejin/KOTOX", "data/total/train.csv", repo_type="dataset"))
    parts = [("neutral", 0), ("toxic", 1), ("neutral_obfuscated_texts", 0), ("toxic_obfuscated_texts", 1)]
    return pd.concat([pd.DataFrame({"text": d[c], "label": y}) for c, y in parts]).assign(lang="ko", source="kotox")


def kmhas_train():
    path = CACHE / "kmhas_train.txt"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(KMHAS_URL, path)
    d = pd.read_csv(path, sep="\t")
    return pd.DataFrame({"text": d.document, "label": (d.label.astype(str) != "8").astype(int),
                         "lang": "ko", "source": "kmhas"})


def textdetox_train():
    bench = set(load_bench().text)
    tox = load_dataset("textdetox/multilingual_toxicity_dataset")
    out = []
    for lang in ["en", "es"]:
        d = tox[lang].to_pandas()
        d = d[~d.text.isin(bench)]
        out.append(pd.DataFrame({"text": d.text, "label": d.toxic, "lang": lang, "source": "textdetox"}))
    return pd.concat(out)


def train_data():
    d = pd.concat([kotox_train(), kmhas_train(), textdetox_train()]).dropna(subset=["text"])
    return d.drop_duplicates(["lang", "text"]).reset_index(drop=True)


def syllable_grams(text):
    s = re.sub("[^가-힣]", "", str(text))
    return {s[i:i + n] for n in (2, 3) for i in range(len(s) - n + 1)}


def ko_lexicon(min_count=10, min_ratio=0.9):
    d = pd.concat([kotox_train(), kmhas_train()])
    toxic, normal = Counter(), Counter()
    for text, label in zip(d.text, d.label):
        (toxic if label else normal).update(syllable_grams(text))
    return sorted(g for g, t in toxic.items()
                  if t >= min_count and (t + 1) / (t + normal[g] + 2) >= min_ratio)


def lexicon():
    lex = load_dataset("textdetox/multilingual_toxic_lexicon")
    return {"ko": ko_lexicon(), "en": list(lex["en"]["text"]), "es": list(lex["es"]["text"])}
