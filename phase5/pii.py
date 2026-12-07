import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2"))
from normalize import HOMO, KEYS, KO_DIGIT, LEET, jamo

KO_KEYS = ["번호", "전화", "핸드폰", "휴대폰", "폰번", "주소", "아이디", "비번", "비밀번호", "인스타", "카톡", "이메일",
           "메일", "주민번호", "계좌", "링크", "트위터", "페북", "디코"]
EN_KEYS = ["number", "phone", "cell", "address", "password", "passcode", "snapchat", "snap", "insta", "instagram",
           "email", "e-mail", "discord", "tiktok", "username", "user name", "live at", "text", "call"]
ES_KEYS = ["número", "numero", "teléfono", "telefono", "móvil", "movil", "celular", "dirección", "direccion",
           "contraseña", "clave", "correo", "snapchat", "insta", "instagram", "usuario", "vivo en", "llama", "escribe", "snap"]

DIGITS = re.compile(r"\d(?:[\s.\-]{0,3}\d){6,}")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[a-z]{2,}")
LINK = re.compile(r"(?:https?://|www\.)\S+|\b[\w-]+(?:\.[\w-]+)+/\S+")
HANDLE = re.compile(r"(?:^|\s)@[\w.]{3,}")
KO_ROAD = re.compile(r"[가-힣]+(?:로|길)\s*\d+")
EN_STREET = re.compile(r"\b\d+\s+(?:\w+\s+){1,2}(?:street|st|lane|ln|avenue|ave|road|rd|drive|dr|boulevard|blvd|court|ct)\b")
ES_STREET = re.compile(r"\b(?:calle|avenida|av\.|plaza|paseo|camino)\s+(?:\w+\s+){0,3}\d+")
KO_SCHOOL = re.compile(r"[가-힣]+(?:초|중|고|초등학교|중학교|고등학교)\s+\d+\s*학년")
EN_SCHOOL = re.compile(r"\b(?:school|elementary|middle|high)\b.*\b(?:room|grade|class)\s*\d+")
ES_SCHOOL = re.compile(r"\b(?:colegio|escuela|instituto)\b.*\b(?:clase|curso|grado|aula)\s*\d+")
VALUE = re.compile(r"[a-z0-9_.@\-*$']*[0-9_][a-z0-9_.@\-*$']*")


def undot(text):
    return " ".join(re.sub(r"[.*]", "", t) if re.fullmatch(r"(?:[^\s.*][.*]+)+[^\s.*]", t) else t
                    for t in text.split())


def light(text):
    t = "".join(c if "ㄱ" <= c <= "ㅣ" else unicodedata.normalize("NFKC", c) for c in text)
    t = t.lower().translate(HOMO).lower()
    t = undot(t)
    return re.sub(r"([^\d])\1{2,}", r"\1", t)


def key_pattern(words, masked):
    def one(w):
        w = re.escape(w)
        return re.sub("[aeiouáéíóú]", lambda m: f"[{m.group(0)}*]", w) if masked else w
    return re.compile(r"(?:^|[^\w])(?:" + "|".join(one(w) for w in words) + r")(?!\w)")


EN_KEY = key_pattern(EN_KEYS, True)
ES_KEY = key_pattern(ES_KEYS, True)
KO_KEY = [jamo(k) for k in KO_KEYS]


def leet_tokens(text):
    return " ".join(t.translate(LEET) if re.search("[a-z]", t) else t for t in text.split())


def keyword_value(text, lang):
    if lang == "ko":
        toks = text.split()
        conv = [jamo("".join(KEYS.get(c, c) for c in t)) if re.fullmatch("[a-z]+", t) else jamo(t.translate(KO_DIGIT)) for t in toks]
        for i, t in enumerate(conv):
            if any(k in t for k in KO_KEY) and any(VALUE.fullmatch(v) for v in toks[i:i + 4]):
                return True
        return False
    pat = EN_KEY if lang == "en" else ES_KEY
    toks, dec = text.split(), leet_tokens(text).split()
    for i in range(len(toks)):
        for seq in (toks, dec):
            m = pat.match(" " + " ".join(seq[i:]))
            if m and any(VALUE.fullmatch(v) for v in toks[i + len(m.group(0).split()):][:4]):
                return True
    return False


def detect(text, lang):
    t = light(text)
    if DIGITS.search(t) or EMAIL.search(t) or LINK.search(t) or HANDLE.search(t):
        return True
    if lang == "ko" and (KO_ROAD.search(t) or KO_SCHOOL.search(t)):
        return True
    if lang != "ko":
        u = leet_tokens(t)
        if any(r.search(x) for r in (EN_STREET, ES_STREET, EN_SCHOOL, ES_SCHOOL) for x in (t, u)):
            return True
    return keyword_value(t, lang)
