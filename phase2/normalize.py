import re
import unicodedata

CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
JUNG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
JONG = ["", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ",
        "ㅁ", "ㅂ", "ㅄ", "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ"]
SPLIT = {"ㅘ": "ㅗㅏ", "ㅙ": "ㅗㅐ", "ㅚ": "ㅗㅣ", "ㅝ": "ㅜㅓ", "ㅞ": "ㅜㅔ", "ㅟ": "ㅜㅣ", "ㅢ": "ㅡㅣ",
         "ㄳ": "ㄱㅅ", "ㄵ": "ㄴㅈ", "ㄶ": "ㄴㅎ", "ㄺ": "ㄹㄱ", "ㄻ": "ㄹㅁ", "ㄼ": "ㄹㅂ", "ㄽ": "ㄹㅅ",
         "ㄾ": "ㄹㅌ", "ㄿ": "ㄹㅍ", "ㅀ": "ㄹㅎ", "ㅄ": "ㅂㅅ",
         "ㄲ": "ㄱ", "ㄸ": "ㄷ", "ㅃ": "ㅂ", "ㅆ": "ㅅ", "ㅉ": "ㅈ"}
KEYS = dict(zip("rsefaqtdwczxvgkoijpuhynbml", "ㄱㄴㄷㄹㅁㅂㅅㅇㅈㅊㅋㅌㅍㅎㅏㅐㅑㅓㅔㅕㅗㅛㅜㅠㅡㅣ"))
HOMO = str.maketrans("аеосрхіуАЕОСРХІУ", "aeocpxiyAEOCPXIY")
LEET = str.maketrans({"4": "a", "3": "e", "1": "i", "0": "o", "$": "s", "5": "s", "7": "t", "@": "a"})
KO_DIGIT = str.maketrans({"1": "ㅣ", "0": "ㅇ"})


def jamo(text):
    out = []
    for c in text:
        if "가" <= c <= "힣":
            i = ord(c) - 0xAC00
            c = CHO[i // 588] + JUNG[(i % 588) // 28] + JONG[i % 28]
        out.append("".join(SPLIT.get(j, j) for j in c))
    return "".join(out)


def choseong(text):
    if not re.fullmatch("[가-힣]{2,3}", text):
        return None
    return "".join(SPLIT.get(CHO[(ord(c) - 0xAC00) // 588], CHO[(ord(c) - 0xAC00) // 588]) for c in text)


def normalize(text, lang, full=True):
    t = text.strip().lower()
    if not full:
        return t
    t = "".join(c if "ㄱ" <= c <= "ㅣ" else unicodedata.normalize("NFKC", c) for c in t)
    t = t.translate(HOMO).lower()
    if lang == "ko":
        if re.fullmatch("[a-z ]+", t):
            t = "".join(KEYS.get(c, c) for c in t)
        t = t.translate(KO_DIGIT)
        t = re.sub("[^a-z0-9가-힣ㄱ-ㅣ]", "", t)
        t = jamo(t)
    else:
        t = "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn")
        t = re.sub("[^a-z0-9*$@]", "", t).translate(LEET)
    return re.sub(r"(.)\1{2,}", r"\1\1", t)
