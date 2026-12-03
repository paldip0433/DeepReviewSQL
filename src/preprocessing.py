import re
import html

PAD_IDX = 0
UNK_IDX = 1
MAX_LENGTH = 200

def clean_text(text):

    text = html.unescape(str(text)).lower()

    text = text.replace("’", "'")
    text = text.replace("\\n", " ")

    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"n't\b", " not", text)

    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def tokenize(text):

    return clean_text(text).split()


def encode_text(text, vocab, max_length=MAX_LENGTH):

    tokens = tokenize(text)

    ids = [
        vocab.get(token, UNK_IDX)
        for token in tokens[:max_length]
    ]

    if not ids:
        ids = [UNK_IDX]

    ids += [PAD_IDX] * (max_length - len(ids))

    return ids

