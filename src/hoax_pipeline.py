from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from importlib.metadata import version

import numpy as np
from Sastrawi.Stemmer.Stemmer import Stemmer
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from sklearn.base import BaseEstimator, TransformerMixin

NEGATIONS = {
    "tidak", "bukan", "belum", "jangan", "tak", "tiada", "tanpa", "kurang"
}
SLANG_MAP = {
    "gak": "tidak", "ga": "tidak", "nggak": "tidak", "enggak": "tidak",
    "tdk": "tidak", "yg": "yang", "dgn": "dengan", "utk": "untuk",
    "krn": "karena", "dr": "dari", "dlm": "dalam", "sbg": "sebagai",
    "sdh": "sudah", "udh": "sudah", "blm": "belum", "bgt": "banget",
    "aja": "saja", "jd": "jadi", "tp": "tapi",
}
TOKEN_RE = re.compile(r"[^\W\d_]+|\d+(?:[.,]\d+)*%?", re.UNICODE)
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
HTML_RE = re.compile(r"<[^>]+>")

class SetDictionary:
    """Set-backed equivalent of Sastrawi ArrayDictionary; avoids linear list lookup."""
    def __init__(self, words):
        self.words = set(words)

    def contains(self, word):
        return word in self.words

_FACTORY = StemmerFactory()
_ROOT_WORDS = _FACTORY.get_words()
_FAST_STEMMER = Stemmer(SetDictionary(_ROOT_WORDS))
_STOPWORDS = set(StopWordRemoverFactory().get_stop_words()) - NEGATIONS
_SASTRAWI_VERSION = version("Sastrawi")

@lru_cache(maxsize=250_000)
def _stem_word(word: str) -> str:
    return _FAST_STEMMER.stem_word(word)

@lru_cache(maxsize=100_000)
def preprocess_text(value: str) -> str:
    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)
    text = HTML_RE.sub(" ", text)

    tokens = [SLANG_MAP.get(token, token) for token in TOKEN_RE.findall(text)]
    output = []
    for token in tokens:
        if not token:
            continue
        if token in _STOPWORDS and token not in NEGATIONS:
            continue
        if token.isalpha():
            if len(token) == 1 and token not in NEGATIONS:
                continue
            token = token if token in NEGATIONS else _stem_word(token)
        # Numeric tokens are retained verbatim and never passed through Sastrawi.
        output.append(token)
    return " ".join(output)

class SastrawiPreprocessor(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray([preprocess_text(str(value)) for value in X], dtype=object)

def preprocessing_metadata():
    return {
        "sastrawi_version": _SASTRAWI_VERSION,
        "stemming_mode": "Sastrawi Stemmer with set-backed dictionary and cached word stems",
        "root_dictionary_words": len(_ROOT_WORDS),
        "negations_protected": sorted(NEGATIONS),
        "numeric_tokens_preserved": True,
        "normalization_entries": len(SLANG_MAP),
    }
