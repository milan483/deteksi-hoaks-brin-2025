from __future__ import annotations

import re
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


CUE_GROUPS = (
    "domains",
    "publishers",
    "fact_check",
    "hoax_terms",
    "editorial_metadata",
)
MIN_PUBLISHER_DOCUMENTS = 2

# This fixed candidate list is based on the most frequent publisher/platform
# domains observed in the training split. A candidate is activated separately
# inside each estimator fit only when it occurs in at least two fit documents.
PUBLISHER_ALIASES = {
    "kompas": ("kompas",),
    "cnnindonesia": ("cnnindonesia", "cnn indonesia"),
    "liputan6": ("liputan6", "liputan 6"),
    "detik": ("detik",),
    "tribunnews": ("tribunnews", "tribun news"),
    "kumparan": ("kumparan",),
    "merdeka": ("merdeka",),
    "suara": ("suara",),
    "tirto": ("tirto",),
    "republika": ("republika",),
    "antaranews": ("antaranews", "antara news"),
    "medcom": ("medcom",),
    "tempo": ("tempo",),
    "turnbackhoax": ("turnbackhoax", "turn back hoax"),
    "facebook": ("facebook",),
    "instagram": ("instagram",),
    "youtube": ("youtube",),
    "twitter": ("twitter",),
    "afp": ("afp",),
    "seword": ("seword",),
    "okezone": ("okezone",),
    "viva": ("viva",),
    "sindonews": ("sindonews", "sindo news"),
    "cnbcindonesia": ("cnbcindonesia", "cnbc indonesia"),
    "tvonenews": ("tvonenews", "tv one news", "tvone"),
    "beritasatu": ("beritasatu", "berita satu"),
    "kompasiana": ("kompasiana",),
    "telegram": ("telegram",),
    "tiktok": ("tiktok",),
    "whatsapp": ("whatsapp",),
}

DOMAIN_RE = re.compile(
    r"(?i)(?<![\w@.])(?:https?://)?(?:www\.)?"
    r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,}"
    r"(?::\d+)?(?:[/?#][^\s<>()]*)?(?![\w-])(?![\w.+-]*@)"
)
EMAIL_RE = re.compile(
    r"(?i)\b[\w.+-]+@(?:[\w-]+\.)+[a-z]{2,}\b"
)
FACT_CHECK_RE = re.compile(
    r"(?i)\b(?:"
    r"berdasarkan\s+hasil\s+penelusuran|"
    r"berdasarkan\s+penelusuran|"
    r"hasil\s+penelusuran|"
    r"penelusuran\s+menunjukkan|"
    r"tim\s+cek\s+fakta|"
    r"cek\s+fakta|"
    r"pemeriksaan\s+fakta|"
    r"fact[\s-]?check(?:ing)?"
    r")\b"
)
HOAX_TERMS_RE = re.compile(r"(?i)\b(?:hoaks?|hoax)\b")
EDITORIAL_MARKER_RE = re.compile(
    r"(?i)\b(?:referensi|sumber|editor|penulis)\s*:"
)
MULTI_LABEL_SUFFIXES = {
    "co.id", "go.id", "ac.id", "or.id", "sch.id", "web.id",
    "com.au", "co.uk",
}


def _as_texts(values):
    if isinstance(values, str):
        values = [values]
    return ["" if value is None else str(value) for value in values]


def _sub_preserving_emails(pattern, text, replacement=" "):
    """Apply a cue substitution outside common email-address spans."""
    pieces = []
    cursor = 0
    for match in EMAIL_RE.finditer(text):
        pieces.append(pattern.sub(replacement, text[cursor:match.start()]))
        pieces.append(match.group(0))
        cursor = match.end()
    pieces.append(pattern.sub(replacement, text[cursor:]))
    return "".join(pieces)


def _alias_pattern(aliases):
    alternatives = []
    for alias in sorted(set(aliases), key=len, reverse=True):
        alternatives.append(r"\s+".join(re.escape(part) for part in alias.split()))
    if not alternatives:
        return None
    return re.compile(r"(?i)(?<![\w-])(?:" + "|".join(alternatives) + r")(?![\w-])")


def _domain_host(value: str) -> str:
    host = re.sub(r"(?i)^https?://", "", value)
    host = re.split(r"[/?:#]", host, maxsplit=1)[0].casefold().rstrip(".")
    if host.startswith("www."):
        host = host[4:]
    return host


def _domain_brand(value: str):
    parts = _domain_host(value).split(".")
    if len(parts) < 2:
        return None
    suffix = ".".join(parts[-2:])
    if suffix in MULTI_LABEL_SUFFIXES:
        return parts[-3] if len(parts) >= 3 else None
    return parts[-2]


class CueAblationTransformer(BaseEstimator, TransformerMixin):
    """Remove selected lexical shortcut cues before Indonesian preprocessing.

    The candidate publisher-alias universe is fixed. The subset activated for
    removal is selected only from documents passed to ``fit``. In cross-validation,
    each fold therefore learns its active subset from that fold's training partition.
    The candidate universe itself was curated from the full training split, so
    publisher-related CV estimates are exploratory rather than fully nested.
    """

    def __init__(self, groups=()):
        self.groups = groups

    def fit(self, X, y=None):
        requested = (self.groups,) if isinstance(self.groups, str) else tuple(self.groups)
        unknown = set(requested) - set(CUE_GROUPS)
        if unknown:
            raise ValueError(f"Unknown cue groups: {sorted(unknown)}")

        self.groups_ = tuple(dict.fromkeys(requested))
        self.active_publishers_ = ()
        self.active_aliases_ = ()
        self._publisher_pattern_ = None

        if "publishers" in self.groups_:
            documents = _as_texts(X)
            active = []
            for publisher, aliases in PUBLISHER_ALIASES.items():
                pattern = _alias_pattern(aliases)
                document_count = sum(bool(pattern.search(text)) for text in documents)
                if document_count >= MIN_PUBLISHER_DOCUMENTS:
                    active.append(publisher)
            self.active_publishers_ = tuple(sorted(active))
            aliases = [
                alias
                for publisher in self.active_publishers_
                for alias in PUBLISHER_ALIASES[publisher]
            ]
            self.active_aliases_ = tuple(sorted(set(aliases), key=len, reverse=True))
            self._publisher_pattern_ = _alias_pattern(self.active_aliases_)

        return self

    def _replace_known_publisher_domain(self, match):
        return " " if _domain_brand(match.group(0)) in self.active_publishers_ else match.group(0)

    @staticmethod
    def _editorial_cut_position(text: str):
        if not text:
            return None
        threshold = int(len(text) * 0.60)
        positions = [
            match.start()
            for match in EDITORIAL_MARKER_RE.finditer(text)
            if match.start() >= threshold
        ]
        return min(positions) if positions else None

    @staticmethod
    def _remove_trailing_editorial_metadata(text: str) -> str:
        cut_position = CueAblationTransformer._editorial_cut_position(text)
        return text[:cut_position].rstrip() if cut_position is not None else text

    def transform(self, X):
        if not hasattr(self, "groups_"):
            raise RuntimeError("CueAblationTransformer must be fitted before transform")

        transformed = []
        for original in _as_texts(X):
            text = original
            # Apply the position-sensitive tail rule against the original text
            # length so other ablations cannot shift its 60% boundary.
            if "editorial_metadata" in self.groups_:
                text = self._remove_trailing_editorial_metadata(text)
            if "domains" in self.groups_:
                text = _sub_preserving_emails(DOMAIN_RE, text)
            if "publishers" in self.groups_:
                text = _sub_preserving_emails(DOMAIN_RE, text, self._replace_known_publisher_domain)
                if self._publisher_pattern_ is not None:
                    text = _sub_preserving_emails(self._publisher_pattern_, text)
            if "fact_check" in self.groups_:
                text = _sub_preserving_emails(FACT_CHECK_RE, text)
            if "hoax_terms" in self.groups_:
                text = _sub_preserving_emails(HOAX_TERMS_RE, text)
            if self.groups_:
                text = re.sub(r"\s+", " ", text).strip()
            transformed.append(text)

        return np.asarray(transformed, dtype=object)
