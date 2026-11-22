"""Text features shared by training and offline inference."""

import re
import unicodedata

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion


def canonicalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"<\s*url\s*>|https?://\S+|www\.\S+", " urltoken ", text)
    text = re.sub(r"<\s*email(?:_address)?\s*>|[\w.+-]+@[\w.-]+", " emailtoken ", text)
    text = re.sub(
        r"\b(?:[a-z0-9][a-z0-9-]*\.)+"
        r"(?:com|net|org|info|biz|me|io|co|uk|us|cc|top|xyz|online|site|click|club|link|live)"
        r"\b(?:/[^\s]*)?",
        " urltoken ",
        text,
    )
    text = re.sub(r"<\s*phone(?:_number)?\s*>|\+?\b\d[\d ().-]{5,}\d\b", " phonetoken ", text)
    # Corpus annotation tags must not become phishing features.
    text = re.sub(r"<\s*[a-z_]+\s*>", " ", text)
    text = re.sub(r"\b\d+(?:[.,]\d+)*\b", " numbertoken ", text)
    return " ".join(text.split())


def contact_canonicalize(text):
    """Share destination context across web, telephone, and email contact methods."""
    return re.sub(r"\b(?:urltoken|phonetoken|emailtoken)\b", "contacttoken", canonicalize(text))


def vectorizer(kind):
    preprocessor = contact_canonicalize if kind == "word_char_contact" else canonicalize
    word = TfidfVectorizer(
        preprocessor=preprocessor,
        lowercase=False,
        analyzer="word",
        ngram_range=(1, 2),
        max_features=100_000,
        min_df=2,
        sublinear_tf=True,
    )
    if kind == "word":
        return word
    if kind not in {"word_char", "word_char_contact"}:
        raise ValueError("Unknown feature configuration")
    return FeatureUnion(
        [
            ("word", word),
            (
                "character",
                TfidfVectorizer(
                    preprocessor=preprocessor,
                    lowercase=False,
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=100_000,
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
        ]
    )
