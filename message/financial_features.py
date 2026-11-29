"""Normalize compact financial fields while preserving the message's requested action."""

import re
import unicodedata

from message.features import canonicalize, vectorizer


def financial_canonicalize(text):
    # Protect destinations before expanding field labels. Destinations are not fetched.
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"https?://\S+|www\.\S+", " urltoken ", text, flags=re.I)
    text = re.sub(
        r"\b(?:[a-z0-9][a-z0-9-]*\.)+"
        r"(?:com|net|org|info|biz|me|io|co|uk|us|cc|top|xyz|online|site|click|club|link|live)"
        r"\b(?:/[^\s]*)?",
        " urltoken ",
        text,
        flags=re.I,
    )
    text = re.sub(r"[\w.+-]+@[\w.-]+", " emailtoken ", text)
    text = re.sub(r"(?<=\d)(?=[A-Za-z])", " ", text)
    text = re.sub(
        r"(?i)(?<!\s)(?=(?:amt|drdesc|crdesc|avail\s*bal|bal|ref|desc|dt|br)\s*:)", " ", text
    )
    replacements = [
        (r"\bacct\b|\ba/c\b", " account "),
        (r"\bamt\b", " amount "),
        (r"\bdrdesc\b", " debit description "),
        (r"\bcrdesc\b", " credit description "),
        (r"\bavail\s*bal\b", " available balance "),
        (r"\b(?:txn|txnid)\b", " transaction "),
        (r"\bbal\b", " balance "),
        (r"\bdesc\b", " description "),
        (r"\b(?:ngn|ghs|kes|usd|pkr|gbp|eur)\s*(?=\d)", " currency "),
    ]
    if re.search(r"(?i)\b(?:acct|amt|drdesc|crdesc|avail\s*bal)\s*:", text):
        replacements += [
            (r"\bdr\b", " debit "),
            (r"\bcr\b", " credit "),
            (r"\bdt\b", " date "),
            (r"\bbr\b", " branch "),
        ]
    for pattern, replacement in replacements:
        text = re.sub(pattern, replacement, text, flags=re.I)
    return canonicalize(text)


def financial_contact(text):
    return re.sub(
        r"\b(?:urltoken|phonetoken|emailtoken)\b", "contacttoken", financial_canonicalize(text)
    )


def financial_vectorizer():
    features = vectorizer("word_char")
    for _, transformer in features.transformer_list:
        transformer.set_params(preprocessor=financial_canonicalize)
    return features
