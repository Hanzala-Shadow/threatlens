"""Classify message wording without destination or numeric-presence shortcuts."""

import re
import unicodedata

from message.financial_features import financial_canonicalize, financial_vectorizer
from message.semantic import SemanticFeatures


def contact_independent_text(text):
    # Remove complete email addresses before legacy domain normalization can split them.
    text = re.sub(r"[\w.+-]+@[\w.-]+", " ", unicodedata.normalize("NFKC", text))
    value = financial_canonicalize(text)
    value = re.sub(r"\b(?:urltoken|phonetoken|emailtoken|numbertoken)\b", " ", value)
    return " ".join(value.split())


def intent_vectorizer():
    features = financial_vectorizer()
    for _, transformer in features.transformer_list:
        transformer.set_params(preprocessor=contact_independent_text)
    return features


class IntentSemanticFeatures(SemanticFeatures):
    encoder_text = staticmethod(contact_independent_text)

    def fit(self, texts, y=None):
        self.lexical_ = intent_vectorizer().fit(texts)
        return self

    def embeddings(self, texts):
        return super().embeddings([self.encoder_text(text) for text in texts])
