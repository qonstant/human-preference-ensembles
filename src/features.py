"""Deterministic structural features and fold-local TF-IDF similarity."""
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .contracts import FIELDS


def counts(text):
    fences = text.count("```")
    return {
        "chars": len(text), "words": len(text.split()), "lines": len(text.splitlines()),
        "headers": len(re.findall(r"^\s*#{1,6}\s", text, re.M)), "fences": fences,
        "unclosed_fence": fences % 2, "bullets": len(re.findall(r"^\s*[-*+]\s", text, re.M)),
        "numbered": len(re.findall(r"^\s*\d+[.)]\s", text, re.M)),
        "refusal": int(bool(re.search(r"\bas an ai\b|\bi cannot\b|\bi'm sorry\b", text, re.I))),
    }


def extract_pair_features(df):
    rows = []
    for row in df.to_dict("records"):
        a, b = counts(row["response_a"]), counts(row["response_b"])
        features = {}
        for key in a:
            features.update({f"a_{key}": a[key], f"b_{key}": b[key],
                             f"diff_{key}": a[key] - b[key], f"ratio_{key}": (a[key] + 1) / (b[key] + 1)})
        features["prompt_chars"] = len(row["prompt"])
        features["prompt_words"] = len(row["prompt"].split())
        rows.append(features)
    return pd.DataFrame(rows, index=df.index, dtype=float)


class PairFeatures:
    def fit(self, df):
        self.tfidf = TfidfVectorizer(max_features=50000, min_df=1, sublinear_tf=True,
                                     token_pattern=r"(?u)\b\w+\b")
        # Every training-side text is eligible; validation vocabulary is never read.
        texts = [t for c in FIELDS for t in df[c]]
        self.tfidf.fit(texts + ["emptyvocabularyfallback"])
        self.columns = list(self.transform(df.iloc[:1]).columns)
        return self

    def transform(self, df):
        result = extract_pair_features(df)
        p, a, b = [self.tfidf.transform(df[c]) for c in FIELDS]
        result["prompt_cos_a"] = np.asarray(p.multiply(a).sum(axis=1)).ravel()
        result["prompt_cos_b"] = np.asarray(p.multiply(b).sum(axis=1)).ravel()
        result["prompt_cos_diff"] = result.prompt_cos_a - result.prompt_cos_b
        return result
