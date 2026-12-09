"""Inspectable text classifiers for veteran grievance category suggestion.

Implements:
- Word TF-IDF + Logistic Regression (pure word baseline)
- Hybrid Word+Char TF-IDF + Logistic Regression (spelling-resilient default)
- Hybrid Word+Char TF-IDF + Calibrated LinearSVC (Linear SVM comparison)
- Dense Semantic LSA (TruncatedSVD) + Logistic Regression (embedding comparison)

Also extracts per-prediction contributing terms so reviewers can inspect why
a category was suggested.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import Normalizer
from sklearn.svm import LinearSVC

from src.categories import CATEGORY_NAMES, NEEDS_REVIEW_CATEGORY


@dataclass
class TermContribution:
    term: str
    weight: float


@dataclass
class ClassificationPrediction:
    predicted_category: str
    confidence: float
    margin: float
    alternatives: List[Tuple[str, float]]
    top_terms: List[TermContribution]
    zero_vocab_overlap: bool = False


def build_classifier_pipeline(model_name: str = "tfidf_hybrid_logreg", random_state: int = 42) -> Pipeline:
    """Create one of the supported sklearn classification pipelines."""
    if model_name == "tfidf_word_logreg":
        vec = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
            stop_words="english",
        )
        clf = LogisticRegression(
            C=6.0,
            max_iter=2000,
            class_weight="balanced",
            random_state=random_state,
        )
        return Pipeline([("features", vec), ("clf", clf)])

    if model_name == "tfidf_hybrid_logreg":
        union = FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        min_df=1,
                        sublinear_tf=True,
                        stop_words="english",
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        min_df=2,
                        sublinear_tf=True,
                    ),
                ),
            ],
            transformer_weights={"word": 1.0, "char": 0.65},
        )
        clf = LogisticRegression(
            C=6.0,
            max_iter=2000,
            class_weight="balanced",
            random_state=random_state,
        )
        return Pipeline([("features", union), ("clf", clf)])

    if model_name == "tfidf_linear_svc":
        union = FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        min_df=1,
                        sublinear_tf=True,
                        stop_words="english",
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        min_df=2,
                        sublinear_tf=True,
                    ),
                ),
            ],
            transformer_weights={"word": 1.0, "char": 0.65},
        )
        base_svc = LinearSVC(C=1.2, class_weight="balanced", random_state=random_state)
        clf = CalibratedClassifierCV(base_svc, cv=3, method="sigmoid")
        return Pipeline([("features", union), ("clf", clf)])

    if model_name == "lsa_dense_logreg":
        union = FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        min_df=1,
                        sublinear_tf=True,
                        stop_words="english",
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        min_df=2,
                        sublinear_tf=True,
                    ),
                ),
            ],
            transformer_weights={"word": 1.0, "char": 0.65},
        )
        svd = TruncatedSVD(n_components=120, random_state=random_state)
        norm = Normalizer(copy=False)
        clf = LogisticRegression(
            C=4.0,
            max_iter=2000,
            class_weight="balanced",
            random_state=random_state,
        )
        return Pipeline([("features", union), ("svd", svd), ("norm", norm), ("clf", clf)])

    raise ValueError(f"Unknown model_name: {model_name}")


class GrievanceClassifier:
    """Wrapper around a trained sklearn text pipeline with explainability."""

    def __init__(self, model_name: str = "tfidf_hybrid_logreg", random_state: int = 42) -> None:
        self.model_name = model_name
        self.random_state = random_state
        self.pipeline: Pipeline = build_classifier_pipeline(model_name, random_state=random_state)
        self.classes_: List[str] = []

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "GrievanceClassifier":
        self.pipeline.fit(list(texts), list(labels))
        self.classes_ = list(self.pipeline.named_steps["clf"].classes_)
        return self

    def predict_batch(self, texts: Sequence[str]) -> List[str]:
        return [self.predict_one(t).predicted_category for t in texts]

    def predict_proba_matrix(self, texts: Sequence[str]) -> np.ndarray:
        return self.pipeline.predict_proba(list(texts))

    def predict_one(self, text: str, top_k_alternatives: int = 3, top_n_terms: int = 6) -> ClassificationPrediction:
        cleaned = (text or "").strip()
        if len(cleaned) < 3:
            fallback_alts = [(NEEDS_REVIEW_CATEGORY, 1.0)]
            return ClassificationPrediction(
                predicted_category=NEEDS_REVIEW_CATEGORY,
                confidence=0.0,
                margin=0.0,
                alternatives=fallback_alts,
                top_terms=[],
                zero_vocab_overlap=True,
            )

        feat_step = self.pipeline.named_steps["features"]
        vec_matrix = feat_step.transform([cleaned])
        zero_overlap = vec_matrix.nnz == 0

        if zero_overlap:
            uniform = 1.0 / max(len(self.classes_), 1)
            alts = [(c, uniform) for c in self.classes_[:top_k_alternatives]]
            return ClassificationPrediction(
                predicted_category=NEEDS_REVIEW_CATEGORY,
                confidence=0.0,
                margin=0.0,
                alternatives=alts,
                top_terms=[],
                zero_vocab_overlap=True,
            )

        probs = self.pipeline.predict_proba([cleaned])[0]
        order = np.argsort(probs)[::-1]
        best_idx = int(order[0])
        second_prob = float(probs[order[1]]) if len(order) > 1 else 0.0
        best_prob = float(probs[best_idx])
        best_cat = self.classes_[best_idx]
        margin = best_prob - second_prob

        alternatives = [
            (self.classes_[int(i)], round(float(probs[int(i)]), 4))
            for i in order[:top_k_alternatives]
        ]

        top_terms = self._explain_instance(vec_matrix, best_idx, top_n=top_n_terms)

        return ClassificationPrediction(
            predicted_category=best_cat,
            confidence=round(best_prob, 4),
            margin=round(margin, 4),
            alternatives=alternatives,
            top_terms=top_terms,
            zero_vocab_overlap=False,
        )

    def _explain_instance(self, vec_matrix, class_idx: int, top_n: int = 6) -> List[TermContribution]:
        """Compute top positive contributing terms for linear models on TF-IDF features."""
        clf = self.pipeline.named_steps["clf"]
        feat_step = self.pipeline.named_steps["features"]

        # Only linear TF-IDF models expose direct feature coefficients
        if not hasattr(clf, "coef_") or "svd" in self.pipeline.named_steps:
            return []

        coefs = clf.coef_[class_idx]
        row = vec_matrix.tocoo()
        feature_names = feat_step.get_feature_names_out()

        word_terms: List[TermContribution] = []
        char_terms: List[TermContribution] = []

        for col_idx, val in zip(row.col, row.data):
            contrib = float(val * coefs[col_idx])
            if contrib <= 0:
                continue
            raw_name = str(feature_names[col_idx])
            if raw_name.startswith("word__"):
                word_terms.append(TermContribution(term=raw_name[6:], weight=round(contrib, 4)))
            elif raw_name.startswith("char__"):
                char_terms.append(TermContribution(term=raw_name[6:].strip(), weight=round(contrib, 4)))
            else:
                word_terms.append(TermContribution(term=raw_name, weight=round(contrib, 4)))

        word_terms.sort(key=lambda t: t.weight, reverse=True)
        if len(word_terms) >= 2:
            return word_terms[:top_n]

        # If input had heavy typos and few exact word hits, include top char subwords
        char_terms.sort(key=lambda t: t.weight, reverse=True)
        seen = {t.term for t in word_terms}
        combined = list(word_terms)
        for ct in char_terms:
            if ct.term and ct.term not in seen:
                combined.append(TermContribution(term=f"~{ct.term}", weight=ct.weight))
                seen.add(ct.term)
            if len(combined) >= top_n:
                break
        return combined[:top_n]

    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> "GrievanceClassifier":
        return joblib.load(path)
