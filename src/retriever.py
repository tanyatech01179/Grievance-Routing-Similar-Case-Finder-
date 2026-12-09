"""Similar-case retrieval over synthetic resolved grievance cases.

Strictly indexes ONLY training examples marked `status == "resolved"` so test
cases or unresolved items never leak into the retrieval index during evaluation.
Supports both TF-IDF cosine similarity and dense LSA semantic cosine similarity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Set

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import Normalizer


@dataclass
class SimilarCaseMatch:
    case_id: str
    similarity_score: float
    category: str
    demo_queue: str
    grievance_text: str
    resolution_summary: str
    status: str
    is_synthetic: bool
    scenario_group: str
    matching_terms: List[str]


def _extract_overlap_terms(query: str, doc: str, max_terms: int = 5) -> List[str]:
    q_tokens = {
        w.strip(".,!?;:\"'()[]{}")
        for w in query.lower().split()
        if len(w.strip(".,!?;:\"'()[]{}")) > 2
    }
    d_tokens = {
        w.strip(".,!?;:\"'()[]{}")
        for w in doc.lower().split()
        if len(w.strip(".,!?;:\"'()[]{}")) > 2
    }
    overlap = [t for t in sorted(q_tokens & d_tokens) if t not in ENGLISH_STOP_WORDS]
    return overlap[:max_terms]


class SimilarCaseRetriever:
    """Retrieves top-k resolved synthetic cases by cosine similarity."""

    def __init__(self, method: str = "tfidf", n_components: int = 120, random_state: int = 42) -> None:
        if method not in {"tfidf", "lsa_dense"}:
            raise ValueError(f"Unsupported retrieval method: {method}")
        self.method = method
        self.n_components = n_components
        self.random_state = random_state

        self._vectorizer = FeatureUnion(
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
            transformer_weights={"word": 1.0, "char": 0.6},
        )
        self._svd: TruncatedSVD | None = None
        self._norm = Normalizer(copy=False)
        self._records: List[Dict[str, object]] = []
        self._index_matrix: np.ndarray | None = None

    @property
    def indexed_count(self) -> int:
        return len(self._records)

    @property
    def indexed_case_ids(self) -> Set[str]:
        return {str(r["case_id"]) for r in self._records}

    def fit(self, records: Sequence[Dict[str, object]]) -> "SimilarCaseRetriever":
        """Build search index strictly from records with status == 'resolved'."""
        resolved = [dict(r) for r in records if str(r.get("status", "")).lower() == "resolved"]
        if not resolved:
            raise ValueError("Cannot build retrieval index: no records with status == 'resolved'.")

        self._records = resolved
        texts = [str(r["grievance_text"]) for r in self._records]
        tfidf_mat = self._vectorizer.fit_transform(texts)

        if self.method == "tfidf":
            self._index_matrix = tfidf_mat
        else:
            max_dim = min(self.n_components, max(2, tfidf_mat.shape[0] - 1), tfidf_mat.shape[1] - 1)
            self._svd = TruncatedSVD(n_components=max_dim, random_state=self.random_state)
            dense = self._svd.fit_transform(tfidf_mat)
            self._index_matrix = self._norm.fit_transform(dense)

        return self

    def search(self, query_text: str, top_k: int = 3) -> List[SimilarCaseMatch]:
        if self._index_matrix is None or not self._records:
            raise RuntimeError("Retriever has not been fitted.")

        cleaned = (query_text or "").strip()
        if not cleaned:
            return []

        q_tfidf = self._vectorizer.transform([cleaned])
        if q_tfidf.nnz == 0:
            return []

        if self.method == "tfidf":
            q_vec = q_tfidf
        else:
            assert self._svd is not None
            q_dense = self._svd.transform(q_tfidf)
            q_vec = self._norm.transform(q_dense)

        sims = cosine_similarity(q_vec, self._index_matrix)[0]
        top_indices = np.argsort(sims)[::-1][:top_k]

        matches: List[SimilarCaseMatch] = []
        for idx in top_indices:
            rec = self._records[int(idx)]
            score = float(np.clip(sims[int(idx)], 0.0, 1.0))
            if score <= 0.0:
                continue
            doc_text = str(rec["grievance_text"])
            matches.append(
                SimilarCaseMatch(
                    case_id=str(rec["case_id"]),
                    similarity_score=round(score, 4),
                    category=str(rec["category"]),
                    demo_queue=str(rec["demo_queue"]),
                    grievance_text=doc_text,
                    resolution_summary=str(rec["resolution_summary"]),
                    status=str(rec["status"]),
                    is_synthetic=bool(rec.get("is_synthetic", True)),
                    scenario_group=str(rec.get("scenario_group", "")),
                    matching_terms=_extract_overlap_terms(cleaned, doc_text),
                )
            )
        return matches
