"""End-to-end grievance triage pipeline combining privacy cleanup, classification,
similar-case retrieval, and cautious routing."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

from src.classifier import ClassificationPrediction, GrievanceClassifier
from src.privacy import PrivacyCleanupResult, clean_and_mask_text
from src.retriever import SimilarCaseMatch, SimilarCaseRetriever
from src.router import RoutingDecision, route_prediction


@dataclass
class TriageResult:
    privacy: PrivacyCleanupResult
    classification: ClassificationPrediction
    routing: RoutingDecision
    similar_cases: List[SimilarCaseMatch]
    explanation_summary: str


def load_synthetic_dataset(dataset_path: str | Path = "data/synthetic_grievances.json") -> List[Dict[str, object]]:
    path = Path(dataset_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "cases" in payload:
        return list(payload["cases"])
    if isinstance(payload, list):
        return payload
    raise ValueError(f"Unexpected dataset format in {path}")


class GrievanceTriagePipeline:
    """Orchestrates privacy preprocessing, category prediction, retrieval, and routing."""

    def __init__(
        self,
        classifier: GrievanceClassifier,
        retriever: SimilarCaseRetriever,
        confidence_threshold: float = 0.36,
        min_margin_threshold: float = 0.06,
    ) -> None:
        self.classifier = classifier
        self.retriever = retriever
        self.confidence_threshold = confidence_threshold
        self.min_margin_threshold = min_margin_threshold

    @classmethod
    def from_records(
        cls,
        records: Sequence[Dict[str, object]],
        model_name: str = "tfidf_hybrid_logreg",
        retrieval_method: str = "tfidf",
        confidence_threshold: float = 0.36,
        min_margin_threshold: float = 0.06,
    ) -> "GrievanceTriagePipeline":
        cleaned_texts = [clean_and_mask_text(str(r["grievance_text"])).cleaned_text for r in records]
        labels = [str(r["category"]) for r in records]

        clf = GrievanceClassifier(model_name=model_name)
        clf.fit(cleaned_texts, labels)

        # Clean stored text in retrieval records as well while keeping metadata intact
        cleaned_records = []
        for r, c_text in zip(records, cleaned_texts):
            item = dict(r)
            item["grievance_text"] = c_text
            cleaned_records.append(item)

        retriever = SimilarCaseRetriever(method=retrieval_method)
        retriever.fit(cleaned_records)

        return cls(
            classifier=clf,
            retriever=retriever,
            confidence_threshold=confidence_threshold,
            min_margin_threshold=min_margin_threshold,
        )

    @classmethod
    def from_dataset_file(
        cls,
        dataset_path: str | Path = "data/synthetic_grievances.json",
        model_name: str = "tfidf_hybrid_logreg",
        retrieval_method: str = "tfidf",
        confidence_threshold: float = 0.36,
        min_margin_threshold: float = 0.06,
    ) -> "GrievanceTriagePipeline":
        records = load_synthetic_dataset(dataset_path)
        return cls.from_records(
            records=records,
            model_name=model_name,
            retrieval_method=retrieval_method,
            confidence_threshold=confidence_threshold,
            min_margin_threshold=min_margin_threshold,
        )

    def analyze(
        self,
        raw_grievance_text: str,
        top_k_similar: int = 3,
        confidence_threshold: float | None = None,
        min_margin_threshold: float | None = None,
    ) -> TriageResult:
        privacy_res = clean_and_mask_text(raw_grievance_text, keep_original=True)
        clf_pred = self.classifier.predict_one(privacy_res.cleaned_text)

        conf_th = self.confidence_threshold if confidence_threshold is None else confidence_threshold
        margin_th = self.min_margin_threshold if min_margin_threshold is None else min_margin_threshold
        routing = route_prediction(
            clf_pred,
            confidence_threshold=conf_th,
            min_margin_threshold=margin_th,
        )

        similar = self.retriever.search(privacy_res.cleaned_text, top_k=top_k_similar)
        explanation = self._build_explanation(clf_pred, routing, similar)

        return TriageResult(
            privacy=privacy_res,
            classification=clf_pred,
            routing=routing,
            similar_cases=similar,
            explanation_summary=explanation,
        )

    @staticmethod
    def _build_explanation(
        clf_pred: ClassificationPrediction,
        routing: RoutingDecision,
        similar: List[SimilarCaseMatch],
    ) -> str:
        parts: List[str] = []
        if clf_pred.top_terms:
            terms_str = ", ".join(f"'{t.term}'" for t in clf_pred.top_terms[:4])
            parts.append(
                f"Key input signals for '{clf_pred.predicted_category}': {terms_str}."
            )
        if similar:
            top_sim = similar[0]
            parts.append(
                f"Closest resolved synthetic match is {top_sim.case_id} ({top_sim.category}, similarity {top_sim.similarity_score:.2f})."
            )
        if routing.needs_human_review:
            parts.append("Flagged for human review: " + " ".join(routing.review_reasons))
        else:
            parts.append(
                f"Mapped '{routing.suggested_category}' -> '{routing.suggested_queue}' via portfolio routing table (awaiting reviewer confirmation)."
            )
        return " ".join(parts)
