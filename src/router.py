"""Cautious routing logic translating predicted categories into portfolio-demo queues.

Low-confidence predictions or ambiguous close ties are NEVER silently auto-routed;
they are flagged as `Needs Human Review`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from src.categories import (
    CATEGORY_TO_QUEUE,
    NEEDS_REVIEW_CATEGORY,
    NEEDS_REVIEW_QUEUE,
)
from src.classifier import ClassificationPrediction


@dataclass
class RoutingDecision:
    suggested_category: str
    suggested_queue: str
    confidence: float
    margin: float
    needs_human_review: bool
    routing_status: str  # "suggested" or "needs_human_review"
    review_reasons: List[str]


def route_prediction(
    prediction: ClassificationPrediction,
    confidence_threshold: float = 0.36,
    min_margin_threshold: float = 0.06,
) -> RoutingDecision:
    """Apply cautious routing rules to a classifier prediction."""
    reasons: List[str] = []
    needs_review = False

    if prediction.zero_vocab_overlap:
        needs_review = True
        reasons.append("Input had no overlap with training vocabulary; human triage required.")

    if prediction.predicted_category == NEEDS_REVIEW_CATEGORY:
        needs_review = True
        reasons.append("Model classified this case under 'Other or needs review'.")

    if prediction.confidence < confidence_threshold:
        needs_review = True
        reasons.append(
            f"Confidence ({prediction.confidence:.2f}) is below threshold ({confidence_threshold:.2f})."
        )

    if not prediction.zero_vocab_overlap and prediction.margin < min_margin_threshold:
        needs_review = True
        if len(prediction.alternatives) >= 2:
            alt_cat, alt_prob = prediction.alternatives[1]
            reasons.append(
                f"Close tie with '{alt_cat}' ({alt_prob:.2f}); margin {prediction.margin:.2f} < {min_margin_threshold:.2f}."
            )
        else:
            reasons.append(f"Small confidence margin ({prediction.margin:.2f}).")

    if needs_review:
        suggested_queue = NEEDS_REVIEW_QUEUE
        routing_status = "needs_human_review"
    else:
        suggested_queue = CATEGORY_TO_QUEUE.get(prediction.predicted_category, NEEDS_REVIEW_QUEUE)
        routing_status = "suggested"

    return RoutingDecision(
        suggested_category=prediction.predicted_category,
        suggested_queue=suggested_queue,
        confidence=prediction.confidence,
        margin=prediction.margin,
        needs_human_review=needs_review,
        routing_status=routing_status,
        review_reasons=reasons,
    )
