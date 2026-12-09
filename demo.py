"""Reproducible CLI demonstration of the Grievance Routing & Similar-Case Finder prototype.

Runs privacy cleanup, category suggestion, cautious routing, and similar-case
retrieval on the prompt's benchmark example plus a PII-embedded and ambiguous example.
"""

from __future__ import annotations

from src.pipeline import GrievanceTriagePipeline


DEMO_INPUTS = [
    (
        "Benchmark Example (Family Pension)",
        "My family pension payment has not arrived for the last two months. I submitted the required documents.",
    ),
    (
        "Privacy-Aware Cleanup Demo (Synthetic PII)",
        "My name is Rajesh Kumar, phone 9876543210, PPO No 123456789012, email test.user@example.com. Family pension stopped.",
    ),
    (
        "Cautious Routing Demo (Out-of-Scope / Ambiguous)",
        "My broadband internet router has been blinking red since morning and technician has not visited.",
    ),
]


def main() -> None:
    print("=" * 78)
    print("PORTFOLIO PROTOTYPE — 100% SYNTHETIC DATA — NOT AN OFFICIAL GOVERNMENT SYSTEM")
    print("=" * 78)

    pipeline = GrievanceTriagePipeline.from_dataset_file("data/synthetic_grievances.json")
    print(f"Loaded pipeline with {pipeline.retriever.indexed_count} synthetic resolved cases.\n")

    for title, text in DEMO_INPUTS:
        result = pipeline.analyze(text, top_k_similar=3)
        print(f"--- {title} ---")
        print(f"Raw input     : {text}")
        print(f"Cleaned/masked: {result.privacy.cleaned_text}")
        if result.privacy.redactions:
            reds = ", ".join(f"{r.pattern_type}({r.count})" for r in result.privacy.redactions)
            print(f"Redactions    : {reds}")
        print(f"Category      : {result.routing.suggested_category}")
        print(f"Demo Queue    : {result.routing.suggested_queue}")
        print(f"Confidence    : {result.routing.confidence:.2f} (margin: {result.routing.margin:.2f})")
        print(f"Needs Review? : {result.routing.needs_human_review}")
        if result.routing.review_reasons:
            print(f"Review Reason : {' '.join(result.routing.review_reasons)}")
        print(f"Why           : {result.explanation_summary}")
        print("Similar synthetic resolved cases:")
        for m in result.similar_cases:
            print(f"  - [{m.case_id}] sim={m.similarity_score:.2f} | {m.category} | {m.resolution_summary}")
        print()


if __name__ == "__main__":
    main()
