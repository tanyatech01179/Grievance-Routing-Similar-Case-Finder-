"""Automated tests for privacy cleanup, dataset integrity, grouped evaluation,
retrieval leakage prevention, cautious routing, and SQLite review persistence."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold

from src.build_dataset import build_synthetic_cases
from src.categories import (
    CATEGORY_NAMES,
    CATEGORY_TO_QUEUE,
    NEEDS_REVIEW_CATEGORY,
    NEEDS_REVIEW_QUEUE,
)
from src.classifier import ClassificationPrediction
from src.evaluate import evaluate_human_labeled_retrieval
from src.pipeline import GrievanceTriagePipeline, load_synthetic_dataset
from src.privacy import clean_and_mask_text
from src.retriever import SimilarCaseRetriever
from src.router import route_prediction
from src.storage import ReviewStorage


class TestSyntheticDataset(unittest.TestCase):
    def test_all_cases_marked_synthetic_and_valid_categories(self) -> None:
        cases = build_synthetic_cases()
        self.assertGreaterEqual(len(cases), 200)
        for c in cases:
            self.assertTrue(c.is_synthetic)
            self.assertIn(c.category, CATEGORY_NAMES)
            self.assertEqual(c.demo_queue, CATEGORY_TO_QUEUE[c.category])
            self.assertTrue(c.scenario_group)

    def test_grouped_split_prevents_scenario_leakage(self) -> None:
        records = load_synthetic_dataset("data/synthetic_grievances.json")
        texts = [str(r["grievance_text"]) for r in records]
        labels = [str(r["category"]) for r in records]
        groups = [str(r["scenario_group"]) for r in records]

        splitter = StratifiedGroupKFold(n_splits=5)
        for tr_idx, te_idx in splitter.split(texts, labels, groups):
            tr_groups = {groups[i] for i in tr_idx}
            te_groups = {groups[i] for i in te_idx}
            self.assertEqual(set(), tr_groups & te_groups)


class TestPrivacyCleanup(unittest.TestCase):
    def test_masks_email_phone_ppo_and_name(self) -> None:
        raw = (
            "My name is Rajesh Kumar, phone 9876543210, "
            "PPO No: 123456789012, email test.user@example.com.\n"
            "My   family pension stopped [CASE-999]."
        )
        res = clean_and_mask_text(raw)
        self.assertNotIn("Rajesh Kumar", res.cleaned_text)
        self.assertNotIn("9876543210", res.cleaned_text)
        self.assertNotIn("123456789012", res.cleaned_text)
        self.assertNotIn("test.user@example.com", res.cleaned_text)
        self.assertNotIn("CASE-999", res.cleaned_text)
        self.assertIn("[NAME_REDACTED]", res.cleaned_text)
        self.assertIn("[PHONE_REDACTED]", res.cleaned_text)
        self.assertIn("[ID_REDACTED]", res.cleaned_text)
        self.assertIn("[EMAIL_REDACTED]", res.cleaned_text)
        self.assertIn("[SAMPLE_ID_REMOVED]", res.cleaned_text)
        self.assertGreaterEqual(res.total_redactions, 5)

    def test_does_not_mask_ordinary_lowercase_phrase(self) -> None:
        raw = "My name is missing in the PPO document."
        res = clean_and_mask_text(raw)
        self.assertEqual(raw, res.cleaned_text)
        self.assertEqual(0, res.total_redactions)


class TestRetrieverAndRouter(unittest.TestCase):
    def test_retriever_indexes_only_resolved_cases(self) -> None:
        records = load_synthetic_dataset("data/synthetic_grievances.json")
        pending_ids = {str(r["case_id"]) for r in records if r["status"] != "resolved"}
        self.assertGreater(len(pending_ids), 0)

        retriever = SimilarCaseRetriever(method="tfidf").fit(records)
        self.assertEqual(set(), retriever.indexed_case_ids & pending_ids)

        matches = retriever.search("family pension payment has not arrived", top_k=3)
        self.assertEqual(3, len(matches))
        for m in matches:
            self.assertEqual("resolved", m.status)
            self.assertTrue(m.is_synthetic)

    def test_cautious_router_flags_low_confidence_and_ties(self) -> None:
        low_conf = ClassificationPrediction(
            predicted_category="Pension or payment query",
            confidence=0.29,
            margin=0.12,
            alternatives=[("Pension or payment query", 0.29), ("Records or documentation", 0.17)],
            top_terms=[],
        )
        route_low = route_prediction(low_conf, confidence_threshold=0.36, min_margin_threshold=0.06)
        self.assertTrue(route_low.needs_human_review)
        self.assertEqual(NEEDS_REVIEW_QUEUE, route_low.suggested_queue)

        close_tie = ClassificationPrediction(
            predicted_category="Healthcare or ECHS query",
            confidence=0.45,
            margin=0.03,
            alternatives=[
                ("Healthcare or ECHS query", 0.45),
                ("Grievance about an existing service request", 0.42),
            ],
            top_terms=[],
        )
        route_tie = route_prediction(close_tie, confidence_threshold=0.36, min_margin_threshold=0.06)
        self.assertTrue(route_tie.needs_human_review)
        self.assertEqual(NEEDS_REVIEW_QUEUE, route_tie.suggested_queue)

        other_cat = ClassificationPrediction(
            predicted_category=NEEDS_REVIEW_CATEGORY,
            confidence=0.75,
            margin=0.50,
            alternatives=[(NEEDS_REVIEW_CATEGORY, 0.75)],
            top_terms=[],
        )
        route_other = route_prediction(other_cat, confidence_threshold=0.36, min_margin_threshold=0.06)
        self.assertTrue(route_other.needs_human_review)
        self.assertEqual(NEEDS_REVIEW_QUEUE, route_other.suggested_queue)


class TestEndToEndPipelineAndStorage(unittest.TestCase):
    def test_prompt_example_end_to_end(self) -> None:
        pipeline = GrievanceTriagePipeline.from_dataset_file("data/synthetic_grievances.json")
        res = pipeline.analyze(
            "My family pension payment has not arrived for the last two months. I submitted the required documents."
        )
        self.assertEqual("Family pension or next-of-kin query", res.routing.suggested_category)
        self.assertEqual("Pension Review", res.routing.suggested_queue)
        self.assertFalse(res.routing.needs_human_review)
        self.assertEqual(3, len(res.similar_cases))
        self.assertTrue(len(res.classification.top_terms) > 0)

    def test_sqlite_review_persistence_and_csv_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test_reviews.db"
            csv_path = Path(tmp) / "export.csv"
            store = ReviewStorage(db_path=db_path)

            rev_id = store.record_decision(
                masked_text="Family pension delayed [PHONE_REDACTED]",
                redaction_summary="phone_number(1)",
                predicted_category="Family pension or next-of-kin query",
                predicted_queue="Pension Review",
                confidence=0.78,
                routing_status="suggested",
                reviewer_action="changed",
                final_category="Pension or payment query",
                final_queue="Pension Review",
                reviewer_notes="Synthetic unit test record",
            )
            self.assertTrue(rev_id.startswith("REV-"))
            rows = store.list_decisions()
            self.assertEqual(1, len(rows))
            self.assertEqual("changed", rows[0]["reviewer_action"])

            summary = store.summary_counts()
            self.assertEqual(1, summary["total"])
            self.assertEqual(1, summary["by_action"]["changed"])

            out = store.export_csv(csv_path)
            self.assertTrue(out.exists())
            self.assertIn("REV-", out.read_text(encoding="utf-8"))

    def test_human_labeled_retrieval_benchmark(self) -> None:
        records = load_synthetic_dataset("data/synthetic_grievances.json")
        resolved_ids = {str(r["case_id"]) for r in records if r["status"] == "resolved"}
        bench = evaluate_human_labeled_retrieval(records, "data/retrieval_relevance_set.json")
        self.assertEqual(12, bench["total_queries"])
        for method_key in ("tfidf", "lsa_dense"):
            m = bench["methods"][method_key]
            self.assertGreaterEqual(m["strict_subissue_recall_at_3"], 0.5)
            self.assertLessEqual(m["ndcg_at_3"], 1.0)
            for q in m["per_query"]:
                for cid in q["top_3_case_ids"]:
                    self.assertIn(cid, resolved_ids)


if __name__ == "__main__":
    unittest.main(verbosity=2)
