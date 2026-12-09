"""Grouped evaluation for grievance classification, similar-case retrieval,
cautious routing, and difficult/stress-test error analysis.

Uses StratifiedGroupKFold grouped by `scenario_group` so near-duplicate scenario
variants NEVER cross between train and test splits. During retrieval evaluation,
only training-fold records marked `status == "resolved"` enter the search index.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from src.categories import CATEGORY_NAMES, NEEDS_REVIEW_CATEGORY, NEEDS_REVIEW_QUEUE
from src.classifier import GrievanceClassifier
from src.pipeline import GrievanceTriagePipeline, load_synthetic_dataset
from src.privacy import clean_and_mask_text
from src.retriever import SimilarCaseRetriever
from src.router import route_prediction


MODEL_CANDIDATES = [
    ("tfidf_word_logreg", "Word TF-IDF (1-2) + Logistic Regression"),
    ("tfidf_hybrid_logreg", "Word+Char TF-IDF + Logistic Regression"),
    ("tfidf_linear_svc", "Word+Char TF-IDF + Calibrated LinearSVC"),
    ("lsa_dense_logreg", "Dense LSA (TruncatedSVD) + Logistic Regression"),
]

RETRIEVAL_CANDIDATES = [
    ("tfidf", "Word+Char TF-IDF Cosine Similarity"),
    ("lsa_dense", "Dense LSA (TruncatedSVD) Cosine Similarity"),
]


def _verify_no_group_leakage(
    records: Sequence[Dict[str, object]],
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> None:
    train_groups = {str(records[i]["scenario_group"]) for i in train_idx}
    test_groups = {str(records[i]["scenario_group"]) for i in test_idx}
    overlap = train_groups & test_groups
    if overlap:
        raise AssertionError(f"Scenario group leakage detected: {overlap}")


def evaluate_classifiers_grouped(
    records: Sequence[Dict[str, object]],
    n_splits: int = 5,
    confidence_threshold: float = 0.36,
    min_margin_threshold: float = 0.06,
) -> Dict[str, object]:
    """Run StratifiedGroupKFold evaluation across all classifier candidates."""
    texts = [clean_and_mask_text(str(r["grievance_text"])).cleaned_text for r in records]
    labels = [str(r["category"]) for r in records]
    groups = [str(r["scenario_group"]) for r in records]

    splitter = StratifiedGroupKFold(n_splits=n_splits)
    splits = list(splitter.split(texts, labels, groups))

    # Sanity check zero group leakage on every fold
    for tr_idx, te_idx in splits:
        _verify_no_group_leakage(records, tr_idx, te_idx)

    model_summaries: Dict[str, object] = {}

    for model_key, model_label in MODEL_CANDIDATES:
        oof_preds: List[str] = [""] * len(records)
        oof_routed_queues: List[str] = [""] * len(records)
        oof_needs_review: List[bool] = [False] * len(records)
        oof_confidences: List[float] = [0.0] * len(records)

        for tr_idx, te_idx in splits:
            clf = GrievanceClassifier(model_name=model_key, random_state=42)
            clf.fit([texts[i] for i in tr_idx], [labels[i] for i in tr_idx])

            for i in te_idx:
                pred = clf.predict_one(texts[i])
                route = route_prediction(
                    pred,
                    confidence_threshold=confidence_threshold,
                    min_margin_threshold=min_margin_threshold,
                )
                oof_preds[i] = pred.predicted_category
                oof_routed_queues[i] = route.suggested_queue
                oof_needs_review[i] = route.needs_human_review
                oof_confidences[i] = pred.confidence

        macro_f1 = float(f1_score(labels, oof_preds, labels=CATEGORY_NAMES, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(labels, oof_preds, labels=CATEGORY_NAMES, average="weighted", zero_division=0))
        accuracy = float(accuracy_score(labels, oof_preds))
        cls_report = classification_report(
            labels,
            oof_preds,
            labels=CATEGORY_NAMES,
            output_dict=True,
            zero_division=0,
        )
        cm = confusion_matrix(labels, oof_preds, labels=CATEGORY_NAMES).tolist()

        pred_other_count = sum(1 for p in oof_preds if p == NEEDS_REVIEW_CATEGORY)
        routed_review_count = sum(1 for q in oof_routed_queues if q == NEEDS_REVIEW_QUEUE)

        # Collect concrete misclassifications for transparent error inspection
        misclassified = []
        for idx, (true_lbl, pred_lbl) in enumerate(zip(labels, oof_preds)):
            if true_lbl != pred_lbl:
                misclassified.append(
                    {
                        "case_id": records[idx]["case_id"],
                        "scenario_group": records[idx]["scenario_group"],
                        "grievance_text": records[idx]["grievance_text"],
                        "true_category": true_lbl,
                        "predicted_category": pred_lbl,
                        "confidence": oof_confidences[idx],
                        "flagged_needs_review": oof_needs_review[idx],
                    }
                )

        model_summaries[model_key] = {
            "label": model_label,
            "macro_f1": round(macro_f1, 4),
            "weighted_f1": round(weighted_f1, 4),
            "accuracy": round(accuracy, 4),
            "mean_confidence": round(float(np.mean(oof_confidences)), 4),
            "predicted_other_count": pred_other_count,
            "routed_needs_human_review_count": routed_review_count,
            "routed_needs_human_review_pct": round(100.0 * routed_review_count / len(records), 2),
            "per_category": {
                cat: {
                    "precision": round(float(cls_report[cat]["precision"]), 4),
                    "recall": round(float(cls_report[cat]["recall"]), 4),
                    "f1": round(float(cls_report[cat]["f1-score"]), 4),
                    "support": int(cls_report[cat]["support"]),
                }
                for cat in CATEGORY_NAMES
            },
            "confusion_matrix": cm,
            "misclassified_examples": misclassified,
        }

    return {
        "n_splits": n_splits,
        "total_cases": len(records),
        "confidence_threshold": confidence_threshold,
        "min_margin_threshold": min_margin_threshold,
        "categories": CATEGORY_NAMES,
        "models": model_summaries,
    }


def evaluate_retrieval_grouped(
    records: Sequence[Dict[str, object]],
    n_splits: int = 5,
) -> Dict[str, object]:
    """Evaluate similar-case retrieval using only training-fold resolved cases."""
    texts = [clean_and_mask_text(str(r["grievance_text"])).cleaned_text for r in records]
    labels = [str(r["category"]) for r in records]
    groups = [str(r["scenario_group"]) for r in records]

    cleaned_records = []
    for r, c_text in zip(records, texts):
        item = dict(r)
        item["grievance_text"] = c_text
        cleaned_records.append(item)

    splitter = StratifiedGroupKFold(n_splits=n_splits)
    splits = list(splitter.split(texts, labels, groups))

    retrieval_summaries: Dict[str, object] = {}

    for method_key, method_label in RETRIEVAL_CANDIDATES:
        recall_at_1_hits = 0
        recall_at_3_hits = 0
        rr_at_3: List[float] = []
        rr_at_10: List[float] = []
        per_category_hits: Dict[str, List[int]] = {c: [] for c in CATEGORY_NAMES}

        for tr_idx, te_idx in splits:
            train_records = [cleaned_records[i] for i in tr_idx]
            test_records = [cleaned_records[i] for i in te_idx]

            retriever = SimilarCaseRetriever(method=method_key)
            retriever.fit(train_records)

            # Verify no test case_id or unresolved case entered index
            test_ids = {str(r["case_id"]) for r in test_records}
            if retriever.indexed_case_ids & test_ids:
                raise AssertionError("Test case leaked into retrieval index!")

            for test_rec in test_records:
                true_cat = str(test_rec["category"])
                matches = retriever.search(str(test_rec["grievance_text"]), top_k=10)
                match_cats = [m.category for m in matches]

                hit1 = 1 if (len(match_cats) >= 1 and match_cats[0] == true_cat) else 0
                hit3 = 1 if true_cat in match_cats[:3] else 0
                recall_at_1_hits += hit1
                recall_at_3_hits += hit3
                per_category_hits[true_cat].append(hit3)

                rr3 = 0.0
                for rank, cat in enumerate(match_cats[:3], start=1):
                    if cat == true_cat:
                        rr3 = 1.0 / rank
                        break
                rr_at_3.append(rr3)

                rr10 = 0.0
                for rank, cat in enumerate(match_cats[:10], start=1):
                    if cat == true_cat:
                        rr10 = 1.0 / rank
                        break
                rr_at_10.append(rr10)

        n_total = len(records)
        retrieval_summaries[method_key] = {
            "label": method_label,
            "recall_at_1": round(recall_at_1_hits / n_total, 4),
            "recall_at_3": round(recall_at_3_hits / n_total, 4),
            "mrr_at_3": round(float(np.mean(rr_at_3)), 4),
            "mrr_at_10": round(float(np.mean(rr_at_10)), 4),
            "per_category_recall_at_3": {
                cat: round(float(np.mean(vals)), 4) if vals else 0.0
                for cat, vals in per_category_hits.items()
            },
        }

    return {
        "n_splits": n_splits,
        "relevance_definition": "Category-consistency check: retrieved resolved training case shares the query's true category (scenario group held out).",
        "methods": retrieval_summaries,
    }


def _dcg_at_k(relevances: Sequence[int], k: int = 3) -> float:
    return float(
        sum((2**rel - 1) / np.log2(rank + 1) for rank, rel in enumerate(relevances[:k], start=1))
    )


def evaluate_human_labeled_retrieval(
    records: Sequence[Dict[str, object]],
    relevance_path: str | Path = "data/retrieval_relevance_set.json",
) -> Dict[str, object]:
    """Evaluate retrieval against human-labeled sub-issue relevance judgments (grades 0, 1, 2)."""
    payload = json.loads(Path(relevance_path).read_text(encoding="utf-8"))
    queries = payload["queries"]

    cleaned_records = []
    for r in records:
        item = dict(r)
        item["grievance_text"] = clean_and_mask_text(str(r["grievance_text"])).cleaned_text
        cleaned_records.append(item)

    method_results: Dict[str, object] = {}

    for method_key, method_label in RETRIEVAL_CANDIDATES:
        retriever = SimilarCaseRetriever(method=method_key)
        retriever.fit(cleaned_records)

        r3_any = []
        r3_strict = []
        p3_scores = []
        mrr3_scores = []
        ndcg3_scores = []
        per_query = []

        for q in queries:
            q_text = clean_and_mask_text(str(q["query_text"])).cleaned_text
            graded: Dict[str, int] = {k: int(v) for k, v in q["graded_relevance"].items()}
            matches = retriever.search(q_text, top_k=3)

            rels = [graded.get(m.case_id, 0) for m in matches]
            hit_any = 1 if any(r >= 1 for r in rels) else 0
            hit_strict = 1 if any(r >= 2 for r in rels) else 0
            p3 = sum(1 for r in rels if r >= 1) / 3.0

            rr3 = 0.0
            for rank, r in enumerate(rels, start=1):
                if r >= 1:
                    rr3 = 1.0 / rank
                    break

            ideal_rels = sorted(graded.values(), reverse=True)[:3]
            idcg = _dcg_at_k(ideal_rels, k=3)
            ndcg = (_dcg_at_k(rels, k=3) / idcg) if idcg > 0 else 0.0

            r3_any.append(hit_any)
            r3_strict.append(hit_strict)
            p3_scores.append(p3)
            mrr3_scores.append(rr3)
            ndcg3_scores.append(ndcg)

            per_query.append(
                {
                    "query_id": q["query_id"],
                    "sub_issue": q["sub_issue"],
                    "top_3_case_ids": [m.case_id for m in matches],
                    "top_3_grades": rels,
                    "top_3_scores": [m.similarity_score for m in matches],
                    "strict_hit": bool(hit_strict),
                    "ndcg_at_3": round(ndcg, 4),
                }
            )

        method_results[method_key] = {
            "label": method_label,
            "recall_at_3": round(float(np.mean(r3_any)), 4),
            "strict_subissue_recall_at_3": round(float(np.mean(r3_strict)), 4),
            "precision_at_3": round(float(np.mean(p3_scores)), 4),
            "mrr_at_3": round(float(np.mean(mrr3_scores)), 4),
            "ndcg_at_3": round(float(np.mean(ndcg3_scores)), 4),
            "per_query": per_query,
        }

    return {
        "total_queries": len(queries),
        "relevance_definition": (
            "Human-labeled sub-issue relevance on 12 unseen synthetic queries "
            "(grade 2 = exact sub-issue match, grade 1 = closely related fallback, grade 0 = irrelevant)."
        ),
        "methods": method_results,
    }


def evaluate_stress_cases(
    records: Sequence[Dict[str, object]],
    stress_path: str | Path = "data/stress_test_cases.json",
    confidence_threshold: float = 0.36,
    min_margin_threshold: float = 0.06,
) -> Dict[str, object]:
    """Evaluate the full pipeline on difficult/edge-case scenarios."""
    payload = json.loads(Path(stress_path).read_text(encoding="utf-8"))
    stress_cases = payload["cases"]

    pipeline = GrievanceTriagePipeline.from_records(
        records=records,
        model_name="tfidf_hybrid_logreg",
        retrieval_method="tfidf",
        confidence_threshold=confidence_threshold,
        min_margin_threshold=min_margin_threshold,
    )

    results = []
    exact_matches = 0
    flagged_or_matched = 0

    for item in stress_cases:
        res = pipeline.analyze(item["grievance_text"], top_k_similar=3)
        expected = item["expected_category"]
        predicted = res.routing.suggested_category
        matched = predicted == expected
        if matched:
            exact_matches += 1
        if matched or res.routing.needs_human_review:
            flagged_or_matched += 1

        results.append(
            {
                "stress_id": item["stress_id"],
                "challenge_type": item["challenge_type"],
                "grievance_text": item["grievance_text"],
                "cleaned_text": res.privacy.cleaned_text,
                "redactions": [
                    {"pattern": r.pattern_type, "count": r.count}
                    for r in res.privacy.redactions
                ],
                "expected_category": expected,
                "predicted_category": predicted,
                "suggested_queue": res.routing.suggested_queue,
                "confidence": res.routing.confidence,
                "margin": res.routing.margin,
                "needs_human_review": res.routing.needs_human_review,
                "review_reasons": res.routing.review_reasons,
                "matched_expected": matched,
                "top_terms": [t.term for t in res.classification.top_terms[:4]],
                "top_similar_case": res.similar_cases[0].case_id if res.similar_cases else None,
                "top_similar_score": res.similar_cases[0].similarity_score if res.similar_cases else 0.0,
                "notes": item["notes"],
            }
        )

    return {
        "total_stress_cases": len(stress_cases),
        "exact_category_matches": exact_matches,
        "safely_handled_or_flagged_for_review": flagged_or_matched,
        "cases": results,
    }


def generate_plots(
    records: Sequence[Dict[str, object]],
    clf_eval: Dict[str, object],
    ret_eval: Dict[str, object],
    assets_dir: str | Path = "assets",
) -> List[Path]:
    out = Path(assets_dir)
    out.mkdir(parents=True, exist_ok=True)
    generated: List[Path] = []

    sns.set_theme(style="whitegrid")

    # 1. Confusion matrix for primary baseline (tfidf_hybrid_logreg)
    primary = clf_eval["models"]["tfidf_hybrid_logreg"]
    cm = np.array(primary["confusion_matrix"])
    short_labels = [
        "Pension",
        "Family Pension",
        "Healthcare/ECHS",
        "Records",
        "Welfare",
        "Employment",
        "Existing Ticket",
        "Other/Review",
    ]
    fig, ax = plt.subplots(figsize=(9.5, 7.2))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=short_labels,
        yticklabels=short_labels,
        ax=ax,
    )
    ax.set_title("5-Fold Grouped CV Confusion Matrix (Word+Char TF-IDF + Logistic Regression)")
    ax.set_xlabel("Predicted Category")
    ax.set_ylabel("True Category")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    cm_path = out / "confusion_matrix.png"
    fig.savefig(cm_path, dpi=160)
    plt.close(fig)
    generated.append(cm_path)

    # 2. Classifier & Retrieval Comparison Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    short_model_labels = [
        "Word TF-IDF\n+ LogReg",
        "Word+Char\n+ LogReg",
        "Word+Char\n+ LinearSVC",
        "Dense LSA\n+ LogReg",
    ]
    macro_f1s = [v["macro_f1"] for v in clf_eval["models"].values()]
    weighted_f1s = [v["weighted_f1"] for v in clf_eval["models"].values()]
    x = np.arange(len(short_model_labels))
    w = 0.35
    ax1.bar(x - w / 2, macro_f1s, width=w, label="Macro F1", color="#1f77b4")
    ax1.bar(x + w / 2, weighted_f1s, width=w, label="Weighted F1", color="#aec7e8")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_model_labels, fontsize=9)
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Score")
    ax1.set_title("Classifier Comparison (5-Fold Grouped CV)")
    ax1.legend(loc="lower right")
    for idx, val in enumerate(macro_f1s):
        ax1.text(idx - w / 2, val + 0.02, f"{val:.2f}", ha="center", fontsize=8.5)

    ret_names = ["Word+Char TF-IDF\nCosine", "Dense LSA (SVD)\nCosine"]
    rec3 = [v["recall_at_3"] for v in ret_eval["methods"].values()]
    mrr3 = [v["mrr_at_3"] for v in ret_eval["methods"].values()]
    rx = np.arange(len(ret_names))
    ax2.bar(rx - w / 2, rec3, width=w, label="Recall@3", color="#2ca02c")
    ax2.bar(rx + w / 2, mrr3, width=w, label="MRR@3", color="#98df8a")
    ax2.set_xticks(rx)
    ax2.set_xticklabels(ret_names, fontsize=9)
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("Score")
    ax2.set_title("Retrieval Comparison (Resolved Train Cases Only)")
    ax2.legend(loc="lower right")
    for idx, (r_val, m_val) in enumerate(zip(rec3, mrr3)):
        ax2.text(idx - w / 2, r_val + 0.02, f"{r_val:.2f}", ha="center", fontsize=8.5)
        ax2.text(idx + w / 2, m_val + 0.02, f"{m_val:.2f}", ha="center", fontsize=8.5)

    plt.tight_layout()
    comp_path = out / "model_comparison.png"
    fig.savefig(comp_path, dpi=160)
    plt.close(fig)
    generated.append(comp_path)

    # 3. Synthetic Dataset Category Counts
    resolved_counts = Counter(r["category"] for r in records if r["status"] == "resolved")
    pending_counts = Counter(r["category"] for r in records if r["status"] != "resolved")
    fig, ax = plt.subplots(figsize=(10.0, 5.0))
    y = np.arange(len(CATEGORY_NAMES))
    res_vals = [resolved_counts[c] for c in CATEGORY_NAMES]
    pen_vals = [pending_counts[c] for c in CATEGORY_NAMES]
    ax.barh(y, res_vals, label="resolved (indexed for retrieval)", color="#3b75af")
    ax.barh(y, pen_vals, left=res_vals, label="pending_demo (excluded from index)", color="#ef8636")
    ax.set_yticks(y)
    ax.set_yticklabels(CATEGORY_NAMES, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, max(rv + pv for rv, pv in zip(res_vals, pen_vals)) + 8)
    ax.set_xlabel("Number of Synthetic Cases")
    ax.set_title("Synthetic Dataset Distribution by Category & Status")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=True)
    for idx, (rv, pv) in enumerate(zip(res_vals, pen_vals)):
        ax.text(rv + pv + 0.5, idx, str(rv + pv), va="center", fontsize=9)
    plt.tight_layout()
    dist_path = out / "category_distribution.png"
    fig.savefig(dist_path, dpi=160)
    plt.close(fig)
    generated.append(dist_path)

    return generated


def run_all_evaluations(
    dataset_path: str | Path = "data/synthetic_grievances.json",
    stress_path: str | Path = "data/stress_test_cases.json",
    relevance_path: str | Path = "data/retrieval_relevance_set.json",
    reports_dir: str | Path = "reports",
    assets_dir: str | Path = "assets",
) -> None:
    records = load_synthetic_dataset(dataset_path)
    clf_eval = evaluate_classifiers_grouped(records, n_splits=5)
    ret_eval = evaluate_retrieval_grouped(records, n_splits=5)
    human_ret_eval = evaluate_human_labeled_retrieval(records, relevance_path=relevance_path)
    ret_eval["human_labeled_benchmark"] = human_ret_eval
    stress_eval = evaluate_stress_cases(records, stress_path=stress_path)

    rep_dir = Path(reports_dir)
    rep_dir.mkdir(parents=True, exist_ok=True)

    eval_payload = {
        "notice": "Evaluation computed on 100% synthetic data using scenario-grouped 5-fold CV (no template leakage).",
        "classification": clf_eval,
        "retrieval": ret_eval,
    }
    (rep_dir / "eval_results.json").write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")
    (rep_dir / "stress_test_results.json").write_text(json.dumps(stress_eval, indent=2), encoding="utf-8")

    plots = generate_plots(records, clf_eval, ret_eval, assets_dir=assets_dir)

    print("=== CLASSIFIER COMPARISON (5-Fold StratifiedGroupKFold) ===")
    for key, info in clf_eval["models"].items():
        print(
            f"{key:22s} | Macro F1: {info['macro_f1']:.4f} | Weighted F1: {info['weighted_f1']:.4f} | "
            f"Acc: {info['accuracy']:.4f} | Needs Review: {info['routed_needs_human_review_count']}/{clf_eval['total_cases']} ({info['routed_needs_human_review_pct']}%)"
        )

    print("\n=== PER-CATEGORY METRICS (tfidf_hybrid_logreg) ===")
    for cat, m in clf_eval["models"]["tfidf_hybrid_logreg"]["per_category"].items():
        print(
            f"{cat:42s} | P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} (n={m['support']})"
        )

    print("\n=== RETRIEVAL COMPARISON (Category-Consistency, Resolved Train Cases Only) ===")
    for key, info in ret_eval["methods"].items():
        print(
            f"{key:12s} | Recall@1: {info['recall_at_1']:.4f} | Recall@3: {info['recall_at_3']:.4f} | "
            f"MRR@3: {info['mrr_at_3']:.4f} | MRR@10: {info['mrr_at_10']:.4f}"
        )

    print("\n=== HUMAN-LABELED SUB-ISSUE RETRIEVAL BENCHMARK (12 Unseen Queries) ===")
    for key, info in human_ret_eval["methods"].items():
        print(
            f"{key:12s} | Strict Recall@3: {info['strict_subissue_recall_at_3']:.4f} | "
            f"Precision@3: {info['precision_at_3']:.4f} | MRR@3: {info['mrr_at_3']:.4f} | nDCG@3: {info['ndcg_at_3']:.4f}"
        )

    print("\n=== STRESS TEST SUMMARY ===")
    print(
        f"Exact matches: {stress_eval['exact_category_matches']}/{stress_eval['total_stress_cases']} | "
        f"Safely matched or flagged for review: {stress_eval['safely_handled_or_flagged_for_review']}/{stress_eval['total_stress_cases']}"
    )
    for c in stress_eval["cases"]:
        status = "OK" if c["matched_expected"] else ("FLAGGED_REVIEW" if c["needs_human_review"] else "MISS")
        print(
            f"[{status:14s}] {c['stress_id']} ({c['challenge_type']}): "
            f"pred='{c['predicted_category']}' (conf={c['confidence']:.2f}, queue='{c['suggested_queue']}')"
        )
    print("\nGenerated plots:", [str(p) for p in plots])


if __name__ == "__main__":
    run_all_evaluations()
