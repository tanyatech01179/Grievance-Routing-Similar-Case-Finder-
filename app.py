"""Streamlit portfolio prototype for veteran service grievance routing & similar-case finding."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Dict, List

import pandas as pd
import streamlit as st

from src.categories import (
    CATEGORY_NAMES,
    CATEGORY_SPECS,
    CATEGORY_TO_QUEUE,
    NEEDS_REVIEW_CATEGORY,
    NEEDS_REVIEW_QUEUE,
)
from src.pipeline import GrievanceTriagePipeline, load_synthetic_dataset
from src.storage import ReviewStorage


st.set_page_config(
    page_title="Grievance Routing & Similar-Case Finder (Portfolio Demo)",
    page_icon="📋",
    layout="wide",
)

DATASET_PATH = Path("data/synthetic_grievances.json")
STRESS_PATH = Path("data/stress_test_cases.json")
EVAL_PATH = Path("reports/eval_results.json")
STRESS_REPORT_PATH = Path("reports/stress_test_results.json")
ASSETS_DIR = Path("assets")


@st.cache_resource
def get_pipeline(model_name: str, retrieval_method: str) -> GrievanceTriagePipeline:
    return GrievanceTriagePipeline.from_dataset_file(
        dataset_path=DATASET_PATH,
        model_name=model_name,
        retrieval_method=retrieval_method,
    )


@st.cache_data
def get_dataset_records() -> List[Dict[str, object]]:
    return load_synthetic_dataset(DATASET_PATH)


@st.cache_data
def get_stress_presets() -> List[Dict[str, object]]:
    if not STRESS_PATH.exists():
        return []
    return json.loads(STRESS_PATH.read_text(encoding="utf-8")).get("cases", [])


def get_storage() -> ReviewStorage:
    return ReviewStorage()


def render_notice_banner() -> None:
    st.warning(
        "**PORTFOLIO PROTOTYPE — SYNTHETIC DATA ONLY — HUMAN REVIEW REQUIRED**  \n"
        "All stored cases and outcomes are **100% synthetic**. Category labels and demo queues "
        "(`Pension Review`, `Healthcare Support`, etc.) are **portfolio-demo labels**, not official "
        "DIAV or government classification rules. This tool only suggests how to organize incoming text: "
        "it **does not** verify eligibility, determine benefits, or submit to any live government system.",
        icon="⚠️",
    )


def main() -> None:
    st.title("Veteran Service Grievance Routing & Similar-Case Finder")
    st.caption(
        "Cautious triage assistant combining privacy-aware text cleanup, inspectable linear classification, "
        "resolved-case similarity search, and human-in-the-loop review."
    )
    render_notice_banner()

    # Sidebar configuration
    st.sidebar.header("Prototype Controls")
    model_name = st.sidebar.selectbox(
        "Classifier Model",
        options=[
            "tfidf_hybrid_logreg",
            "tfidf_word_logreg",
            "tfidf_linear_svc",
            "lsa_dense_logreg",
        ],
        format_func=lambda k: {
            "tfidf_hybrid_logreg": "Word+Char TF-IDF + Logistic Regression (Default)",
            "tfidf_word_logreg": "Word TF-IDF (1-2) + Logistic Regression",
            "tfidf_linear_svc": "Word+Char TF-IDF + Calibrated LinearSVC",
            "lsa_dense_logreg": "Dense LSA (SVD) + Logistic Regression",
        }[k],
    )
    retrieval_method = st.sidebar.selectbox(
        "Similarity Search Backend",
        options=["tfidf", "lsa_dense"],
        format_func=lambda k: {
            "tfidf": "Word+Char TF-IDF Cosine (Default)",
            "lsa_dense": "Dense LSA Semantic Cosine",
        }[k],
    )
    confidence_threshold = st.sidebar.slider(
        "Confidence Threshold for Auto-Suggestion",
        min_value=0.20,
        max_value=0.80,
        value=0.36,
        step=0.02,
        help="Predictions below this confidence are held in 'Needs Human Review'.",
    )
    min_margin_threshold = st.sidebar.slider(
        "Minimum Top-2 Margin Threshold",
        min_value=0.00,
        max_value=0.25,
        value=0.06,
        step=0.02,
        help="Close ties between top two categories trigger human review.",
    )
    show_unmasked = st.sidebar.checkbox(
        "Allow reviewer to inspect unmasked input",
        value=False,
        help="Masked text is shown by default to demonstrate privacy-aware handling.",
    )

    pipeline = get_pipeline(model_name, retrieval_method)
    storage = get_storage()

    st.sidebar.divider()
    st.sidebar.info(
        f"**Indexed Resolved Cases:** {pipeline.retriever.indexed_count} synthetic records\n\n"
        f"**Categories:** {len(CATEGORY_NAMES)} portfolio-demo labels"
    )

    tab_triage, tab_eval, tab_dashboard, tab_dict = st.tabs(
        [
            "1. Triage & Reviewer Workspace",
            "2. Evaluation & Error Analysis",
            "3. Review Log & Dataset Stats",
            "4. Category Dictionary & Limitations",
        ]
    )

    # =========================================================================
    # TAB 1: Triage & Reviewer Workspace
    # =========================================================================
    with tab_triage:
        presets = get_stress_presets()
        preset_options = ["Custom synthetic input"] + [
            f"{c['stress_id']} — {c['challenge_type']}: {c['grievance_text'][:60]}..."
            for c in presets
        ]

        selected_preset = st.selectbox(
            "Load a sample synthetic grievance (or write your own below):",
            options=preset_options,
        )

        default_text = (
            "My family pension payment has not arrived for the last two months. "
            "I submitted the required documents."
        )
        if selected_preset != "Custom synthetic input":
            idx = preset_options.index(selected_preset) - 1
            default_text = str(presets[idx]["grievance_text"])

        raw_input = st.text_area(
            "Enter a synthetic grievance description:",
            value=default_text,
            height=120,
            help="Do NOT enter real personal names, phone numbers, PPO numbers, or real medical details.",
        )

        col_btn1, col_btn2 = st.columns([1, 4])
        with col_btn1:
            analyze_clicked = st.button("Analyze Grievance", type="primary", width="stretch")

        if analyze_clicked or "last_input" not in st.session_state:
            st.session_state["last_input"] = raw_input
            st.session_state["last_result"] = pipeline.analyze(
                raw_input,
                top_k_similar=3,
                confidence_threshold=confidence_threshold,
                min_margin_threshold=min_margin_threshold,
            )
            st.session_state["saved_review_id"] = None
        elif raw_input != st.session_state.get("last_input"):
            # Refresh live when preset changes
            st.session_state["last_input"] = raw_input
            st.session_state["last_result"] = pipeline.analyze(
                raw_input,
                top_k_similar=3,
                confidence_threshold=confidence_threshold,
                min_margin_threshold=min_margin_threshold,
            )
            st.session_state["saved_review_id"] = None

        result = st.session_state.get("last_result")
        if result is not None:
            # --- Step A: Privacy & Text Cleanup ---
            st.subheader("Step 1: Privacy & Text Cleanup")
            p_col1, p_col2 = st.columns([2, 1])
            with p_col1:
                st.markdown("**Cleaned & Masked Text (used for prediction & retrieval):**")
                st.code(result.privacy.cleaned_text or "(empty input)", language=None)
                if show_unmasked and result.privacy.original_text:
                    with st.expander("Original unmasked demo input (reviewer inspection)"):
                        st.text(result.privacy.original_text)
            with p_col2:
                st.markdown("**Preprocessing Audit Log:**")
                if result.privacy.redactions:
                    for red in result.privacy.redactions:
                        st.write(f"- Masked `{red.pattern_type}` ({red.count}x) -> `{red.replacement}`")
                else:
                    st.write("- No PII patterns detected in input.")
                if result.privacy.normalizations:
                    for norm in result.privacy.normalizations:
                        st.write(f"- {norm}")

            st.divider()

            # --- Step B: Suggestion & Caution Routing ---
            st.subheader("Step 2: Category & Demo Queue Suggestion")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Suggested Category", result.routing.suggested_category)
            m2.metric("Suggested Demo Queue", result.routing.suggested_queue)
            m3.metric("Confidence", f"{result.routing.confidence:.2f}")
            m4.metric("Top-2 Margin", f"{result.routing.margin:.2f}")

            if result.routing.needs_human_review:
                st.error(
                    "**Cautious Routing Alert — Held for Human Review:** "
                    + " ".join(result.routing.review_reasons),
                    icon="🛑",
                )
            else:
                st.success(
                    f"Confidence ({result.routing.confidence:.2f}) and margin ({result.routing.margin:.2f}) "
                    f"exceed thresholds. Suggested queue: **{result.routing.suggested_queue}** (pending human confirmation).",
                    icon="✅",
                )

            # --- Step C: Explanation & Alternatives ---
            exp_col, alt_col = st.columns([1.2, 1])
            with exp_col:
                st.markdown("#### Why It Made This Suggestion")
                st.write(result.explanation_summary)
                if result.classification.top_terms:
                    term_df = pd.DataFrame(
                        [
                            {"Input Term / N-gram": t.term, "Positive Log-Odds Contribution": t.weight}
                            for t in result.classification.top_terms
                        ]
                    )
                    st.dataframe(term_df, width="stretch", hide_index=True)
                else:
                    st.caption(
                        "Direct linear term contributions are shown for TF-IDF linear models "
                        "(not available for dense LSA projections or zero-overlap inputs)."
                    )

            with alt_col:
                st.markdown("#### Top Category Alternatives")
                for cat_name, prob in result.classification.alternatives:
                    st.write(f"**{cat_name}** — `{prob:.2%}` (Queue: *{CATEGORY_TO_QUEUE.get(cat_name, NEEDS_REVIEW_QUEUE)}*)")
                    st.progress(min(max(float(prob), 0.0), 1.0))

            st.divider()

            # --- Step D: Similar Synthetic Resolved Cases ---
            st.subheader("Step 3: Top 3 Similar Synthetic Resolved Cases")
            if not result.similar_cases:
                st.info("No sufficiently similar resolved synthetic cases found for this input.")
            else:
                sim_cols = st.columns(len(result.similar_cases))
                for col, match in zip(sim_cols, result.similar_cases):
                    with col:
                        with st.container(border=True):
                            st.markdown(f"**{match.case_id}** · `SYNTHETIC`")
                            st.caption(f"Similarity: **{match.similarity_score:.2f}** | Queue: **{match.demo_queue}**")
                            st.markdown(f"**Category:** {match.category}")
                            st.markdown(f"**Case text:** {match.grievance_text}")
                            st.markdown(f"**Synthetic resolution:** {match.resolution_summary}")
                            if match.matching_terms:
                                st.caption("Shared words: " + ", ".join(f"`{w}`" for w in match.matching_terms))

            st.divider()

            # --- Step E: Human Reviewer Control ---
            st.subheader("Step 4: Human Reviewer Decision (Local SQLite Log)")
            st.caption(
                "Privacy boundary: Saving records the masked text and any reviewer notes locally in "
                "`data/review_log.db`. Regex masking only handles common demo patterns and does NOT "
                "guarantee removal of real personal data—keep inputs and reviewer notes synthetic-only."
            )
            with st.form("reviewer_action_form"):
                action_choice = st.radio(
                    "Reviewer Decision:",
                    options=["accepted", "changed", "rejected_uncertain"],
                    format_func=lambda a: {
                        "accepted": "Accept suggested category & demo queue",
                        "changed": "Change category / queue (override suggestion)",
                        "rejected_uncertain": "Reject / Mark uncertain (send to Needs Human Review)",
                    }[a],
                    horizontal=True,
                )

                ov_col1, ov_col2 = st.columns(2)
                default_cat_idx = (
                    CATEGORY_NAMES.index(result.routing.suggested_category)
                    if result.routing.suggested_category in CATEGORY_NAMES
                    else 0
                )
                with ov_col1:
                    override_category = st.selectbox(
                        "Category (used if 'Change' is selected):",
                        options=CATEGORY_NAMES,
                        index=default_cat_idx,
                    )
                with ov_col2:
                    all_queues = sorted(set(CATEGORY_TO_QUEUE.values()) | {NEEDS_REVIEW_QUEUE})
                    mapped_q = CATEGORY_TO_QUEUE.get(override_category, NEEDS_REVIEW_QUEUE)
                    override_queue = st.selectbox(
                        "Demo Queue (used if 'Change' is selected):",
                        options=all_queues,
                        index=all_queues.index(mapped_q),
                    )

                reviewer_notes = st.text_input(
                    "Optional reviewer notes:",
                    placeholder="e.g., Confirmed NOK family pension; requested death certificate copy check.",
                )
                submitted = st.form_submit_button("Save Reviewer Decision", type="primary")

                if submitted:
                    if action_choice == "accepted":
                        final_cat = result.routing.suggested_category
                        final_queue = result.routing.suggested_queue
                    elif action_choice == "changed":
                        final_cat = override_category
                        final_queue = override_queue
                    else:
                        final_cat = NEEDS_REVIEW_CATEGORY
                        final_queue = NEEDS_REVIEW_QUEUE

                    red_summary = (
                        ", ".join(f"{r.pattern_type}({r.count})" for r in result.privacy.redactions)
                        or "none"
                    )
                    rev_id = storage.record_decision(
                        masked_text=result.privacy.cleaned_text,
                        redaction_summary=red_summary,
                        predicted_category=result.routing.suggested_category,
                        predicted_queue=result.routing.suggested_queue,
                        confidence=result.routing.confidence,
                        routing_status=result.routing.routing_status,
                        reviewer_action=action_choice,
                        final_category=final_cat,
                        final_queue=final_queue,
                        reviewer_notes=reviewer_notes,
                    )
                    st.session_state["saved_review_id"] = rev_id
                    st.success(
                        f"Saved synthetic review record **{rev_id}** -> `{final_cat}` / `{final_queue}`."
                    )

    # =========================================================================
    # TAB 2: Evaluation & Error Analysis
    # =========================================================================
    with tab_eval:
        st.subheader("Offline Evaluation Results (5-Fold Scenario-Grouped CV)")
        st.caption(
            "Evaluation uses `StratifiedGroupKFold` on `scenario_group` so near-duplicate scenario "
            "variants never cross between train and test. Retrieval indexes ONLY training-fold cases "
            "marked `status == 'resolved'`."
        )

        if not EVAL_PATH.exists():
            st.warning("Evaluation report not found. Run `python -m src.evaluate` to generate metrics.")
        else:
            eval_data = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
            clf_eval = eval_data["classification"]
            ret_eval = eval_data["retrieval"]

            st.markdown("#### Classifier Model Comparison")
            clf_rows = []
            for key, info in clf_eval["models"].items():
                clf_rows.append(
                    {
                        "Model": info["label"],
                        "Macro F1": info["macro_f1"],
                        "Weighted F1": info["weighted_f1"],
                        "Accuracy": info["accuracy"],
                        "Routed to Needs Review": f"{info['routed_needs_human_review_count']} / {clf_eval['total_cases']} ({info['routed_needs_human_review_pct']}%)",
                        "Predicted 'Other'": info["predicted_other_count"],
                    }
                )
            st.dataframe(pd.DataFrame(clf_rows), width="stretch", hide_index=True)

            st.markdown("#### Similar-Case Retrieval: Broad Category Consistency (5-Fold Grouped CV)")
            st.caption(
                "Checks whether a retrieved resolved training case shares the query's broad category. "
                "Useful for category consistency, though it does not measure sub-issue precision."
            )
            ret_rows = []
            for key, info in ret_eval["methods"].items():
                ret_rows.append(
                    {
                        "Retrieval Method": info["label"],
                        "Recall@1": info["recall_at_1"],
                        "Recall@3": info["recall_at_3"],
                        "MRR@3": info["mrr_at_3"],
                        "MRR@10": info["mrr_at_10"],
                    }
                )
            st.dataframe(pd.DataFrame(ret_rows), width="stretch", hide_index=True)

            human_bench = ret_eval.get("human_labeled_benchmark")
            if human_bench:
                st.markdown("#### Similar-Case Retrieval: Human-Labeled Sub-Issue Relevance (12 Unseen Queries)")
                st.caption(human_bench["relevance_definition"])
                hb_rows = []
                for key, info in human_bench["methods"].items():
                    hb_rows.append(
                        {
                            "Retrieval Method": info["label"],
                            "Recall@3 (Any)": info["recall_at_3"],
                            "Strict Sub-Issue Recall@3": info["strict_subissue_recall_at_3"],
                            "Precision@3": info["precision_at_3"],
                            "MRR@3": info["mrr_at_3"],
                            "nDCG@3": info["ndcg_at_3"],
                        }
                    )
                st.dataframe(pd.DataFrame(hb_rows), width="stretch", hide_index=True)

            img_col1, img_col2 = st.columns(2)
            with img_col1:
                cm_img = ASSETS_DIR / "confusion_matrix.png"
                if cm_img.exists():
                    st.image(str(cm_img), caption="5-Fold Grouped CV Confusion Matrix (Default Baseline)")
            with img_col2:
                comp_img = ASSETS_DIR / "model_comparison.png"
                if comp_img.exists():
                    st.image(str(comp_img), caption="Classifier & Retrieval Comparison")

            st.markdown("#### Per-Category Precision & Recall (Word+Char TF-IDF + Logistic Regression)")
            st.info(
                "Candid note on weak categories: Under scenario-grouped CV, `Other or needs review` "
                "(recall 0.320, F1 0.381) and `Employment, resettlement, or training` (recall 0.533, "
                "F1 0.627) perform noticeably worse than narrow domain categories. Do not treat the "
                "classifier as uniformly reliable across all grievance types.",
                icon="ℹ️",
            )
            per_cat = clf_eval["models"]["tfidf_hybrid_logreg"]["per_category"]
            per_cat_df = pd.DataFrame(
                [
                    {
                        "Category": cat,
                        "Precision": vals["precision"],
                        "Recall": vals["recall"],
                        "F1": vals["f1"],
                        "Support": vals["support"],
                    }
                    for cat, vals in per_cat.items()
                ]
            )
            st.dataframe(per_cat_df, width="stretch", hide_index=True)

            with st.expander("Inspect Misclassified Validation Examples (Grouped CV Error Analysis)"):
                mis = clf_eval["models"]["tfidf_hybrid_logreg"]["misclassified_examples"]
                if mis:
                    st.dataframe(pd.DataFrame(mis), width="stretch", hide_index=True)
                else:
                    st.write("No misclassifications recorded.")

        if STRESS_REPORT_PATH.exists():
            st.divider()
            st.markdown("#### Difficult / Stress-Test Cases (Short, Typos, Overlaps, Out-of-Scope, PII)")
            stress_data = json.loads(STRESS_REPORT_PATH.read_text(encoding="utf-8"))
            st.caption(
                f"Exact category matches: {stress_data['exact_category_matches']}/{stress_data['total_stress_cases']} | "
                f"Safely matched or flagged for human review: {stress_data['safely_handled_or_flagged_for_review']}/{stress_data['total_stress_cases']}"
            )
            stress_df = pd.DataFrame(
                [
                    {
                        "ID": c["stress_id"],
                        "Challenge": c["challenge_type"],
                        "Expected": c["expected_category"],
                        "Predicted": c["predicted_category"],
                        "Queue": c["suggested_queue"],
                        "Conf": c["confidence"],
                        "Needs Review": c["needs_human_review"],
                        "Matched": c["matched_expected"],
                        "Top Match": f"{c['top_similar_case']} ({c['top_similar_score']:.2f})",
                    }
                    for c in stress_data["cases"]
                ]
            )
            st.dataframe(stress_df, width="stretch", hide_index=True)

    # =========================================================================
    # TAB 3: Review Log & Dataset Stats
    # =========================================================================
    with tab_dashboard:
        st.subheader("Synthetic Dataset Distribution & Human Review Log")
        records = get_dataset_records()
        ds_df = pd.DataFrame(records)

        d1, d2, d3 = st.columns(3)
        d1.metric("Total Synthetic Cases", len(ds_df))
        d2.metric("Resolved Cases (Indexed)", int((ds_df["status"] == "resolved").sum()))
        d3.metric("Distinct Scenario Groups", int(ds_df["scenario_group"].nunique()))

        dist_img = ASSETS_DIR / "category_distribution.png"
        if dist_img.exists():
            st.image(str(dist_img), caption="Synthetic Dataset Category Counts (Resolved vs. Pending Demo)")

        st.divider()
        st.markdown("#### Local SQLite Human Review Log")
        summary = storage.summary_counts()
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Total Reviewed Inputs", summary["total"])
        s2.metric("Accepted", summary["by_action"].get("accepted", 0))
        s3.metric("Changed", summary["by_action"].get("changed", 0))
        s4.metric("Rejected / Uncertain", summary["by_action"].get("rejected_uncertain", 0))

        reviews = storage.list_decisions(limit=200)
        if not reviews:
            st.info("No human reviews logged yet. Save a decision in Tab 1 to populate the local SQLite log.")
        else:
            rev_df = pd.DataFrame(reviews)
            st.dataframe(rev_df, width="stretch", hide_index=True)

            buf = io.StringIO()
            rev_df.to_csv(buf, index=False)
            st.download_button(
                "Download Review Log CSV",
                data=buf.getvalue(),
                file_name="synthetic_review_log.csv",
                mime="text/csv",
            )

    # =========================================================================
    # TAB 4: Category Data Dictionary & Limitations
    # =========================================================================
    with tab_dict:
        st.subheader("Portfolio-Demo Category Data Dictionary")
        st.caption(
            "These definitions clarify what belongs and does not belong in each category. "
            "They are synthetic demonstration labels, not official DIAV/government rules."
        )
        for spec in CATEGORY_SPECS:
            with st.expander(f"{spec.name}  ->  Demo Queue: {spec.demo_queue}", expanded=False):
                st.write(spec.description)
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("**Belongs here:**")
                    for b in spec.belongs:
                        st.write(f"- {b}")
                with c2:
                    st.markdown("**Does NOT belong here:**")
                    for nb in spec.does_not_belong:
                        st.write(f"- {nb}")
                st.markdown("**Example synthetic phrases:**")
                for ex in spec.example_phrases:
                    st.write(f"- *\"{ex}\"*")

        st.divider()
        st.subheader("Scope, Privacy Notice, and Known Limitations")
        st.markdown(
            """
            - **100% Synthetic Data:** All 257 sample grievances, IDs (`SYN-XXXX`), and resolution summaries were authored synthetically for portfolio demonstration. No real veteran data is stored or used.
            - **Demo Labels Only:** Category names and queue labels are illustrative triage buckets and do not represent official DIAV or Ministry of Defence classification procedures.
            - **No Eligibility or Entitlement Decisions:** The prototype only organizes incoming text and surfaces similar resolved examples. It never adjudicates benefit eligibility, pension calculations, or grievance outcomes.
            - **Privacy Boundary (Local Storage & Pattern Limits):** Local SQLite persistence (`data/review_log.db`) saves the masked text and any reviewer notes entered in the form. Regex masking only strips common demo patterns (emails, phone numbers, 12-digit IDs, PAN, labeled PPO/service numbers, and explicit `My name is ...` phrases)—it is **not** a guarantee that real personal information will be removed. Keep all inputs and reviewer notes synthetic-only.
            - **Weak Categories & Known Failures:** The classifier is **not** uniformly reliable across all grievance types. Under scenario-grouped CV, `Other or needs review` has low recall (`0.320`, F1 `0.381`) because unseen out-of-scope topics lack shared keywords, and `Employment, resettlement, or training` has lower recall (`0.533`, F1 `0.627`) due to diverse sub-topics. Overlapping inputs (e.g., an ECHS bill complaint about a closed ticket) can also misroute to the domain queue (`STR-07`), which is why human review is mandatory.
            """
        )


if __name__ == "__main__":
    main()
