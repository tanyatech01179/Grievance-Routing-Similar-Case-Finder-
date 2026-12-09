# Grievance Routing and Similar-Case Finder (Portfolio Prototype)

> **IMPORTANT NOTICE — SYNTHETIC DATA & PORTFOLIO DEMO ONLY**
>
> - All **257 cases**, identifiers (`SYN-XXXX`), resolution summaries, and test queries in this repository are **100% synthetic** (`is_synthetic=True`). No real veterans, personal details, phone numbers, pension IDs, medical details, or real grievances are included.
> - All category names and queue labels (`Pension Review`, `Healthcare Support`, etc.) are **portfolio-demo labels**, **not** official DIAV (Directorate of Indian Army Veterans) or government classification/routing rules.
> - This prototype **only suggests how to organize incoming text**. It does **not** verify eligibility, determine benefits, judge grievance validity, or connect to any live government system. Every suggestion requires human review.

---

## What the Prototype Does

Given a synthetic grievance description, the system runs a four-stage, human-in-the-loop triage pipeline:

```text
Sample Grievance Input
        │
        ▼
[1] Privacy & Text Cleanup (src/privacy.py)
    - Normalizes Unicode/whitespace; masks common demo PII/ID patterns
        │
        ├──────────────────────────────┐
        ▼                              ▼
[2] Category Classifier          [3] Similar-Case Retriever
    (src/classifier.py)              (src/retriever.py)
    - Word+Char TF-IDF + LogReg      - Cosine similarity over
    - Returns top category,            resolved synthetic cases ONLY
      confidence, margin,            - Returns top 3 matches with
      alternatives, and key terms      scores & resolution summaries
        │                              │
        └──────────────┬───────────────┘
                       ▼
[4] Cautious Demo Router (src/router.py)
    - Translates category -> demo queue
    - Holds low-confidence (< 0.36) or close-tie (margin < 0.06)
      inputs in "Needs Human Review"
                       │
                       ▼
[5] Human Reviewer UI & Local SQLite Log (app.py, src/storage.py)
    - Accept, Change Category/Queue, or Reject / Mark Uncertain
```

Separating **prediction** (`classifier.py`), **similarity search** (`retriever.py`), and **routing rules** (`router.py`) makes it transparent what the statistical model estimates versus what the prototype's deterministic routing table does.

---

## Quickstart & Reproducible Commands

```bash
# 1. Install dependencies (Python 3.10+ recommended)
pip install -r requirements.txt

# 2. (Optional) Regenerate the synthetic dataset & category dictionary
python -m src.build_dataset

# 3. Run the 5-fold scenario-grouped evaluation, retrieval benchmarks, stress suite, and plots
python -m src.evaluate

# 4. Run the reproducible CLI demo on benchmark, PII-masked, and out-of-scope examples
python demo.py

# 5. Run automated unit & integration tests
python -m unittest discover -s tests -v

# 6. Launch the interactive Streamlit reviewer interface
streamlit run app.py
```

---

## Category Data Dictionary (Portfolio-Demo Labels)

All 8 categories are defined in [`src/categories.py`](src/categories.py) and exported to [`data/category_dictionary.json`](data/category_dictionary.json).

| Demo Category | Demo Queue | What Belongs | What Does Not Belong |
|---|---|---|---|
| `Pension or payment query` | `Pension Review` | Monthly service pension delays, OROP arrears, PPO pay-band/service-length mismatches, life certificate payment holds, disability element, commutation restoration | Family pension after demise, non-pension welfare grants, meta-complaints purely about ticket handling |
| `Family pension or next-of-kin query` | `Pension Review` | Delayed widow/dependent family pension, transfer after veteran's demise, spouse NOK endorsement on PPO, enhanced/special family pension, Lifetime Arrears (LTA) | Living veteran's own service pension, non-medical welfare grants |
| `Healthcare or ECHS query` | `Healthcare Support` | ECHS 64KB smart cards, empanelled hospital cashless refusals, medical bill reimbursement delays, polyclinic medicine stockouts, specialist referrals | Disability percentage purely for pension pay, non-medical hardship grants |
| `Records or documentation` | `Records Review` | Duplicate discharge books, DOB/name spelling corrections, Part II order extracts, ZSB ESM identity cards, CSD card record stamps, Release Medical Board archive copies | Monthly pension disbursement delays, ECHS medical treatment issues |
| `Welfare or financial assistance` | `Welfare Assistance Desk` | Children education scholarships, daughter marriage grants, non-pensioner penury grants, mobility aid subsidies, disaster/funeral/distress grants | Regular monthly service or family pension, ECHS hospital reimbursements |
| `Employment, resettlement, or training` | `Transition Support` | Military-to-civilian trade equivalency, DGR resettlement courses, ESM job quota verification, security agency sponsorship, re-employed pay fixation | Record corrections unrelated to employment, household welfare grants |
| `Grievance about an existing service request` | `Case Follow-Up Queue` | Prior tickets closed without action, unanswered reminders, tickets ping-ponging across offices, contradictory replies, portal attachment errors | First-time domain queries without a prior ticket-handling complaint |
| `Other or needs review` | `Needs Human Review` | Very short vague inputs, non-veteran civic queries, multi-department bundles spanning 3+ queues, garbled fragments | Clear primary domain grievances matching one of the 7 specific categories |

---

## Dataset & Leakage-Free Evaluation Design

- **Synthetic Dataset (`data/synthetic_grievances.json`, `data/synthetic_grievances.csv`):** 257 synthetic cases across **78 distinct `scenario_group`s** (`242` marked `resolved` and `15` marked `pending_demo`). Category sizes range intentionally from `25` to `41` cases to reflect class imbalance.
- **No Scenario Leakage:** Both classifier and retrieval cross-validation use `StratifiedGroupKFold(n_splits=5)` grouped by `scenario_group`. All paraphrases of a given scenario stay together in either train or test, preventing inflated scores from near-duplicate phrasing.
- **Resolved-Only Retrieval Index:** During both cross-validation and inference, `SimilarCaseRetriever` strictly indexes only training cases where `status == "resolved"` (`pending_demo` and held-out test cases never enter the search index).

![Synthetic Dataset Distribution](assets/category_distribution.png)

---

## Actual Evaluation Results (Synthetic Data Only)

All results below are computed by [`src/evaluate.py`](src/evaluate.py) and saved in [`reports/eval_results.json`](reports/eval_results.json) and [`reports/stress_test_results.json`](reports/stress_test_results.json).

### 1. Classifier Comparison (5-Fold Scenario-Grouped CV, `n = 257`)

Cautious routing defaults: `confidence_threshold = 0.36`, `min_margin_threshold = 0.06`.

| Model | Macro F1 | Weighted F1 | Accuracy | Flagged `Needs Human Review` |
|---|---:|---:|---:|---:|
| **Word+Char TF-IDF + Logistic Regression (Default)** | **0.7833** | **0.7977** | **0.8093** | 107 / 257 (41.63%) |
| Word TF-IDF (1–2) + Logistic Regression | 0.7727 | 0.7867 | 0.7977 | 121 / 257 (47.08%) |
| Word+Char TF-IDF + Calibrated LinearSVC | 0.7634 | 0.7778 | 0.7899 | 35 / 257 (13.62%) |
| Dense LSA (`TruncatedSVD`) + Logistic Regression | 0.7527 | 0.7708 | 0.7899 | 43 / 257 (16.73%) |

*Note on abstention rate:* Raw 8-class multinomial Logistic Regression on L2-normalized TF-IDF features produces softer probabilities (mean confidence ~0.47) than Platt-scaled `CalibratedClassifierCV(LinearSVC)` (mean confidence ~0.63). When an entire scenario group is unseen in grouped CV, `tfidf_hybrid_logreg` conservatively holds ~42% of held-out cases for human review rather than silently guessing.

### 2. Per-Category Metrics (`tfidf_hybrid_logreg`) — Including Weak Categories

| Category | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Family pension or next-of-kin query | 0.900 | 0.973 | 0.935 | 37 |
| Grievance about an existing service request | 0.920 | 0.885 | 0.902 | 26 |
| Welfare or financial assistance | 0.829 | 0.967 | 0.892 | 30 |
| Healthcare or ECHS query | 0.861 | 0.861 | 0.861 | 36 |
| Records or documentation | 0.800 | 0.875 | 0.836 | 32 |
| Pension or payment query | 0.771 | 0.902 | 0.832 | 41 |
| **Employment, resettlement, or training** | **0.762** | **0.533** | **0.627** | 30 |
| **Other or needs review** | **0.471** | **0.320** | **0.381** | 25 |

**Candid assessment of weak categories:** The classifier is **not uniformly reliable across all grievance types**.
- `Other or needs review` has low recall (**0.320**, F1 **0.381**) because it is an open-set catch-all (civic bills, property disputes, vague notes, multi-domain bundles): held-out scenario groups share little vocabulary with training examples. In practice, out-of-scope inputs are caught more reliably by the **confidence threshold** (`STR-10` got `0.19` confidence and was routed to `Needs Human Review`) than by predicting the `Other` class directly.
- `Employment, resettlement, or training` has lower recall (**0.533**, F1 **0.627**) because its scenarios span diverse civilian contexts (bank re-employment pay fixation, driving permits, security agencies, entrepreneurship loans) that overlap lexically with `Records` or `Pension`.

![Confusion Matrix and Model Comparison](assets/confusion_matrix.png)
![Classifier and Retrieval Comparison](assets/model_comparison.png)

### 3. Similar-Case Retrieval Evaluation

We report **two complementary retrieval evaluations**:

#### A. Broad Category Consistency (5-Fold Grouped CV, Resolved Train Cases Only)
Measures whether a retrieved resolved training case shares the held-out query's broad category. *Limitation: category consistency alone does not verify whether a reviewer would consider the specific sub-issue genuinely helpful.*

| Method | Recall@1 | Recall@3 | MRR@3 | MRR@10 |
|---|---:|---:|---:|---:|
| Word+Char TF-IDF Cosine | 0.5603 | **0.8093** | 0.6764 | 0.7021 |
| Dense LSA (`TruncatedSVD`) Cosine | **0.6031** | **0.8093** | **0.6984** | **0.7227** |

#### B. Human-Labeled Sub-Issue Relevance (`data/retrieval_relevance_set.json`, 12 Unseen Queries)
To test whether retrieved cases match the **specific sub-issue** (e.g., matching *life-certificate sync hold* rather than an unrelated *commutation recovery* case in the same category), 12 unseen synthetic queries were hand-labeled with graded relevance (`2` = exact sub-issue match, `1` = helpful fallback payment/ticket hold, `0` = irrelevant):

| Method | Recall@3 (Any) | Strict Sub-Issue Recall@3 | Precision@3 | MRR@3 | nDCG@3 |
|---|---:|---:|---:|---:|---:|
| **Word+Char TF-IDF Cosine** | **1.0000** | **1.0000** | **0.6667** | **0.9583** | **0.7072** |
| Dense LSA (`TruncatedSVD`) Cosine | **1.0000** | **1.0000** | 0.6389 | **0.9583** | 0.6944 |

While an exact sub-issue match appeared in the top 3 for all 12 benchmark queries (`MRR@3 = 0.9583`), `Precision@3 = 0.6667` shows roughly 1 in 3 top-3 slots still surfaces a less relevant neighbor—reinforcing why human reviewers inspect the returned summaries rather than relying blindly on rank scores.

### 4. Stress-Test Suite Error Analysis (`data/stress_test_cases.json`)

On 12 difficult edge cases: **9/12** matched the expected category exactly, and **11/12** were either matched or safely held in `Needs Human Review`.

- **Worked well:** Prompt benchmark (`STR-01`, conf `0.81` -> `Family pension` / `Pension Review`), 3-word medical query (`STR-02`, conf `0.82`), heavy spelling errors (`STR-04` *"penshion... mnths... certficate"*, `STR-05` *"hospitl denid cashles treatmnt"*), negated pension phrase (`STR-08` *"Non-pensioner elderly widow..."* -> `Welfare`), out-of-scope router complaint (`STR-10`, conf `0.19` -> `Needs Human Review`), and PII-embedded input (`STR-11`, masked all 4 PII types then predicted `Family pension` at `0.90`).
- **Held cautiously:** Acronym-dense query `STR-12` (*"NOK LTA & OROP arrear pending in SPARSH post demise"*) had low confidence (`0.28`) and was held in `Needs Human Review`.
- **Where the model failed (`STR-07`):** *"My ECHS reimbursement claim ticket was wrongly closed as resolved without paying my hospital bill."* was misclassified as `Healthcare or ECHS query` (conf `0.51`) instead of `Grievance about an existing service request`, because domain tokens (`ECHS`, `reimbursement`, `hospital`, `bill`) outweighed ticket-meta tokens (`ticket`, `closed`, `resolved`).

---

## Privacy Boundary & System Limitations

1. **Privacy Boundary (Demo Only):** `src/privacy.py` normalizes formatting and masks common demo patterns (emails, phone numbers, PAN, 12-digit IDs, labeled PPO/service/ticket IDs, sample `[CASE-...]` tags, and explicit `My name is ...` phrases). **This is a demonstration of privacy-aware preprocessing—not a guarantee that real personal information will be removed.**
2. **Local Persistence:** `src/storage.py` saves `masked_text` and any free-text `reviewer_notes` locally in `data/review_log.db` (SQLite). Do **not** enter real personal data in either the grievance box or reviewer notes; keep all demo use strictly synthetic.
3. **Portfolio-Demo Labels Only:** Categories and queue names are illustrative placeholders, not DIAV's or any agency's official routing rules.
4. **No Adjudication:** The system never evaluates entitlement, benefit amounts, medical claims, or grievance validity, and has zero external/government integrations.
5. **Lexical Scope:** Without a pretrained neural encoder, rare acronyms or multi-topic overlaps (`STR-07`, `STR-12`) can confuse bag-of-n-grams weights, making human confirmation essential.

---

## Project Structure

```text
├── app.py                              # Streamlit reviewer workspace & dashboards
├── demo.py                             # CLI pipeline demo
├── requirements.txt                    # Python dependencies
├── README.md                           # Documentation, evaluation, and limitations
├── assets/                             # Generated evaluation & distribution plots
├── data/
│   ├── category_dictionary.json        # Exported category definitions & queue map
│   ├── retrieval_relevance_set.json    # 12-query human-labeled sub-issue benchmark
│   ├── stress_test_cases.json          # 12 difficult/edge-case test prompts
│   ├── synthetic_grievances.csv        # 257 synthetic cases (CSV)
│   └── synthetic_grievances.json       # 257 synthetic cases (JSON)
├── reports/
│   ├── eval_results.json               # Classifier, retrieval & human-benchmark JSON
│   └── stress_test_results.json        # Stress-test predictions & error analysis JSON
├── src/
│   ├── build_dataset.py                # Deterministic synthetic dataset generator
│   ├── categories.py                   # 8 demo categories & queue routing map
│   ├── classifier.py                   # 4 sklearn models + per-prediction explanations
│   ├── evaluate.py                     # Scenario-grouped CV, retrieval & stress eval
│   ├── pipeline.py                     # End-to-end orchestration
│   ├── privacy.py                      # Formatting cleanup & regex PII masking
│   ├── retriever.py                    # Resolved-only TF-IDF & LSA cosine search
│   ├── router.py                       # Confidence/margin cautious routing rules
│   └── storage.py                      # Local SQLite reviewer decision store
└── tests/
    └── test_pipeline.py                # 9 unit & integration tests
```
