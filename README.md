# Tata Play Subscriber Retention & Support Copilot

## Overview
This repository implements an end-to-end **Subscriber Retention & Support Copilot** across four connected stages:
- **Part A (`part_a.py`, `sql/queries.sql`):** Audits raw CSV exports, standardizes messy categorical/numeric fields without pre-split imputation, and loads clean tables into `data/tataplay.db`.
- **Part B (`features.py`, `part_b.py`):** Builds leak-free subscriber features as of `2026-03-31`, evaluates models with stratified 3-way splits and 5-fold cross-validation, optimizes classification thresholds by business cost (INR 1,200 false negative vs. INR 300 false positive), and exports `outputs/churn_model.joblib` and `outputs/test_scores.csv`.
- **Part C (`part_c.py`):** Segments all 2,400 subscribers via K-Means, diagnoses viewing collinearity, trains regularized next-cycle spend models (Ridge/Lasso), and ranks test subscribers by expected revenue at risk (`outputs/retention_priority.csv`).
- **Part D (`llm_client.py`, `part_d_tasks.py`, `copilot.py`):** Implements an exponential-backoff chat API client, zero-/few-shot ticket classifiers, Pydantic-validated ticket extraction with self-correction retries, a ChromaDB cosine policy RAG assistant (using Chroma's built-in `ONNXMiniLM_L6_V2` embedding function for `all-MiniLM-L6-v2`), and an automated Retention Brief Copilot (`outputs/retention_briefs.jsonl`).

*(Verified on Python 3.11 using `pandas`, `numpy`, `scikit-learn`, `joblib`, `pydantic`, `langchain-core`, and `chromadb` with `ONNXMiniLM_L6_V2`.)*

---

## Reproduce
Run these commands in order from a clean clone at the repository root:

```bash
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

python generate_data.py
python part_a.py
python part_b.py
python part_c.py
python part_d_tasks.py
python copilot.py

```

---

## Part A — Data Foundation: Audit, Clean, Store, Query

 1. Raw Data Audit
- `subscribers.csv`:
2,415 rows × 17 columns; 15 exact duplicate rows; 2,400 distinct `subscriber_id`; 99 blank `age` (4.10%); 6 `age` values outside `[10, 100]`; 116 blank `payment_mode` (4.80%); 22 distinct raw `city` spellings; 6 distinct raw `auto_renew` spellings; 516 blank `next_cycle_recharge_inr` (21.37%). All other columns had 0 missing values.
- `recharges.csv`:
- 13,055 rows × 6 columns; 60 exact duplicate rows; 12,995 distinct `recharge_id`; 366 non-plain-numeric `amount_inr` entries (prefixed with `"INR "`); 6 distinct raw `status` spellings; 10 orphan rows whose `subscriber_id` does not exist in `subscribers.csv`. Zero missing (`NaN`) cells in raw columns.

 2. Cleaning Rules & Leakage Prevention
No missing values (`age`, `payment_mode`, `next_cycle_recharge_inr`) were filled in Part A so that imputation statistics are learned exclusively on the Part B training split without test-set leakage.

| Table | Cleaning Rule | Rows / Values Changed |
| :--- | :--- | :--- |
| `subscribers.csv` | Drop exact duplicate rows | 15 rows removed (2,400 remain) |
| `subscribers.csv` | Trim whitespace, lowercase, and map `city` aliases (`Madras`, `Bombay`, `Bangalore`, `New Delhi`, `Hyd`, `Calcutta`) to 7 canonical cities | Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156 |
| `subscribers.csv` | Map `auto_renew` (`Y`/`yes`, `N`/`no`) to `Yes` / `No` | No 1,355 / Yes 1,045 |
| `subscribers.csv` | Replace `age < 10` or `age > 100` with `NaN` | 6 values nullified (104 missing `age`, 114 missing `payment_mode` remain; 514 churned = 21.42%) |
| `recharges.csv` | Drop exact duplicates and remove orphan `subscriber_id` rows | 60 duplicates + 10 orphans removed (12,985 remain) |
| `recharges.csv` | Lowercase `status` | `success`: 11,442, `failed`: 1,422, `pending`: 121 |
| `recharges.csv` | Parse `amount_inr` as integer; rebuild non-numeric strings from subscriber's `monthly_recharge_inr` | 364 amounts rebuilt; total successful recharge amount = **INR 6,457,573** |

 3. SQL Query Results (`sql/queries.sql` on `data/tataplay.db`)

Q1 — Revenue by Plan (Successful Recharges)**

| Plan Name | Total Revenue (INR) | Avg Recharge (INR) | Distinct Subscribers |
| :--- | ---: | ---: | ---: |
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

(Confirmed with pandas `groupby`: `Premium` = 1,471,199 / 860.35 / 339.)

Q2 — Subscribers Without Successful Recharges:** **76 subscribers**, of whom **68** have `tenure_months = 0`. An `INNER JOIN` only returns rows where the join key matches on both sides, so subscribers with zero successful recharge rows have no matching partner in `recharges` and are silently dropped from the output.

Q3 — Within-City Spend Ranking:** Subscribers with `RANK() = 1`: Bengaluru **10**, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4 (`ROW_NUMBER() = 1` is always 1 per city).

| City | Subscriber ID | Total Spend (INR) | `RANK()` | `DENSE_RANK()` | `ROW_NUMBER()` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Kolkata | TP00074 | 6,876 | 1 | 1 | 1 |
| Kolkata | TP00917 | 6,876 | 1 | 1 | 2 |
| Kolkata | TP00143 | 6,582 | 3 | 2 | 3 |
| Kolkata | TP01355 | 6,582 | 3 | 2 | 4 |

To return "the top spender per city" without arbitrarily dropping tied co-leaders, use `RANK()` (or `DENSE_RANK()`, which gives the identical rank-1 set), whereas `ROW_NUMBER()` forces an arbitrary tie-break to return only one subscriber and `DENSE_RANK()` would later mislabel third-place spenders as rank 2.

**Q4 — Running Total for `TP00010`:** **5** successful recharge rows, ending at a cumulative total of INR 2,490.

---

Part B — Churn Prediction You Can Trust

1. Problem Framing & Class Balance
Overall churn rate: **514 of 2,400 subscribers (21.42%)**.

| Framing Question | Answer |
| :--- | :--- |
| What decision does the prediction drive? | Which subscribers receive a proactive retention intervention prior to their April 2026 billing cycle. |
| Who acts and what do they do differently? | The retention desk contacts flagged high-risk subscribers with targeted offers/setup calls instead of taking no proactive action. |
| Exact target column | `churned` (`1` = cancelled in April 2026, `0` = retained). |
| Target type | Binary category (`0` / `1`). |
| Cost of a wrong prediction | False negative (missing a churner) costs **INR 1,200** in lost revenue; false positive (offering a deal to a stayer) costs **INR 300**. |

### 2. Feature Engineering, Split Discipline & Leakage Proof
- **Recharge features as of `2026-03-31`:** `n_success_6m`, `n_failed_6m`, and `recency_days` (missing for **76** subscribers with zero successful recharges).
- 3-Way Stratified Split:** Train = **1,440** rows (**308** churners), Validation = **480** rows (**103** churners), Test = **480** rows (**103** churners). The **training set** fits imputers, scalers, encoders, and model parameters; the **validation set** compares models, tunes hyperparameters, and selects the cost-optimal alert threshold; and the **test set** is locked away until the very end for a single unbiased final evaluation.
- **Anti-Leakage Order of Operations:** No imputer, scaler, encoder, or threshold search ever saw validation or test rows during fitting: `train` fit preprocessing and CV models $\rightarrow$ `val` selected thresholds and chose the winning model $\rightarrow$ `test` was scored once at the end.
- **Leakage Columns Excluded:** `closure_request_logged` (recorded while the subscriber is leaving inside the label window) and `next_cycle_recharge_inr` (known only after the next cycle completes). Adding them to `RandomForestClassifier(n_estimators=100, random_state=42)` inflates validation accuracy to **0.983** and F1 to **0.961** (versus **~0.82** accuracy and **~0.51** F1 without leakage). That leaky model could never be shipped because neither feature exists before the cancellation event we need to predict, so live inference would fail or receive missing values.

3. Preprocessing & Overfitting Analysis
- Leak-free `ColumnTransformer` (fit on `X_train` only):** Produces **31** output columns (12 numeric + 19 one-hot categorical), with zero missing values remaining. Learned training median `age` = 38.0; training scaler mean `tenure_months` = 22.65 vs. full-dataset mean 22.46 (they differ because the 1,440-row training sample is a random subset rather than all 2,400 rows).
- **Validation Benchmarks:
  - Majority-class baseline: accuracy 0.785, churn F1 **0.000**.
  - Default `LogisticRegression(max_iter=1000)`: accuracy **0.833**, precision **0.646**, recall **0.495**, F1 *0.560**.
  - Unrestricted `DecisionTreeClassifier`: train accuracy **1.000**, validation F1 **~0.46**.
  - Default `RandomForestClassifier`: train accuracy **1.000**, validation F1 **~0.51**.
- **Decision Tree Depth Sweep (`max_depth` 1 to 10):** Training accuracy climbs monotonically from **0.815** (depth 1) to **0.957** (depth 10), while validation F1 peaks around depth 6 (**~0.545**) before declining to **~0.44** at depth 10. The widening gap between rising training accuracy and falling validation F1 proves overfitting: a greedy tree keeps splitting on training-set noise once genuine signal is exhausted.

### 4. Cross-Validation, Threshold Optimization & Final Test Evaluation
- **5-Fold Stratified Grid Search (Training Set Only):**
  - `LogisticRegression` (5 candidates, 25 fits): best `C=100`, CV F1 = **0.507** (`std = 0.035`).
  - `RandomForestClassifier` (**45** parameter combinations, **225** model fits): best `max_depth=8, max_features=5, n_estimators=100`, CV F1 = **0.434** (`std = 0.060`).
  - Logistic Regression is more consistent across folds (`std 0.035` vs. `0.060`), which matters because lower variance guarantees predictable performance when deployed on unseen future cohorts.
- **Validation Threshold Search & Model Selection:**
  - Tuned Random Forest: optimal validation threshold = **0.30**, validation cost = **INR 51,900**.
  - Tuned Logistic Regression: optimal validation threshold = **0.20**, validation cost = **INR 56,400**.
  - **Selected Model (by lower validation cost): Tuned Random Forest (`threshold = 0.30`).** While Logistic Regression offers simpler linear log-odds coefficients for explaining individual drivers to the retention desk, Random Forest captures non-linear interactions (such as high support calls combined with manual renewal) and achieves a **INR 4,500** lower expected cost on the validation set. Its top feature importances still provide clear, actionable explanations for retention agents.

| Policy / Model (Test Set, $n=480$) | TN | FP | FN | TP | Precision | Recall | F1 | Total Cost (INR) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No Action | 377 | 0 | 103 | 0 | 0.000 | 0.000 | 0.000 | 123,600 |
| Offer Everybody | 0 | 377 | 0 | 103 | 0.215 | 1.000 | 0.353 | 113,100 |
| **Selected Random Forest (`t=0.30`)** | **311** | **66** | **29** | **74** | **0.529** | **0.718** | **0.609** | **54,600** |
| Tuned Logistic Regression (`t=0.20`) | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 |

*(Selected Random Forest achieves recall **0.718** $\ge 0.55$, F1 **0.609** $\ge 0.50$, and cost **INR 54,600** = **44.2%** of the no-action cost.)*

- **Feature Drivers:**
  - Top 5 Random Forest features: `num__support_calls_90d` (**~0.20** — frequent recent complaints strongly signal imminent cancellation), `num__recency_days` (**~0.09** — longer gaps since the last successful payment indicate disengagement), `num__tenure_months` (**~0.08** — newer subscribers churn at much higher rates), `num__hours_watched_per_week`, and `cat__auto_renew_No`.
  - Logistic Regression coefficient signs: `support_calls_90d` (**+1.07**, more calls raise churn odds), `tenure_months` (**−0.51**, longer tenure lowers churn odds), `n_failed_6m` (**+0.21**, payment failures increase churn risk).
  - Persisted `outputs/churn_model.joblib` (verified exact reload match) and `outputs/test_scores.csv` (480 rows).
 
  - ---

## Part C — Segments, Spend Model and Revenue at Risk

### 1. K-Means Clustering & Segment Profiles (`K = 4`)

| $K$ | Inertia | Silhouette Score |
| :---: | ---: | ---: |
| 2 | 3,728.2 | 0.420 |
| 3 | 2,813.0 | 0.346 |
| **4** | **2,193.9** | **0.340** |
| 5 | 1,781.1 | 0.343 |
| 6 | 1,502.5 | 0.344 |
| 7 | 1,292.8 | 0.364 |
| 8 | 1,191.4 | 0.336 |

Increasing $K$ always reduces inertia because adding centroids shrinks the distance from points to their nearest center (reaching 0 when $K=N$), while $K=2$ scores highest on silhouette simply by splitting high-spend/high-usage users from low-spend/low-usage users into two coarse halves. Neither metric alone picks $K$ because minimizing inertia overfits into tiny micro-clusters and $K=2$ hides actionable distinctions between tenured mid-tier families and brand-new churn-prone subscribers; **$K=4$** sits cleanly at the elbow bend while separating four distinct business personas.

| Segment Name | Size | Mean Tenure (mo) | Mean Hours/Wk | Mean Monthly Recharge (INR) | Churn Rate | Recommended Action |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **At-Risk** | 784 | 6.3 | ~14.8 | ~455 | ~33.0% | Proactive onboarding check-in & auto-renew incentive |
| **Premium** | 480 | ~35.2 | ~34.0 | ~942 | ~11.0% | Priority 24-hour technician SLA & VIP loyalty perks |
| **Loyal Core** | 593 | ~32.5 | ~21.2 | ~518 | ~12.5% | Multi-month renewal bundles & HD pack cross-sell |
| **Budget Casual** | 543 | ~21.0 | ~7.2 | ~276 | ~22.5% | Low-cost regional add-on trials to boost engagement |

*(Note: Cluster IDs `0..3` are unordered nominal labels assigned by initialization; only the profiled segment attributes carry business meaning.)*

- **Hand Assignment Check:** Scaling `[tenure=4, hours=15, recharge=520]` with the fitted `StandardScaler` places it closest to the **At-Risk** centroid at Euclidean distance **~0.15** (next nearest centroid at **~1.7**), matching `kmeans.predict()` identically. Saved to `outputs/segments.csv`.

### 2. Collinearity & Next-Cycle Spend Model
- **Viewing Pairs with $|r| > 0.9$:** `hours_watched_per_week`–`hd_hours_per_week` (**0.979**), `hours_watched_per_week`–`sports_hours_per_week` (**0.947**), `hours_watched_per_week`–`channels_watched` (**0.938**), `hd_hours_per_week`–`sports_hours_per_week` (**0.927**), and `hd_hours_per_week`–`channels_watched` (**0.921**). (`sports_hours_per_week`–`channels_watched` = **0.891** is below 0.90.)
- **Regression Comparison (1,508 train / 378 test retained subscribers):**
  - `LinearRegression`: Test $R^2 \approx \mathbf{0.993}$, MAE $\approx \mathbf{20}$, RMSE $\approx \mathbf{25}$.
  - `Ridge` (`best alpha = 0.01`): CV $R^2 \approx \mathbf{0.993}$, Test $R^2 \approx \mathbf{0.993}$, MAE $\approx \mathbf{20}$, RMSE $\approx \mathbf{25}$.
  - `Lasso` (`best alpha = 0.1`): CV $R^2 \approx \mathbf{0.993}$, Test $R^2 \approx \mathbf{0.993}$, MAE $\approx \mathbf{20}$, RMSE $\approx \mathbf{25}$.
- **Lasso Zeroed Features:** `tenure_months`, `hours_watched_per_week`, and `channels_watched`. Because `hours_watched_per_week` and `channels_watched` are over 93% collinear with `hd_hours_per_week` and `sports_hours_per_week`, L1 regularization shrinks the redundant predictors to exactly zero once HD and sports hours already capture the spending signal.
- **Coefficient Stability Across 5 × 80% Subsamples (`ddof=0`):** Population standard deviation of the standardized `hours_watched_per_week` coefficient is **~1.95** for OLS vs. **~0.90** for `Ridge(alpha=30)`. Because collinear features trade weight unpredictably across small data perturbations, individual OLS weights should never be interpreted causally without regularization.

### 3. Revenue at Risk (`outputs/retention_priority.csv`)
- Scoring all 480 test subscribers with the best Ridge spend model and ranking by `churn_probability * predicted_next_recharge_inr` yields the top 15 at-risk subscribers saved in `outputs/retention_priority.csv` (**12 of 15 actually churned**, well above the 21.4% base rate).
- *Note:* Because this priority list is constructed from held-out test-set subscribers whose April 2026 outcomes are already recorded, it illustrates the operational ranking workflow rather than a prospective forward-looking evaluation.

---

## Part D — Support Copilot: Prompts, Validation, Retrieval, Retention Briefs

### 1. Reliable API Client (`llm_client.py`)
- Sets `Authorization: Bearer <key>` and `Content-Type: application/json`, targets `mock_llm.post` by default, and switches to `requests.post` against `LLM_API_URL` / `LLM_API_KEY` when `LLM_MODE=live` is set in the environment (no keys stored in code).
- **Verification Results:**
  - **(a)** Missing `Authorization` header returns **401**; invalid URL returns **404** (both raise immediately without retrying).
  - **(b)** `max_tokens=3` returns `finish_reason="length"` and logs a truncation warning.
  - **(c)** Asking `"What is my name?"` alone returns `"I do not know your name."`, whereas sending `"My name is Asha."` + assistant reply in `messages` returns `"Your name is Asha."` (confirming statelessness).
  - **(d)** 30 sequential calls after reset hit **3** HTTP `429` responses, recover via exponential backoff (`0.05s`, `0.10s`, `0.20s`), and complete in **33** total `post` calls.

### 2. Ticket Classification Prompts (`outputs/ticket_classification.csv`)

| Prompt Strategy | Valid Labels (of 146) | Correct (of 146) | Accuracy | Recovered 429s |
| :--- | ---: | ---: | ---: | ---: |
| Weak (`TICKET CLASSIFIER. Classify the ticket.`) | 0 | 0 | 0.00% | 18 |
| Strong Zero-Shot | 146 | 123 | 84.25% | 18 |
| **Few-Shot (13 examples)** | **146** | **142** | **97.26%** | **18** |

- **Error Analysis & Fix:** The 4 tickets misclassified by the few-shot prompt are the mixed-intent tickets that mention two topics in one sentence (e.g., requesting cancellation due to picture freezing, or noting signal status before asking for a refund). Adding explicit precedence rules in the system prompt ("classify by the primary action requested by the customer, ignoring background context") plus 2–3 mixed-intent few-shot examples resolves this ambiguity. Chain-of-thought prompting is worthwhile for multi-step policy arithmetic or complex root-cause reasoning, but unnecessary here because single-label ticket routing only needs a one-token label and extra reasoning tokens would inflate latency and cost.

### 3. Validated Structured Extraction (`outputs/ticket_extractions.jsonl`)
- **Pydantic Validation Checks:** `urgency="3"` coerces to integer `3`; `urgency=9` raises `ValidationError` on `urgency` (`less_than_equal`); `category="refund"` raises `ValidationError` on `category` (`literal_error`).
- **Full 150-Ticket Extraction Run:** **118** valid on first attempt, **28** valid after 1 self-correction retry, and **4** recorded as `manual_review` (the four unreadable `"..."` tickets), with **23** rate-limited responses recovered. Among the 32 first-attempt failures, **16** were non-JSON replies (12 wrapped in prose + 4 unreadable) and **16** were valid JSON violating schema constraints (6 with `urgency=7`, 10 with an invalid category). Among the 146 valid records, **31** have `wants_refund=True` and **75** have `subscriber_id=null`. In production, `manual_review` tickets are routed to a human triage queue with the raw ticket text and validation log attached so agents can request clarification from the subscriber without blocking automated ingestion.

4. Retrieval-Augmented Policy Assistant (`outputs/rag_eval.csv`)
- **Embedding Model Used: ChromaDB's built-in `ONNXMiniLM_L6_V2()` (`all-MiniLM-L6-v2` ONNX runtime) in an in-memory `chromadb.Client()` collection configured with cosine distance (`metadata={"hnsw:space": "cosine"}`).
- **Chunking (`size=400, overlap=60`): 13 chunks total (`cancellation_policy.txt`: 2, `plan_change_policy.txt`: 3, `recharge_and_refund_policy.txt`: 3, `retention_offers_policy.txt`: 3, `technical_support_policy.txt`: 2).
- Retrieval Evaluation:
  - Answerable questions (12): Top-3 file hits = 12/12, Top-1 file hits = 12/12, Top-1 similarity range = 0.334 to 0.637** (mean ~0.51).
  - Unanswerable questions (4): Top-1 similarities = 0.069, −0.047, 0.295, 0.304.
  - Keyword baseline (stop-word-filtered overlap): Top-1 accuracy = 9/12. Semantic embeddings outperform keyword matching because subscribers use synonyms ("cheaper pack", "top-up money", "engineer") that differ from the exact policy wording ("downgrade", "recharge", "technician"). Among the four unanswerable questions, *"Does the company offer a student discount?"* (**0.304**) comes closest to the answerable range because *"discount"* and *"offer"* overlap heavily with `retention_offers_policy.txt`.
- Calibration & Grounding (`threshold = 0.32`):** The separation window between the highest unanswerable score (`0.304`) and lowest answerable score (`0.334`) is thin (**~0.030**), meaning minor embedding build variations could shift borderline queries. With `threshold = 0.32`, **12/12** grounded answers contain the expected policy fact and **4/4** unanswerable questions return `"I don't have enough information to answer that."`, whereas the ungrounded prompt fabricates the same confident hallucinated answer across all 16 questions.
- **Chunk Size Experiment (`size=200, overlap=30`):** Produces **25** chunks; the expected fact appears in the top-3 retrieved chunks for **11/12** questions and in **8/12** grounded answers (vs. **12/12** and **12/12** at `400/60`). Smaller 200-character chunks split conditions away from their remedies across chunk boundaries and strip surrounding context needed for accurate semantic retrieval.

5. Retention Copilot Briefs (`outputs/retention_briefs.jsonl`)
- All **15 of 15** priority subscribers produced valid, consistency-checked `RetentionBrief` JSON records citing `retention_offers_policy.txt`: **13 High** risk and **2 Medium** risk subscribers (**4** auto-renew setup call + 7-day grace extension, **4** 15% loyalty discount for 3 recharges, **5** free add-on pack for 2 months, and 2 `"No retention offer applies"`).

| Risk Band | Condition | Policy-Mandated Action | Policy Source |
| :--- | :--- | :--- | :--- |
| `High` | `failed_recharges_6m >= 3` | Auto-renew setup call + 7-day grace extension | `retention_offers_policy.txt` |
| `High` | `failed_recharges_6m < 3` and `tenure_months >= 12` | 15% loyalty discount on next 3 recharges | `retention_offers_policy.txt` |
| `High` | `failed_recharges_6m < 3` and `tenure_months < 12` | Free add-on pack for 2 months | `retention_offers_policy.txt` |
| `Medium` / `Low` | Any | No retention offer applies | `retention_offers_policy.txt` |
---
 Limitations and Next Steps
1. **Synthetic Dataset & Single Snapshot Window:** All subscriber histories, ticket texts, and churn labels come from a single deterministic snapshot (`2026-03-31`) rather than multi-month rolling cohorts, so seasonal effects (such as IPL sports surges or monsoon signal outages) are not modeled over time. *Next step:* Retrain and validate on rolling monthly windows using temporal out-of-time splits.
2. **Offline Deterministic Mock LLM:** Part D relies on `mock_llm.py` for deterministic grading rather than live LLM inference, which hides real-world prompt sensitivity, latency jitter, and token pricing trade-offs. *Next step:* Benchmark the exact same LangChain/Pydantic pipelines against a live hosted model (`LLM_MODE=live`) on noisy customer transcripts.
3. **Retrospective Test-Set Priority List:** `outputs/retention_priority.csv` ranks held-out test subscribers whose April 2026 churn outcomes are already known, which demonstrates the scoring formula rather than measuring real campaign lift. *Next step:* Run a randomized A/B holdout trial on active subscribers to measure true incremental retention uplift and ROI.
4. **Narrow Retrieval Rejection Margin (`~0.03`):** The gap between the highest unanswerable similarity (`0.304`) and lowest answerable similarity (`0.334`) is thin, risking false refusals or hallucinations on out-of-scope policy questions. *Next step:* Expand the policy corpus with explicit FAQ negative examples, add a cross-encoder reranker, and introduce human-in-the-loop logging for queries scoring between `0.25` and `0.40`.
