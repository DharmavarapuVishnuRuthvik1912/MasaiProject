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
