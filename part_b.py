"""Part B — Churn Prediction You Can Trust."""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_features


CLEAN_DIR = os.path.join("data", "clean")
OUT_DIR = "outputs"
COST_FN = 1200  # missed churner
COST_FP = 300   # needless retention offer


def make_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    """Create leak-free preprocessing ColumnTransformer."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])


def eval_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute confusion matrix counts, classification metrics, and INR cost."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "cost_inr": int(COST_FN * fn + COST_FP * fp),
    }


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    subs = pd.read_csv(os.path.join(CLEAN_DIR, "subscribers.csv"))
    rech = pd.read_csv(os.path.join(CLEAN_DIR, "recharges.csv"))

    df = build_features(subs, rech)
    print(f"Class balance: {int(df['churned'].sum())} of {len(df)} ({df['churned'].mean()*100:.2f}%)")
    print(f"Missing recency_days: {int(df['recency_days'].isna().sum())}")

    # 3-way stratified split: 60% train (1440), 20% val (480), 20% test (480)
    idx_all = np.arange(len(df))
    y_all = df["churned"].values
    idx_temp, idx_test, y_temp, y_test = train_test_split(
        idx_all, y_all, test_size=0.20, stratify=y_all, random_state=42
    )
    idx_train, idx_val, y_train, y_val = train_test_split(
        idx_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42
    )

    df_train = df.iloc[idx_train].copy()
    df_val = df.iloc[idx_val].copy()
    df_test = df.iloc[idx_test].copy()

    print(
        f"Split sizes: train={len(df_train)} (churn={y_train.sum()}), "
        f"val={len(df_val)} (churn={y_val.sum()}), "
        f"test={len(df_test)} (churn={y_test.sum()})"
    )

    # Task 2(c): Leakage experiment
    leaky_num = NUMERIC_FEATURES + ["next_cycle_recharge_inr"]
    leaky_cat = CATEGORICAL_FEATURES + ["closure_request_logged"]
    leaky_rf = Pipeline([
        ("prep", make_preprocessor(leaky_num, leaky_cat)),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
    ])
    leaky_rf.fit(df_train[leaky_num + leaky_cat], y_train)
    leaky_preds = leaky_rf.predict(df_val[leaky_num + leaky_cat])
    print(
        f"Leakage RF (val): accuracy={accuracy_score(y_val, leaky_preds):.3f}, "
        f"F1={f1_score(y_val, leaky_preds):.3f}"
    )

    X_train = df_train[ALL_FEATURES]
    X_val = df_val[ALL_FEATURES]
    X_test = df_test[ALL_FEATURES]

    # Task 3: Preprocessing inspection (fit on training rows only)
    prep = make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    X_train_t = prep.fit_transform(X_train)
    learned_age_median = prep.named_transformers_["num"].named_steps["imputer"].statistics_[1]
    learned_tenure_mean = prep.named_transformers_["num"].named_steps["scaler"].mean_[0]
    full_tenure_mean = df["tenure_months"].mean()
    print(f"Preprocessed feature count: {X_train_t.shape[1]}")
    print(f"Learned median age (train): {learned_age_median:.1f}")
    print(
        f"Scaler mean tenure (train): {learned_tenure_mean:.2f} vs "
        f"full-data mean: {full_tenure_mean:.2f}"
    )
    assert not np.isnan(X_train_t).any(), "NaNs remain after preprocessing!"

    # Task 4: Baseline, simple models, and overfitting sweep
    maj_preds = np.zeros_like(y_val)
    print(
        f"Majority baseline (val): accuracy={accuracy_score(y_val, maj_preds):.3f}, "
        f"F1={f1_score(y_val, maj_preds, zero_division=0):.3f}"
    )

    lr_base = Pipeline([
        ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    lr_base.fit(X_train, y_train)
    lr_m = eval_predictions(y_val, lr_base.predict(X_val))
    print(
        f"Default LogisticRegression (val): acc={lr_m['accuracy']:.3f}, "
        f"prec={lr_m['precision']:.3f}, rec={lr_m['recall']:.3f}, F1={lr_m['f1']:.3f}"
    )

    dt_unres = Pipeline([
        ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
        ("clf", DecisionTreeClassifier(random_state=42)),
    ])
    dt_unres.fit(X_train, y_train)
    print(
        f"Unrestricted DecisionTree: train_acc={accuracy_score(y_train, dt_unres.predict(X_train)):.3f}, "
        f"val_F1={f1_score(y_val, dt_unres.predict(X_val)):.3f}"
    )

    rf_base = Pipeline([
        ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
    ])
    rf_base.fit(X_train, y_train)
    print(
        f"Default RandomForest: train_acc={accuracy_score(y_train, rf_base.predict(X_train)):.3f}, "
        f"val_F1={f1_score(y_val, rf_base.predict(X_val)):.3f}"
    )

    print("\nDecisionTree max_depth sweep:")
    for depth in range(1, 11):
        dt_d = Pipeline([
            ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("clf", DecisionTreeClassifier(max_depth=depth, random_state=42)),
        ])
        dt_d.fit(X_train, y_train)
        tr_acc = accuracy_score(y_train, dt_d.predict(X_train))
        va_f1 = f1_score(y_val, dt_d.predict(X_val))
        print(f"  depth={depth:2d}: train_acc={tr_acc:.3f}, val_F1={va_f1:.3f}")

    # Task 5: GridSearchCV with StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    lr_grid = GridSearchCV(
        estimator=Pipeline([
            ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("clf", LogisticRegression(max_iter=1000)),
        ]),
        param_grid={"clf__C": [0.01, 0.1, 1, 10, 100]},
        scoring="f1",
        cv=cv,
        n_jobs=-1,
    )
    lr_grid.fit(X_train, y_train)
    lr_std = lr_grid.cv_results_["std_test_score"][lr_grid.best_index_]
    print(
        f"\nTuned LR best params: {lr_grid.best_params_}, "
        f"CV F1={lr_grid.best_score_:.3f} (std={lr_std:.3f})"
    )

    rf_param_grid = {
        "clf__n_estimators": [50, 100, 150],
        "clf__max_depth": [3, 4, 5, 6, 8],
        "clf__max_features": [3, 4, 5],
    }
    rf_grid = GridSearchCV(
        estimator=Pipeline([
            ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("clf", RandomForestClassifier(random_state=42)),
        ]),
        param_grid=rf_param_grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
    )
    rf_grid.fit(X_train, y_train)
    rf_std = rf_grid.cv_results_["std_test_score"][rf_grid.best_index_]
    print(
        f"Tuned RF (45 combos, 225 fits) best params: {rf_grid.best_params_}, "
        f"CV F1={rf_grid.best_score_:.3f} (std={rf_std:.3f})"
    )

    # Task 6: Cost-optimal threshold search on validation set ONLY
    thresholds = np.round(np.arange(0.10, 0.901, 0.05), 2)

    def find_best_threshold(model: Pipeline) -> tuple[float, int]:
        probs = model.predict_proba(X_val)[:, 1]
        best_t, best_cost = 0.50, 10**12
        for t in thresholds:
            preds = (probs >= t).astype(int)
            cost = eval_predictions(y_val, preds)["cost_inr"]
            if cost < best_cost:
                best_cost = cost
                best_t = float(t)
        return best_t, best_cost

    best_lr = lr_grid.best_estimator_
    best_rf = rf_grid.best_estimator_
    lr_thresh, lr_val_cost = find_best_threshold(best_lr)
    rf_thresh, rf_val_cost = find_best_threshold(best_rf)

    print(f"\nValidation cost-optimal thresholds:")
    print(f"  Random Forest: threshold={rf_thresh:.2f}, val_cost=INR {rf_val_cost:,}")
    print(f"  Logistic Reg : threshold={lr_thresh:.2f}, val_cost=INR {lr_val_cost:,}")

    # Single evaluation on the held-out test set
    rf_test_probs = best_rf.predict_proba(X_test)[:, 1]
    lr_test_probs = best_lr.predict_proba(X_test)[:, 1]

    rf_test_res = eval_predictions(y_test, (rf_test_probs >= rf_thresh).astype(int))
    lr_test_res = eval_predictions(y_test, (lr_test_probs >= lr_thresh).astype(int))
    no_action_cost = int(COST_FN * y_test.sum())
    offer_all_cost = int(COST_FP * (len(y_test) - y_test.sum()))

    print("\nTest Set Evaluation (480 rows):")
    print(f"  No Action policy   : cost=INR {no_action_cost:,}")
    print(f"  Offer All policy   : cost=INR {offer_all_cost:,}")
    print(f"  Random Forest (@{rf_thresh:.2f}): {rf_test_res}")
    print(f"  Logistic Reg  (@{lr_thresh:.2f}): {lr_test_res}")

    # Select model purely by validation cost
    if rf_val_cost <= lr_val_cost:
        selected_model = best_rf
        selected_probs = rf_test_probs
        selected_name = "Random Forest"
    else:
        selected_model = best_lr
        selected_probs = lr_test_probs
        selected_name = "Logistic Regression"
    print(f"Selected model (by validation cost): {selected_name}")

    # Task 7(a): Feature importances (RF) and coefficients (LR)
    feat_names = best_rf.named_steps["prep"].get_feature_names_out()
    rf_imp = pd.Series(best_rf.named_steps["clf"].feature_importances_, index=feat_names)
    print("\nTop 5 Random Forest features:")
    print(rf_imp.sort_values(ascending=False).head(5).round(4).to_string())

    lr_coefs = pd.Series(best_lr.named_steps["clf"].coef_[0], index=feat_names)
    print("\nSelected Logistic Regression coefficients:")
    for col in ["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m"]:
        print(f"  {col}: {lr_coefs[col]:+.4f}")

    # Task 7(b) & (c): Persist model and verify exact reload + write test_scores.csv
    model_path = os.path.join(OUT_DIR, "churn_model.joblib")
    joblib.dump(selected_model, model_path)
    reloaded = joblib.load(model_path)
    reloaded_probs = reloaded.predict_proba(X_test)[:, 1]
    assert np.allclose(selected_probs, reloaded_probs, atol=1e-12), "Reload mismatch!"

    scores_df = pd.DataFrame({
        "subscriber_id": df_test["subscriber_id"].values,
        "churn_probability": selected_probs,
        "churned": y_test,
    })
    scores_df.to_csv(os.path.join(OUT_DIR, "test_scores.csv"), index=False)
    print(f"\nSaved {model_path} and outputs/test_scores.csv ({len(scores_df)} rows).")


if __name__ == "__main__":
    main()
