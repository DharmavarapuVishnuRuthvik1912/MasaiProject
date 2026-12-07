"""Part C — Segments, Spend Model and Revenue at Risk."""
import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, silhouette_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


CLEAN_DIR = os.path.join("data", "clean")
OUT_DIR = "outputs"


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    subs = pd.read_csv(os.path.join(CLEAN_DIR, "subscribers.csv"))

    # Task 1: K-Means clustering across K = 2..8
    clust_cols = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
    scaler_k = StandardScaler()
    X_clust = scaler_k.fit_transform(subs[clust_cols])

    print("=== K-MEANS ELBOW & SILHOUETTE TABLE ===")
    models_by_k = {}
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_clust)
        sil = silhouette_score(X_clust, labels)
        models_by_k[k] = km
        print(f"K={k}: inertia={km.inertia_:.1f}, silhouette={sil:.3f}")

    # Task 2: Choose K = 4, profile, name, and verify hand assignment
    chosen_k = 4
    km4 = models_by_k[chosen_k]
    subs["segment_id"] = km4.labels_

    profile = (
        subs.groupby("segment_id", as_index=False)
        .agg(
            size=("subscriber_id", "count"),
            mean_tenure=("tenure_months", "mean"),
            mean_hours=("hours_watched_per_week", "mean"),
            mean_recharge=("monthly_recharge_inr", "mean"),
            churn_rate=("churned", "mean"),
        )
    )

    # Identify Premium (highest mean monthly recharge) and At-Risk (highest churn rate)
    premium_id = int(profile.loc[profile["mean_recharge"].idxmax(), "segment_id"])
    at_risk_id = int(profile.loc[profile["churn_rate"].idxmax(), "segment_id"])
    remaining = [
        int(cid)
        for cid in profile.sort_values("mean_tenure", ascending=False)["segment_id"]
        if int(cid) not in (premium_id, at_risk_id)
    ]

    name_map = {
        premium_id: "Premium",
        at_risk_id: "At-Risk",
        remaining[0]: "Loyal Core",
        remaining[1]: "Budget Casual",
    }
    profile["segment_name"] = profile["segment_id"].map(name_map)
    subs["segment_name"] = subs["segment_id"].map(name_map)

    print("\n=== SEGMENT PROFILE (K=4) ===")
    print(profile.round(2).to_string(index=False))

    # Hand assignment for new subscriber (tenure=4, hours=15, monthly_recharge=520)
    new_raw = np.array([4.0, 15.0, 520.0])
    new_scaled = (new_raw - scaler_k.mean_) / scaler_k.scale_
    distances = np.linalg.norm(km4.cluster_centers_ - new_scaled, axis=1)
    hand_cluster = int(np.argmin(distances))
    sklearn_cluster = int(km4.predict(new_scaled.reshape(1, -1))[0])
    assert hand_cluster == sklearn_cluster, "Hand assignment disagrees with kmeans.predict!"

    print("\nNew subscriber [4, 15, 520] scaled:", np.round(new_scaled, 4))
    for cid, dist in enumerate(distances):
        print(f"  Cluster {cid} ({name_map[cid]}): distance={dist:.4f}")
    print(f"Assigned segment: {name_map[hand_cluster]} (cluster {hand_cluster})")

    subs[["subscriber_id", "segment_id", "segment_name"]].to_csv(
        os.path.join(OUT_DIR, "segments.csv"), index=False
    )

    # Task 3(a): Collinearity check
    view_cols = [
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched",
    ]
    corr = subs[view_cols].corr()
    print("\n=== VIEWING CORRELATION MATRIX ===")
    print(corr.round(3).to_string())
    print("Pairs with |r| > 0.9:")
    for i in range(len(view_cols)):
        for j in range(i + 1, len(view_cols)):
            r = corr.iloc[i, j]
            if abs(r) > 0.9:
                print(f"  {view_cols[i]} -- {view_cols[j]}: {r:.3f}")

    # Task 3(b): Spend model on retained subscribers (churned == 0)
    retained = subs[subs["churned"] == 0].copy()
    spend_features = [
        "monthly_recharge_inr",
        "tenure_months",
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched",
        "support_calls_90d",
    ]
    X_sp = retained[spend_features]
    y_sp = retained["next_cycle_recharge_inr"]
    X_sp_train, X_sp_test, y_sp_train, y_sp_test = train_test_split(
        X_sp, y_sp, test_size=0.20, random_state=42
    )
    print(f"\nSpend model split: train={len(X_sp_train)}, test={len(X_sp_test)}")

    alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

    ols_pipe = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())])
    ols_pipe.fit(X_sp_train, y_sp_train)

    ridge_grid = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("reg", Ridge())]),
        param_grid={"reg__alpha": alphas},
        cv=5,
        scoring="r2",
    )
    ridge_grid.fit(X_sp_train, y_sp_train)

    lasso_grid = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("reg", Lasso(max_iter=10000))]),
        param_grid={"reg__alpha": alphas},
        cv=5,
        scoring="r2",
    )
    lasso_grid.fit(X_sp_train, y_sp_train)

    for label, est, cv_r2, best_a in [
        ("LinearRegression", ols_pipe, np.nan, None),
        ("Ridge", ridge_grid.best_estimator_, ridge_grid.best_score_, ridge_grid.best_params_["reg__alpha"]),
        ("Lasso", lasso_grid.best_estimator_, lasso_grid.best_score_, lasso_grid.best_params_["reg__alpha"]),
    ]:
        preds = est.predict(X_sp_test)
        r2 = est.score(X_sp_test, y_sp_test)
        mae = mean_absolute_error(y_sp_test, preds)
        rmse = root_mean_squared_error(y_sp_test, preds)
        print(
            f"  {label:16s} | alpha={str(best_a):5s} | CV_R2={cv_r2:.4f} | "
            f"Test_R2={r2:.4f} | MAE={mae:.2f} | RMSE={rmse:.2f}"
        )

    # Task 3(c): Zeroed coefficients in Lasso
    lasso_coefs = pd.Series(
        lasso_grid.best_estimator_.named_steps["reg"].coef_, index=spend_features
    )
    zero_feats = lasso_coefs[lasso_coefs == 0].index.tolist()
    print("Lasso exact zero coefficients:", zero_feats)

    # Task 3(d): Stability experiment (5 x 80% subsamples)
    hours_idx = spend_features.index("hours_watched_per_week")
    ols_hours_coefs, ridge30_hours_coefs = [], []
    for k in range(5):
        sub_X = X_sp_train.sample(frac=0.80, random_state=k)
        sub_y = y_sp_train.loc[sub_X.index]

        p_ols = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())])
        p_ols.fit(sub_X, sub_y)
        ols_hours_coefs.append(p_ols.named_steps["reg"].coef_[hours_idx])

        p_r30 = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=30))])
        p_r30.fit(sub_X, sub_y)
        ridge30_hours_coefs.append(p_r30.named_steps["reg"].coef_[hours_idx])

    print(
        f"Stability std (ddof=0) of hours_watched_per_week coef: "
        f"OLS={np.std(ols_hours_coefs, ddof=0):.3f} vs "
        f"Ridge(alpha=30)={np.std(ridge30_hours_coefs, ddof=0):.3f}"
    )

    # Task 4: Revenue at Risk on the 480 test subscribers from Part B
    test_scores = pd.read_csv(os.path.join(OUT_DIR, "test_scores.csv"))
    test_full = test_scores.merge(subs, on=["subscriber_id", "churned"], how="left")

    best_ridge = ridge_grid.best_estimator_
    test_full["predicted_next_recharge_inr"] = np.round(
        best_ridge.predict(test_full[spend_features]), 2
    )
    test_full["revenue_at_risk_inr"] = np.round(
        test_full["churn_probability"] * test_full["predicted_next_recharge_inr"], 2
    )

    priority = (
        test_full.sort_values("revenue_at_risk_inr", ascending=False)
        .head(15)[
            [
                "subscriber_id",
                "churn_probability",
                "predicted_next_recharge_inr",
                "revenue_at_risk_inr",
                "segment_name",
                "churned",
            ]
        ]
        .copy()
    )
    priority.to_csv(os.path.join(OUT_DIR, "retention_priority.csv"), index=False)

    print("\n=== TOP 15 REVENUE AT RISK ===")
    print(priority.to_string(index=False))
    print(f"Total Revenue at Risk (top 15): INR {priority['revenue_at_risk_inr'].sum():,.2f}")
    print(f"Actual churners among top 15  : {int(priority['churned'].sum())} of 15")


if __name__ == "__main__":
    main()
