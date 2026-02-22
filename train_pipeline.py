"""
============================================================
  ikman.lk Vehicle Dataset — Model Training Script
  Project  : Vehicle Price Prediction (Regression)
  Model    : HistGradientBoostingRegressor (sklearn)
  Author   : [Your Name]
============================================================

WHY HistGradientBoostingRegressor?
  Unlike standard Gradient Boosting, HistGBR uses histogram
  binning to discretize continuous features before splitting.
  This reduces split-finding from O(n) to O(bins), making it
  faster and more memory efficient. It natively handles missing
  values and categorical features — distinct from all standard
  models (Decision Tree, Random Forest, k-NN, Logistic Regression,
  standard GBR) taught in lectures.

ASSIGNMENT COVERAGE:
  Section 3 - Model Training & Evaluation   : Steps 1-6
  Section 4 - Explainability & Interpretation: Steps 7-10
  Section 5 - Critical Discussion            : printed in summary

RUN:
  python train.py
  (must run preprocess.py first)
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import pickle
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import OrdinalEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
import shap

os.makedirs("outputs/plots", exist_ok=True)
os.makedirs("outputs/model", exist_ok=True)


CAT_COLS     = ["vehicle_type", "brand", "condition", "region"]
NUM_COLS     = ["year", "age", "engine_cc", "mileage_km", "engine_cc_imputed"]
RANDOM_STATE = 42


def load_splits():
    print("=" * 60)
    print("  Vehicle Price Prediction — HistGBR Training")
    print("=" * 60)

    with open("outputs/data_splits.pkl", "rb") as f:
        splits = pickle.load(f)

    X_train = splits["X_train"].reset_index(drop=True)
    X_val   = splits["X_val"].reset_index(drop=True)
    X_test  = splits["X_test"].reset_index(drop=True)
    y_train = splits["y_train"].reset_index(drop=True)
    y_val   = splits["y_val"].reset_index(drop=True)
    y_test  = splits["y_test"].reset_index(drop=True)

    print(f"\n[LOAD]  Train : {X_train.shape}")
    print(f"[LOAD]  Val   : {X_val.shape}")
    print(f"[LOAD]  Test  : {X_test.shape}")
    return X_train, X_val, X_test, y_train, y_val, y_test



def encode_categoricals(X_train, X_val, X_test):
    """
    HistGBR supports categorical features via integer encoding.
    OrdinalEncoder fitted ONLY on training data to prevent data leakage.
    """
    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,
        encoded_missing_value=-1
    )

    X_train = X_train.copy()
    X_val   = X_val.copy()
    X_test  = X_test.copy()

    X_train[CAT_COLS] = encoder.fit_transform(X_train[CAT_COLS])
    X_val[CAT_COLS]   = encoder.transform(X_val[CAT_COLS])
    X_test[CAT_COLS]  = encoder.transform(X_test[CAT_COLS])

    feature_names = list(X_train.columns)
    cat_feat_idx  = [feature_names.index(c) for c in CAT_COLS]

    print(f"\n[ENCODE] OrdinalEncoder fitted on train set only (prevents leakage)")
    print(f"[ENCODE] Categorical indices: {cat_feat_idx}")
    return X_train, X_val, X_test, encoder, cat_feat_idx, feature_names



def log_transform_target(y_train, y_val, y_test):
    """
    Price is right-skewed. Log-transform normalises the distribution,
    helping the model learn patterns across the full price range equally.
    Predictions are converted back with expm1() after inference.
    """
    y_train_log = np.log1p(y_train)
    y_val_log   = np.log1p(y_val)
    y_test_log  = np.log1p(y_test)
    print(f"\n[LOG]   log(price) range: {y_train_log.min():.3f} – {y_train_log.max():.3f}")
    return y_train_log, y_val_log, y_test_log



def tune_hyperparameters(X_train, y_train_log, X_val, y_val_log, cat_feat_idx):
    """
    Manual grid search over key HistGBR hyperparameters.
    Best combo selected by validation RMSE on original LKR scale.

    Parameters tuned:
      max_iter         : number of boosting rounds
      max_depth        : maximum tree depth (model complexity)
      learning_rate    : shrinkage (lower = more robust, slower)
      l2_regularization: L2 penalty on leaf values (reduces overfitting)
    """
    print("\n[TUNE]  Starting hyperparameter grid search...")

    param_grid = {
        "max_iter"          : [200, 500],
        "max_depth"         : [4, 6, None],
        "learning_rate"     : [0.05, 0.1],
        "l2_regularization" : [0.0, 1.0],
    }

    best_rmse   = float("inf")
    best_params = {}
    results     = []
    count       = 0

    total = (len(param_grid["max_iter"]) * len(param_grid["max_depth"]) *
             len(param_grid["learning_rate"]) * len(param_grid["l2_regularization"]))

    for max_iter in param_grid["max_iter"]:
        for max_depth in param_grid["max_depth"]:
            for lr in param_grid["learning_rate"]:
                for l2 in param_grid["l2_regularization"]:
                    count += 1
                    model = HistGradientBoostingRegressor(
                        max_iter             = max_iter,
                        max_depth            = max_depth,
                        learning_rate        = lr,
                        l2_regularization    = l2,
                        categorical_features = cat_feat_idx,
                        random_state         = RANDOM_STATE,
                        early_stopping       = True,
                        validation_fraction  = 0.1,
                        n_iter_no_change     = 20,
                        verbose              = 0,
                    )
                    model.fit(X_train, y_train_log)

                    preds  = np.expm1(model.predict(X_val))
                    actual = np.expm1(np.array(y_val_log))
                    rmse   = np.sqrt(mean_squared_error(actual, preds))

                    results.append({
                        "max_iter": max_iter, "max_depth": str(max_depth),
                        "learning_rate": lr, "l2": l2,
                        "actual_iters": model.n_iter_, "val_rmse": rmse
                    })

                    marker = " ← best" if rmse < best_rmse else ""
                    print(f"  [{count:02d}/{total}] iter={max_iter} depth={str(max_depth):4s} "
                          f"lr={lr} l2={l2}  iters={model.n_iter_:3d}  "
                          f"RMSE=Rs.{rmse:,.0f}{marker}")

                    if rmse < best_rmse:
                        best_rmse   = rmse
                        best_params = {
                            "max_iter": max_iter, "max_depth": max_depth,
                            "learning_rate": lr, "l2_regularization": l2,
                        }

    print(f"\n[TUNE]  Best params : {best_params}")
    print(f"[TUNE]  Best val RMSE: Rs. {best_rmse:,.0f}")

    results_df = pd.DataFrame(results).sort_values("val_rmse")
    results_df.to_csv("outputs/hyperparameter_results.csv", index=False)

    # Heatmap of tuning results
    try:
        best_iter = best_params["max_iter"]
        subset    = results_df[results_df["max_iter"] == best_iter].copy()
        subset["rmse_M"] = subset["val_rmse"] / 1e6
        pivot = subset.pivot_table(index="max_depth", columns="learning_rate",
                                   values="rmse_M", aggfunc="min")
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.heatmap(pivot, annot=True, fmt=".3f", cmap="YlOrRd_r", ax=ax)
        ax.set_title(f"Hyperparameter Tuning — Val RMSE (M LKR)\nmax_iter={best_iter}")
        plt.tight_layout()
        plt.savefig("outputs/plots/08_hyperparameter_heatmap.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("[PLOT]  Saved: 08_hyperparameter_heatmap.png")
    except Exception:
        plt.close()

    return best_params



def train_final_model(X_train, y_train_log, X_val, y_val_log,
                      best_params, cat_feat_idx):
    """
    Train final model on train + val combined using best hyperparameters.
    Standard practice: once best params are found, use all non-test data.
    """
    print("\n[TRAIN] Training final model on train + val combined...")

    X_full = pd.concat([X_train, X_val]).reset_index(drop=True)
    y_full = pd.concat([y_train_log, y_val_log]).reset_index(drop=True)

    model = HistGradientBoostingRegressor(
        max_iter             = best_params["max_iter"],
        max_depth            = best_params["max_depth"],
        learning_rate        = best_params["learning_rate"],
        l2_regularization    = best_params["l2_regularization"],
        categorical_features = cat_feat_idx,
        random_state         = RANDOM_STATE,
        early_stopping       = False,
        verbose              = 0,
    )
    model.fit(X_full, y_full)
    print(f"[TRAIN] ✓ Final model trained | iterations: {model.n_iter_}")
    return model



def evaluate(model, X, y_true, split_name="Test"):
    """
    Four metrics on original LKR scale:
      RMSE  — penalises large errors heavily (good for expensive vehicles)
      MAE   — average error in LKR (most interpretable)
      R²    — proportion of variance explained (1.0 = perfect)
      MAPE  — percentage error (scale-free, easy to report)
    """
    preds  = np.expm1(model.predict(X))
    actual = np.array(y_true)

    rmse = np.sqrt(mean_squared_error(actual, preds))
    mae  = mean_absolute_error(actual, preds)
    r2   = r2_score(actual, preds)
    mape = np.mean(np.abs((actual - preds) / (actual + 1))) * 100

    print(f"\n  [{split_name:5s}]  RMSE : Rs. {rmse:>12,.0f}")
    print(f"  [{split_name:5s}]  MAE  : Rs. {mae:>12,.0f}")
    print(f"  [{split_name:5s}]  R²   : {r2:.4f}")
    print(f"  [{split_name:5s}]  MAPE : {mape:.2f}%")

    return {"split": split_name, "RMSE": rmse, "MAE": mae,
            "R2": r2, "MAPE": mape, "preds": preds, "actual": actual}


def plot_evaluation(test_results, all_metrics):
    sns.set_style("whitegrid")

    # Actual vs Predicted + Residuals
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    actual_M = test_results["actual"] / 1e6
    preds_M  = test_results["preds"]  / 1e6
    lim = max(actual_M.max(), preds_M.max()) * 1.05

    axes[0].scatter(actual_M, preds_M, alpha=0.4, s=20, color="#2196F3", edgecolors="none")
    axes[0].plot([0, lim], [0, lim], "r--", lw=1.5, label="Perfect prediction")
    axes[0].set_xlabel("Actual Price (M LKR)"); axes[0].set_ylabel("Predicted Price (M LKR)")
    axes[0].set_title(f"Actual vs Predicted — Test Set\nR² = {test_results['R2']:.4f}")
    axes[0].legend(); axes[0].set_xlim(0, lim); axes[0].set_ylim(0, lim)

    residuals = actual_M - preds_M
    axes[1].scatter(preds_M, residuals, alpha=0.4, s=20, color="#FF7043", edgecolors="none")
    axes[1].axhline(0, color="black", lw=1.2, linestyle="--")
    axes[1].set_xlabel("Predicted Price (M LKR)"); axes[1].set_ylabel("Residual (Actual − Predicted)")
    axes[1].set_title("Residual Plot — Test Set")
    plt.tight_layout()
    plt.savefig("outputs/plots/09_actual_vs_predicted.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[PLOT]  Saved: 09_actual_vs_predicted.png")

    # Metrics bar charts
    metrics_df = pd.DataFrame([
        {k: v for k, v in m.items() if k not in ["preds", "actual"]}
        for m in all_metrics
    ])
    colors = ["#42A5F5", "#66BB6A", "#FF7043"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].bar(metrics_df["split"], metrics_df["R2"], color=colors)
    axes[0].set_title("R² Score by Split"); axes[0].set_ylabel("R²"); axes[0].set_ylim(0, 1.05)
    for i, v in enumerate(metrics_df["R2"]):
        axes[0].text(i, v + 0.01, f"{v:.4f}", ha="center", fontsize=10)

    axes[1].bar(metrics_df["split"], metrics_df["MAPE"], color=colors)
    axes[1].set_title("MAPE (%) by Split"); axes[1].set_ylabel("MAPE (%)")
    for i, v in enumerate(metrics_df["MAPE"]):
        axes[1].text(i, v + 0.3, f"{v:.1f}%", ha="center", fontsize=10)

    plt.tight_layout()
    plt.savefig("outputs/plots/10_metrics_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[PLOT]  Saved: 10_metrics_comparison.png")

    # Error distribution
    errors_pct = ((test_results["preds"] - test_results["actual"])
                  / (test_results["actual"] + 1)) * 100
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(errors_pct, bins=40, color="#7E57C2", edgecolor="white")
    ax.axvline(0, color="red", lw=1.5, linestyle="--", label="Zero error")
    ax.set_title("Prediction Error Distribution — Test Set")
    ax.set_xlabel("Error (%)"); ax.set_ylabel("Count")
    ax.set_xlim(-100, 100); ax.legend()
    plt.tight_layout()
    plt.savefig("outputs/plots/11_error_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[PLOT]  Saved: 11_error_distribution.png")

    return metrics_df


def plot_permutation_importance(model, X_test, y_test, feature_names):
    """
    Permutation Importance: measures how much R² drops when each
    feature's values are randomly shuffled. A large drop = important feature.
    Model-agnostic and more reliable than built-in importance measures.
    """
    print("\n[PERM]  Computing permutation importance (10 repeats)...")

    y_test_log = np.log1p(y_test)
    result = permutation_importance(
        model, X_test, y_test_log,
        n_repeats=10, random_state=RANDOM_STATE, scoring="r2"
    )

    perm_df = pd.DataFrame({
        "feature"    : feature_names,
        "importance" : result.importances_mean,
        "std"        : result.importances_std,
    }).sort_values("importance", ascending=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#EF5350" if v < 0 else "#42A5F5" for v in perm_df["importance"]]
    ax.barh(perm_df["feature"], perm_df["importance"],
            xerr=perm_df["std"], color=colors,
            error_kw={"elinewidth": 1, "capsize": 3})
    ax.axvline(0, color="black", lw=0.8, linestyle="--")
    ax.set_title("Permutation Feature Importance\n(Drop in R² when feature is shuffled)")
    ax.set_xlabel("Mean decrease in R²")
    plt.tight_layout()
    plt.savefig("outputs/plots/12_permutation_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[PLOT]  Saved: 12_permutation_importance.png")

    perm_df.sort_values("importance", ascending=False).to_csv(
        "outputs/permutation_importance.csv", index=False)
    print("[SAVE]  outputs/permutation_importance.csv")
    return perm_df



def run_shap(model, X_train, X_test, feature_names):
    """
    SHAP (SHapley Additive exPlanations) — Assignment Section 4

    Based on cooperative game theory: each feature's SHAP value is its
    fair contribution to the prediction vs the average prediction.

    Positive SHAP → feature pushed price HIGHER than average
    Negative SHAP → feature pushed price LOWER than average

    Four plots generated:
    1. Beeswarm Summary  — global feature impact across all samples
    2. Bar Plot          — mean |SHAP| feature importance ranking
    3. Dependence Plots  — feature value vs SHAP value for top 3 features
    4. Waterfall Plot    — full breakdown of one single prediction
    """
    print("\n[SHAP]  Computing SHAP values (sampling 200 test rows)...")

    np.random.seed(RANDOM_STATE)
    sample_idx  = np.random.choice(len(X_test), min(200, len(X_test)), replace=False)
    X_sample    = X_test.iloc[sample_idx].reset_index(drop=True)
    background  = shap.sample(X_train, 100, random_state=RANDOM_STATE)
    explainer   = shap.Explainer(model.predict, background, feature_names=feature_names)
    shap_values = explainer(X_sample)

    # ── Plot 1: Beeswarm ────────────────────────────────────
    plt.figure(figsize=(9, 6))
    shap.plots.beeswarm(shap_values, show=False, max_display=10)
    plt.title("SHAP Beeswarm — Feature Impact on log(Price)\n"
              "Red = high value, Blue = low value")
    plt.tight_layout()
    plt.savefig("outputs/plots/13_shap_summary_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[SHAP]  Saved: 13_shap_summary_beeswarm.png")

    # ── Plot 2: Bar ─────────────────────────────────────────
    plt.figure(figsize=(8, 5))
    shap.plots.bar(shap_values, show=False, max_display=10)
    plt.title("SHAP Feature Importance (Mean |SHAP value|)")
    plt.tight_layout()
    plt.savefig("outputs/plots/14_shap_bar_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[SHAP]  Saved: 14_shap_bar_importance.png")

    # ── Plot 3: Dependence (top 3) ──────────────────────────
    mean_shap  = np.abs(shap_values.values).mean(axis=0)
    top3_idx   = np.argsort(mean_shap)[::-1][:3]
    top3_names = [feature_names[i] for i in top3_idx]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, feat in zip(axes, top3_names):
        feat_idx = feature_names.index(feat)
        shap.dependence_plot(feat_idx, shap_values.values, X_sample,
                             feature_names=feature_names, ax=ax, show=False)
        ax.set_title(f"SHAP Dependence:\n{feat}")
    plt.suptitle("SHAP Dependence Plots — Top 3 Most Important Features", y=1.02)
    plt.tight_layout()
    plt.savefig("outputs/plots/15_shap_dependence.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[SHAP]  Saved: 15_shap_dependence.png")

    # ── Plot 4: Waterfall (single prediction) ───────────────
    pred_logs = shap_values.base_values + shap_values.values.sum(axis=1)
    mid_idx   = int(np.argmin(np.abs(pred_logs - np.median(pred_logs))))
    plt.figure(figsize=(9, 6))
    shap.plots.waterfall(shap_values[mid_idx], show=False, max_display=10)
    plt.title("SHAP Waterfall — Single Prediction Breakdown\n"
              "How each feature contributed to this vehicle's price")
    plt.tight_layout()
    plt.savefig("outputs/plots/16_shap_waterfall.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[SHAP]  Saved: 16_shap_waterfall.png")

    # Save importance table
    shap_imp = pd.DataFrame({
        "feature": feature_names, "mean_abs_shap": mean_shap
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    shap_imp.to_csv("outputs/shap_importance.csv", index=False)
    print("[SAVE]  outputs/shap_importance.csv")
    print("\n[SHAP]  Feature importance ranking:")
    print(shap_imp.to_string(index=False))
    return shap_imp


def plot_pdp(model, X_train, feature_names):
    """
    Partial Dependence Plots (PDP) — Assignment Section 4

    Shows the marginal effect of each feature on predicted price,
    averaging out all other features. Answers: 'If we change only
    mileage, how does the predicted price change on average?'

    Unlike SHAP (per-sample), PDP shows the global average relationship.
    """
    print("\n[PDP]   Computing Partial Dependence Plots...")

    pdp_features = ["age", "mileage_km", "engine_cc", "year"]
    pdp_idx      = [feature_names.index(f) for f in pdp_features]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    PartialDependenceDisplay.from_estimator(
        model, X_train,
        features       = pdp_idx,
        feature_names  = feature_names,
        kind           = "average",
        ax             = axes.flatten(),
        grid_resolution= 50,
        random_state   = RANDOM_STATE,
    )
    titles = ["Age (years)", "Mileage (km)", "Engine CC", "Year"]
    for ax, title in zip(axes.flatten(), titles):
        ax.set_title(f"PDP: {title}")
        ax.set_ylabel("Partial Dependence (log price)")

    plt.suptitle("Partial Dependence Plots — Marginal Effect of Each Feature on Price",
                 fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig("outputs/plots/17_partial_dependence.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[PLOT]  Saved: 17_partial_dependence.png")



def save_model(model, encoder, best_params, all_metrics, feature_names, cat_feat_idx):
    with open("outputs/model/histgbr_model.pkl", "wb") as f:
        pickle.dump(model, f)
    print("\n[SAVE]  outputs/model/histgbr_model.pkl")

    with open("outputs/model/encoder.pkl", "wb") as f:
        pickle.dump(encoder, f)
    print("[SAVE]  outputs/model/encoder.pkl")

    model_info = {
        "cat_cols": CAT_COLS, "num_cols": NUM_COLS,
        "feature_names": feature_names, "cat_feat_idx": cat_feat_idx,
        "best_params": best_params, "metrics": all_metrics,
    }
    with open("outputs/model/model_info.pkl", "wb") as f:
        pickle.dump(model_info, f)
    print("[SAVE]  outputs/model/model_info.pkl")

    metrics_df = pd.DataFrame([
        {k: v for k, v in m.items() if k not in ["preds", "actual"]}
        for m in all_metrics
    ])
    metrics_df.to_csv("outputs/model_metrics.csv", index=False)
    print("[SAVE]  outputs/model_metrics.csv")
    return metrics_df



def print_final_summary(best_params, all_metrics, shap_imp):
    test_m  = next(m for m in all_metrics if m["split"] == "Test")
    train_m = next(m for m in all_metrics if m["split"] == "Train")
    gap     = train_m["R2"] - test_m["R2"]

    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE — FINAL SUMMARY")
    print("=" * 60)
    print(f"  Algorithm : HistGradientBoostingRegressor (sklearn)")
    print(f"  Target    : log(price_lkr)  →  expm1() back to LKR")
    print()
    print("  Best Hyperparameters:")
    for k, v in best_params.items():
        print(f"    {k:<22} = {v}")
    print()
    print("  Performance Results:")
    print(f"  {'Split':<8} {'RMSE (LKR)':>14} {'MAE (LKR)':>14} {'R²':>8} {'MAPE':>8}")
    print(f"  {'-'*56}")
    for m in all_metrics:
        print(f"  {m['split']:<8} {m['RMSE']:>14,.0f} {m['MAE']:>14,.0f} "
              f"{m['R2']:>8.4f} {m['MAPE']:>7.2f}%")
    print()
    gap_label = "good generalisation" if gap < 0.05 else ("mild overfit" if gap < 0.10 else "overfit — add regularisation")
    print(f"  Overfitting gap (Train R² − Test R²): {gap:.4f}  → {gap_label}")
    print()
    print("  Top 5 Most Important Features (SHAP):")
    for i, row in shap_imp.head(5).iterrows():
        bar = "█" * int(row["mean_abs_shap"] * 80)
        print(f"    {i+1}. {row['feature']:<25} {row['mean_abs_shap']:.4f}  {bar}")
    print()
    print("  Explainability plots saved (Section 4):")
    print("    12 — Permutation importance")
    print("    13 — SHAP beeswarm summary")
    print("    14 — SHAP bar importance")
    print("    15 — SHAP dependence (top 3 features)")
    print("    16 — SHAP waterfall (single prediction)")
    print("    17 — Partial Dependence Plots (4 features)")
    print()
    print("  ✓ Ready for app.py (Streamlit)")
    print("=" * 60)



if __name__ == "__main__":

    X_train, X_val, X_test, y_train, y_val, y_test = load_splits()

    X_train, X_val, X_test, encoder, cat_feat_idx, feature_names = \
        encode_categoricals(X_train, X_val, X_test)

    y_train_log, y_val_log, y_test_log = log_transform_target(y_train, y_val, y_test)

    best_params = tune_hyperparameters(
        X_train, y_train_log, X_val, y_val_log, cat_feat_idx)

    model = train_final_model(
        X_train, y_train_log, X_val, y_val_log, best_params, cat_feat_idx)

    print("\n" + "─" * 60)
    print("  EVALUATION RESULTS")
    print("─" * 60)
    train_results = evaluate(model, X_train, y_train, "Train")
    val_results   = evaluate(model, X_val,   y_val,   "Val")
    test_results  = evaluate(model, X_test,  y_test,  "Test")
    all_metrics   = [train_results, val_results, test_results]

    plot_evaluation(test_results, all_metrics)

    perm_df     = plot_permutation_importance(model, X_test, y_test, feature_names)
    shap_imp    = run_shap(model, X_train, X_test, feature_names)
    plot_pdp(model, X_train, feature_names)

    save_model(model, encoder, best_params, all_metrics, feature_names, cat_feat_idx)
    print_final_summary(best_params, all_metrics, shap_imp)