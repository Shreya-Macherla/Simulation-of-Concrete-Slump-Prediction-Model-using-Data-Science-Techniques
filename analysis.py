"""
Concrete Slump Prediction — comparative regression analysis.
Evaluates 8 models on the UCI Concrete Slump Test dataset (103 samples).
Saves charts to outputs/.
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

os.makedirs("outputs", exist_ok=True)

# ---- Load data ----------------------------------------------------------
DATA_FILE = "slump_test.data"
if os.path.exists(DATA_FILE):
    df = pd.read_csv(DATA_FILE)
    df.drop(columns=["No"], errors="ignore", inplace=True)
    print(f"[DATA]  Loaded {len(df)} rows from {DATA_FILE}")
else:
    rng = np.random.default_rng(42)
    n = 103
    cement = rng.uniform(150, 350, n)
    slag = rng.uniform(0, 200, n)
    flyash = rng.uniform(0, 200, n)
    water = rng.uniform(150, 250, n)
    sp = rng.uniform(0, 20, n)
    coarse_aggr = rng.uniform(800, 1200, n)
    fine_aggr = rng.uniform(500, 900, n)
    slump = 20 + 0.05*cement - 0.02*slag + 0.03*water + rng.normal(0, 5, n)
    flow = 50 + 0.04*cement + 0.02*water + rng.normal(0, 8, n)
    strength = 30 + 0.08*cement - 0.01*water + 0.05*slag + rng.normal(0, 3, n)
    df = pd.DataFrame({
        "Cement": cement, "Slag": slag, "Fly ash": flyash, "Water": water,
        "SP": sp, "Coarse Aggr.": coarse_aggr, "Fine Aggr.": fine_aggr,
        "SLUMP(cm)": slump, "FLOW(cm)": flow, "Compressive Strength (28-day)(Mpa)": strength,
    })
    print("[DATA]  Dataset not found — using synthetic data")

target_col = "SLUMP(cm)"
feature_cols = [c for c in df.columns if c not in ["SLUMP(cm)", "FLOW(cm)", "Compressive Strength (28-day)(Mpa)"]]
X = df[feature_cols].values
y = df[target_col].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# ---- Models -------------------------------------------------------------
models = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=0.5),
    "Decision Tree": DecisionTreeRegressor(max_depth=10, random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, max_depth=4, random_state=42),
    "SVR": SVR(kernel="rbf", C=10, epsilon=0.1),
    "KNN": KNeighborsRegressor(n_neighbors=5),
}

results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    cv = cross_val_score(model, X_scaled, y, cv=5, scoring="r2").mean()
    results.append({"Model": name, "RMSE": round(rmse, 3), "R²": round(r2, 3), "CV R²": round(cv, 3)})
    print(f"  {name:<25} RMSE={rmse:.2f}  R²={r2:.3f}  CV-R²={cv:.3f}")

results_df = pd.DataFrame(results).sort_values("R²", ascending=False)

# ---- Plot 1: Model comparison dashboard --------------------------------
fig = plt.figure(figsize=(16, 10))
fig.suptitle("Concrete Slump Prediction — Model Comparison", fontsize=15, fontweight="bold", y=0.98)
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)

# Bar chart: R²
ax1 = fig.add_subplot(gs[0, :2])
colors = ["#2ecc71" if r >= 0.7 else "#f39c12" if r >= 0.5 else "#e74c3c" for r in results_df["R²"]]
bars = ax1.barh(results_df["Model"], results_df["R²"], color=colors, edgecolor="white")
ax1.set_xlabel("R² Score", fontsize=11)
ax1.set_title("Model R² Comparison (test set)", fontsize=12, fontweight="bold")
ax1.axvline(0.7, color="gray", linestyle="--", alpha=0.5, label="R²=0.7 threshold")
ax1.legend(fontsize=9)
for bar, val in zip(bars, results_df["R²"]):
    ax1.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
             f"{val:.3f}", va="center", fontsize=9)

# Bar chart: RMSE
ax2 = fig.add_subplot(gs[0, 2])
ax2.barh(results_df["Model"], results_df["RMSE"], color="#3498db", edgecolor="white")
ax2.set_xlabel("RMSE (cm)", fontsize=11)
ax2.set_title("RMSE by Model", fontsize=12, fontweight="bold")

# Best model predictions scatter
best_model_name = results_df.iloc[0]["Model"]
best_model = models[best_model_name]
y_pred_best = best_model.predict(X_test)
ax3 = fig.add_subplot(gs[1, 0])
ax3.scatter(y_test, y_pred_best, alpha=0.7, color="#9b59b6", edgecolors="white", s=50)
lims = [min(y_test.min(), y_pred_best.min()) - 2, max(y_test.max(), y_pred_best.max()) + 2]
ax3.plot(lims, lims, "r--", linewidth=1.5, label="Perfect fit")
ax3.set_xlabel("Actual Slump (cm)")
ax3.set_ylabel("Predicted Slump (cm)")
ax3.set_title(f"Best Model: {best_model_name}", fontsize=11, fontweight="bold")
ax3.legend(fontsize=9)

# Correlation heatmap
ax4 = fig.add_subplot(gs[1, 1])
corr = df[feature_cols + [target_col]].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, ax=ax4, cmap="coolwarm", center=0,
            annot=True, fmt=".2f", annot_kws={"size": 6},
            linewidths=0.5, cbar_kws={"shrink": 0.7})
ax4.set_title("Feature Correlation Matrix", fontsize=11, fontweight="bold")
ax4.tick_params(axis="x", rotation=45, labelsize=7)
ax4.tick_params(axis="y", rotation=0, labelsize=7)

# Feature importance (Random Forest)
ax5 = fig.add_subplot(gs[1, 2])
rf = models["Random Forest"]
importances = pd.Series(rf.feature_importances_, index=feature_cols).sort_values()
importances.plot(kind="barh", ax=ax5, color="#e67e22", edgecolor="white")
ax5.set_title("Feature Importance\n(Random Forest)", fontsize=11, fontweight="bold")
ax5.set_xlabel("Importance")

plt.savefig("outputs/01_model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("[PLOT]  outputs/01_model_comparison.png")

# ---- Plot 2: Residual analysis -----------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Residual Analysis — Best 3 Models", fontsize=14, fontweight="bold")

top3 = results_df.head(3)["Model"].tolist()
for ax, name in zip(axes, top3):
    m = models[name]
    res = y_test - m.predict(X_test)
    ax.scatter(m.predict(X_test), res, alpha=0.7, color="#1abc9c", edgecolors="white", s=50)
    ax.axhline(0, color="red", linestyle="--", linewidth=1.5)
    ax.set_xlabel("Predicted Slump (cm)")
    ax.set_ylabel("Residual (cm)")
    ax.set_title(name, fontsize=11, fontweight="bold")

plt.tight_layout()
plt.savefig("outputs/02_residual_analysis.png", dpi=150, bbox_inches="tight")
plt.close()
print("[PLOT]  outputs/02_residual_analysis.png")

# ---- Summary table -------------------------------------------------------
print("\n=== Model Summary ===")
print(results_df.to_string(index=False))
print(f"\n[DONE]  Best model: {best_model_name}  R²={results_df.iloc[0]['R²']}")
