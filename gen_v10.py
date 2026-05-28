"""
Generate v10 notebook: joint F1 + Accuracy optimization via probability blending,
calibration, and combined-objective threshold tuning.

Run: uv run python gen_v10.py
"""
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).parent
CSV = "Iowa_Prison_Recidivism_Status,_Current_Cohort.csv"


def md(text):
    return nbf.v4.new_markdown_cell(text)


def code(text):
    return nbf.v4.new_code_cell(text)


SETUP = f'''\
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, average_precision_score,
                              precision_recall_curve, brier_score_loss,
                              matthews_corrcoef, roc_curve)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
import category_encoders as ce

RANDOM_STATE = 42
df = pd.read_csv("{CSV}")

selected_columns = [
    "Age", "Sex", "Race", "Supervising Unit",
    "Supervision Offense Type", "Supervision Offense Class",
    "Supervision Offense Subtype", "Supervision Type",
    "Supervision End Reason", "Months Supervised",
    "Risk Ranking", "Reincarcerated",
]
model_df = df[selected_columns].copy()
model_df["Reincarcerated"] = model_df["Reincarcerated"].astype(int)

risk_map = {{"Low": 0, "Moderate": 1, "High": 2}}
model_df["Risk Ranking Ord"] = model_df["Risk Ranking"].map(risk_map).fillna(-1)
model_df["Months Supervised log"] = np.log1p(model_df["Months Supervised"])
model_df["Months per Age"] = model_df["Months Supervised"] / model_df["Age"].clip(lower=18)
model_df["Risk x Age"] = model_df["Risk Ranking Ord"] * model_df["Age"]
age_bins = [0, 24, 34, 44, 54, 100]
age_labels = ["under25", "25-34", "35-44", "45-54", "55+"]
model_df["Age Group"] = pd.cut(model_df["Age"], bins=age_bins, labels=age_labels).astype(str)

y = model_df["Reincarcerated"]
X = model_df.drop(["Reincarcerated", "Risk Ranking"], axis=1)

X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=0.25,
    random_state=RANDOM_STATE, stratify=y_trainval)

te = ce.TargetEncoder(cols=["Supervising Unit", "Supervision Offense Subtype"], smoothing=10.0)
te.fit(X_train, y_train)
X_train = te.transform(X_train); X_val = te.transform(X_val); X_test = te.transform(X_test)

low_card = ["Sex", "Race", "Supervision Offense Type", "Supervision Offense Class",
            "Supervision Type", "Supervision End Reason", "Age Group"]
X_train = pd.get_dummies(X_train, columns=low_card, drop_first=True)
X_val   = pd.get_dummies(X_val,   columns=low_card, drop_first=True)
X_test  = pd.get_dummies(X_test,  columns=low_card, drop_first=True)
all_cols = X_train.columns
X_val  = X_val.reindex(columns=all_cols, fill_value=0)
X_test = X_test.reindex(columns=all_cols, fill_value=0)

numerical_features = ["Age", "Months Supervised", "Months Supervised log",
                      "Months per Age", "Risk x Age", "Risk Ranking Ord",
                      "Supervising Unit", "Supervision Offense Subtype"]
scaler = StandardScaler()
X_train = X_train.copy(); X_val = X_val.copy(); X_test = X_test.copy()
X_train[numerical_features] = scaler.fit_transform(X_train[numerical_features])
X_val[numerical_features]   = scaler.transform(X_val[numerical_features])
X_test[numerical_features]  = scaler.transform(X_test[numerical_features])

scale_pos = (y_train == 0).sum() / (y_train == 1).sum()
print("Train:", X_train.shape, "Val:", X_val.shape, "Test:", X_test.shape)
print(f"Positive rate (train): {{y_train.mean():.3f}}")
'''


HELPERS = '''\
def report(name, y_true, y_pred, y_prob):
    out = {"Model": name,
           "Accuracy":  accuracy_score(y_true, y_pred),
           "Precision": precision_score(y_true, y_pred, zero_division=0),
           "Recall":    recall_score(y_true, y_pred),
           "F1":        f1_score(y_true, y_pred),
           "ROC-AUC":   roc_auc_score(y_true, y_prob),
           "PR-AUC":    average_precision_score(y_true, y_prob),
           "MCC":       matthews_corrcoef(y_true, y_pred)}
    print(f"=== {name} ===")
    for k, v in out.items():
        if k != "Model":
            print(f"  {k:10s} {v:.4f}")
    return out


# Vectorised threshold scan — computes Acc / F1 / MCC / (Acc+F1)/2 for every
# threshold on a grid in O(n_thrs * n_samples) numpy ops instead of looping
# through sklearn metrics. Critical for the 500-trial blend search later.
_THR_GRID = np.linspace(0.05, 0.95, 91)


def thr_metrics(y_true, y_prob, thrs=_THR_GRID):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    preds = (y_prob[None, :] >= thrs[:, None])
    pos = (y_true == 1)
    tp = (preds & pos).sum(axis=1)
    fp = (preds & ~pos).sum(axis=1)
    fn = (~preds & pos).sum(axis=1)
    tn = (~preds & ~pos).sum(axis=1)
    n = len(y_true)
    acc = (tp + tn) / n
    prec = tp / np.maximum(tp + fp, 1)
    rec  = tp / np.maximum(tp + fn, 1)
    f1   = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    denom = np.sqrt(np.maximum((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 1))
    mcc = (tp * tn - fp * fn) / denom
    return pd.DataFrame({
        "thr": thrs, "Acc": acc, "F1": f1, "MCC": mcc,
        "Prec": prec, "Rec": rec, "Acc+F1/2": (acc + f1) / 2,
    })


def best_thr(y_true, y_prob, metric):
    g = thr_metrics(y_true, y_prob)
    i = int(g[metric].idxmax())
    return float(g.loc[i, "thr"]), float(g.loc[i, metric])


def thr_grid(y_true, y_prob, n=301):
    """Kept for the curve plot — dense grid, vectorised."""
    return thr_metrics(y_true, y_prob, thrs=np.linspace(0.05, 0.95, n))


results = []
'''


TRAIN_BASE = '''\
# Five diverse base learners.
# Multi-seed XGBoost (variance reduction) + LightGBM + CatBoost + RF + LR.
# All trained with class-imbalance compensation, no per-model threshold here —
# we tune one threshold on the blended probability at the end.

def avg_probs(models, X):
    return np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)


# --- XGB multi-seed bag --------------------------------------------------
xgb_models = []
for s in [42, 7, 31, 91, 2024]:
    m = XGBClassifier(scale_pos_weight=scale_pos, eval_metric="logloss",
                      n_estimators=300, max_depth=3, learning_rate=0.05,
                      subsample=0.8, colsample_bytree=0.8,
                      random_state=s, n_jobs=1)
    m.fit(X_train, y_train)
    xgb_models.append(m)
prob_xgb_val  = avg_probs(xgb_models, X_val)
prob_xgb_test = avg_probs(xgb_models, X_test)
print(f"XGB bag (5 seeds)  val AUC: {roc_auc_score(y_val, prob_xgb_val):.4f}")

# --- LightGBM ------------------------------------------------------------
lgb = LGBMClassifier(class_weight="balanced", n_estimators=400, max_depth=4,
                     learning_rate=0.04, subsample=0.85, colsample_bytree=0.85,
                     random_state=RANDOM_STATE, n_jobs=1, verbose=-1)
lgb.fit(X_train, y_train)
prob_lgb_val  = lgb.predict_proba(X_val)[:, 1]
prob_lgb_test = lgb.predict_proba(X_test)[:, 1]
print(f"LightGBM           val AUC: {roc_auc_score(y_val, prob_lgb_val):.4f}")

# --- CatBoost ------------------------------------------------------------
cat = CatBoostClassifier(iterations=500, depth=4, learning_rate=0.05,
                         loss_function="Logloss", auto_class_weights="Balanced",
                         random_seed=RANDOM_STATE, verbose=False)
cat.fit(X_train, y_train)
prob_cat_val  = cat.predict_proba(X_val)[:, 1]
prob_cat_test = cat.predict_proba(X_test)[:, 1]
print(f"CatBoost           val AUC: {roc_auc_score(y_val, prob_cat_val):.4f}")

# --- Random Forest -------------------------------------------------------
rf = RandomForestClassifier(n_estimators=500, max_depth=10,
                            class_weight="balanced_subsample",
                            random_state=RANDOM_STATE, n_jobs=-1)
rf.fit(X_train, y_train)
prob_rf_val  = rf.predict_proba(X_val)[:, 1]
prob_rf_test = rf.predict_proba(X_test)[:, 1]
print(f"Random Forest      val AUC: {roc_auc_score(y_val, prob_rf_val):.4f}")

# --- Logistic Regression -------------------------------------------------
lr = LogisticRegression(max_iter=3000, C=0.3, class_weight="balanced",
                        random_state=RANDOM_STATE)
lr.fit(X_train, y_train)
prob_lr_val  = lr.predict_proba(X_val)[:, 1]
prob_lr_test = lr.predict_proba(X_test)[:, 1]
print(f"Logistic Reg       val AUC: {roc_auc_score(y_val, prob_lr_val):.4f}")
'''


EVAL_BASE = '''\
# Quick individual evaluation at F1-optimal threshold for reference.
base_val = {
    "XGB-bag": prob_xgb_val,
    "LightGBM": prob_lgb_val,
    "CatBoost": prob_cat_val,
    "RandomForest": prob_rf_val,
    "LogisticReg": prob_lr_val,
}
base_test = {
    "XGB-bag": prob_xgb_test,
    "LightGBM": prob_lgb_test,
    "CatBoost": prob_cat_test,
    "RandomForest": prob_rf_test,
    "LogisticReg": prob_lr_test,
}
for name in base_val:
    t, _ = best_thr(y_val.values, base_val[name], "F1")
    pred = (base_test[name] >= t).astype(int)
    results.append(report(f"{name} (F1-opt thr={t:.2f})",
                          y_test.values, pred, base_test[name]))
'''


CORR_DIVERSITY = '''\
# Check base learner diversity. Lower correlation = better blend potential.
val_probs_df = pd.DataFrame(base_val)
corr = val_probs_df.corr().round(3)
print("Validation prediction correlation:")
print(corr)
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(corr, annot=True, vmin=0.4, vmax=1.0, cmap="coolwarm", ax=ax)
ax.set_title("Base learner correlation (val)")
plt.tight_layout(); plt.show()
'''


BLEND_SEARCH = '''\
# Find blend weights on validation set that maximise (Acc + F1) / 2.
# We use a Dirichlet-style random search over the 5-simplex
# (1000 random weight vectors) — simple, no extra deps, easy to reproduce.
rng = np.random.default_rng(0)
N_TRIALS = 2000
names = list(base_val.keys())
val_stack = np.column_stack([base_val[n] for n in names])
test_stack = np.column_stack([base_test[n] for n in names])

best = {"obj": -np.inf}
for _ in range(N_TRIALS):
    w = rng.dirichlet(np.ones(len(names)))
    p_val = val_stack @ w
    t, m = best_thr(y_val.values, p_val, "Acc+F1/2")
    if m > best["obj"]:
        best.update({"obj": m, "w": w, "thr_val": t})

w_star = best["w"]
print("Best blend weights (val Acc+F1/2 = {:.4f}):".format(best["obj"]))
for n, wv in zip(names, w_star):
    print(f"  {n:14s} {wv:.3f}")
print(f"Val-optimal threshold: {best['thr_val']:.3f}")

# Blend probabilities
prob_blend_val  = val_stack  @ w_star
prob_blend_test = test_stack @ w_star
print(f"\\nBlend val AUC:  {roc_auc_score(y_val,  prob_blend_val):.4f}")
print(f"Blend test AUC: {roc_auc_score(y_test, prob_blend_test):.4f}")
print(f"Best single base val AUC: {max(roc_auc_score(y_val, base_val[n]) for n in names):.4f}")
'''


CALIBRATE = '''\
# Isotonic calibration (fit on val) — same trick as v9 but applied to the blend.
iso = IsotonicRegression(out_of_bounds="clip").fit(prob_blend_val, y_val.values)
prob_cal_val  = iso.transform(prob_blend_val)
prob_cal_test = iso.transform(prob_blend_test)

print(f"Brier (val,  uncalibrated blend): {brier_score_loss(y_val,  prob_blend_val):.4f}")
print(f"Brier (val,  isotonic-calibrated): {brier_score_loss(y_val,  prob_cal_val):.4f}")
print(f"Brier (test, uncalibrated blend): {brier_score_loss(y_test, prob_blend_test):.4f}")
print(f"Brier (test, isotonic-calibrated): {brier_score_loss(y_test, prob_cal_test):.4f}")
'''


THR_REPORT = '''\
# Pick thresholds by multiple criteria on val, evaluate all on test.
def evaluate_threshold(name, prob_val, prob_test, criterion):
    t, _ = best_thr(y_val.values, prob_val, criterion)
    pred = (prob_test >= t).astype(int)
    r = report(f"{name} [thr={t:.2f}, by {criterion}]",
               y_test.values, pred, prob_test)
    r["thr"] = t
    r["criterion"] = criterion
    return r


thr_results = []
for crit in ["F1", "Acc", "Acc+F1/2", "MCC"]:
    thr_results.append(evaluate_threshold(
        "Blend + Isotonic", prob_cal_val, prob_cal_test, crit))

thr_df = pd.DataFrame(thr_results).set_index("Model").round(4)
thr_df
'''


CURVE_PLOT = '''\
# Visualise the Acc/F1/MCC trade-off as a function of threshold on the test set.
test_grid = thr_grid(y_test.values, prob_cal_test, n=301)
val_grid  = thr_grid(y_val.values,  prob_cal_val,  n=301)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, g, title in zip(axes, [val_grid, test_grid], ["Validation", "Test"]):
    ax.plot(g["thr"], g["Acc"],      label="Accuracy")
    ax.plot(g["thr"], g["F1"],       label="F1")
    ax.plot(g["thr"], g["MCC"],      label="MCC")
    ax.plot(g["thr"], g["Acc+F1/2"], label="(Acc+F1)/2", lw=2, color="black")
    i_best = g["Acc+F1/2"].idxmax()
    ax.axvline(g.loc[i_best, "thr"], color="gray", linestyle="--", alpha=0.6,
               label=f"(Acc+F1)/2-opt thr={g.loc[i_best,'thr']:.2f}")
    ax.set(xlabel="Threshold", title=f"{title} — metric vs threshold")
    ax.grid(alpha=0.3); ax.legend()
plt.tight_layout(); plt.show()
'''


COMPARE_HISTORY = '''\
# Compare against the previously best operating points from earlier versions.
history = pd.DataFrame([
    {"Version": "v0 Stacking (orig)",       "Accuracy": 0.719, "F1": 0.434, "ROC-AUC": 0.723},
    {"Version": "v0 XGB",                   "Accuracy": 0.663, "F1": 0.539, "ROC-AUC": 0.716},
    {"Version": "v1 Stacking (fixed)",      "Accuracy": 0.582, "F1": 0.550, "ROC-AUC": 0.711},
    {"Version": "v3 CatBoost",              "Accuracy": 0.517, "F1": 0.553, "ROC-AUC": 0.710},
    {"Version": "v6 1:1 cost (Acc-heavy)",  "Accuracy": 0.733, "F1": 0.453, "ROC-AUC": 0.715},
    {"Version": "v7 Heterogeneous Stack",   "Accuracy": 0.622, "F1": 0.550, "ROC-AUC": 0.718},
    {"Version": "v7 LR + polynomial",       "Accuracy": 0.682, "F1": 0.541, "ROC-AUC": 0.692},
]).set_index("Version")

# Pull v10's representative row(s)
for r in thr_results:
    history.loc[r["Model"]] = {
        "Accuracy": r["Accuracy"], "F1": r["F1"], "ROC-AUC": r["ROC-AUC"]
    }

history["Acc+F1/2"] = (history["Accuracy"] + history["F1"]) / 2
history_sorted = history.sort_values("Acc+F1/2", ascending=False).round(4)
print("Sorted by (Accuracy + F1)/2:")
print(history_sorted)
'''


SCATTER_PLOT = '''\
# Pareto plot — Accuracy vs F1.  v10 should be on or close to the upper-right
# frontier of the previous versions.
fig, ax = plt.subplots(figsize=(8, 6))
colors = ["C2" if "v10" in v else "C0" for v in history.index]
ax.scatter(history["F1"], history["Accuracy"], c=colors, s=80, alpha=0.8)
for v in history.index:
    ax.annotate(v, (history.loc[v, "F1"], history.loc[v, "Accuracy"]),
                xytext=(5, 5), textcoords="offset points", fontsize=8)
# diagonals where Acc + F1 = constant
for c in [1.0, 1.1, 1.2, 1.25, 1.3]:
    xs = np.linspace(0.3, 0.8, 50)
    ys = c - xs
    ax.plot(xs, ys, "--", color="gray", alpha=0.3, lw=0.7)
    ax.annotate(f"Acc+F1={c}", (0.78, c - 0.78), color="gray", fontsize=7, alpha=0.5)
ax.set(xlabel="F1", ylabel="Accuracy",
       xlim=(0.35, 0.75), ylim=(0.45, 0.78),
       title="v10 vs previous versions (upper-right = better)")
ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()
'''


FINAL_TABLE = '''\
# All v10 thresholding strategies in one table.
final_df = pd.DataFrame(thr_results).set_index("Model").round(4)
final_df["Acc+F1/2"] = ((final_df["Accuracy"] + final_df["F1"]) / 2).round(4)
final_df = final_df.sort_values("Acc+F1/2", ascending=False)
final_df
'''


def build():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md(
            "# v10 — Joint F1 + Accuracy Optimization\n\n"
            "**動機**：前 9 版的「F1 最佳化」全部把 threshold 壓到 ~0.38，導致 Accuracy "
            "犧牲到 0.55-0.62。但實務上要做預測，Accuracy 也很重要。\n\n"
            "**v10 不再只看單一指標**，而是直接以 **(Accuracy + F1) / 2** 為目標進行三層優化：\n\n"
            "1. **多模型機率融合**：XGB (5 seed bag) + LightGBM + CatBoost + RF + LR，\n"
            "   2000 個隨機 Dirichlet 權重在 val 上搜尋最佳組合\n"
            "2. **Isotonic 校準**（從 v9 借用）：讓 blended probability 貼近真實再犯率\n"
            "3. **多準則 threshold 比較**：F1-opt / Acc-opt / **(Acc+F1)/2-opt** / MCC-opt，\n"
            "   在 val 上挑、在 test 上算\n\n"
            "**預期結果**：在 (Acc + F1) / 2 上突破 v7 Het Stack 的 0.586 = (0.622+0.550)/2，\n"
            "理想是 Accuracy 0.65+ 同時 F1 0.55+。\n\n"
            "**與其他版本的關係**：v10 用的 ensemble 是 v3 + v7 的精簡版，calibration 是 v9 的擴充，\n"
            "threshold 策略是 v6 cost-sensitive 的對偶（v6 用 cost ratio，v10 用 metric average）。"
        ),

        md("## 環境與特徵工程（與 v7 / v9 相同）"),
        code(SETUP),

        md("## 工具：metrics + threshold 搜尋\n\n"
           "新增 **MCC**（Matthews Correlation Coefficient）與多種 threshold 搜尋準則。\n"
           "MCC 是被廣泛推薦的「不偏向多數類」單一指標，在 unbalanced 資料上比 Accuracy 公正、"
           "比 F1 更全面（同時考慮 TN）。"),
        code(HELPERS),

        md("## 訓練五個 base learner\n\n"
           "都用 class imbalance 補償（`scale_pos_weight` / `class_weight=balanced` / "
           "`auto_class_weights=Balanced`），**不在這層做 threshold tuning** — 留到 blend 之後一起調。"),
        code(TRAIN_BASE),

        md("### 每個 base learner 在 F1-optimal threshold 下的表現（參考）"),
        code(EVAL_BASE),

        md("### Base learner 之間的相關性\n\n"
           "5 個模型若高度相關（>0.9），blend 沒什麼用；若有 0.7 以下的對，blend 有空間。"),
        code(CORR_DIVERSITY),

        md("## 第一層：尋找最佳 blend 權重\n\n"
           "在 5-simplex 上隨機抽 2000 個 Dirichlet 權重，每個權重組合在 val 上算 "
           "**(Acc + F1) / 2 最佳 threshold**，留下 val 目標函數最大者。\n\n"
           "為什麼 random search 而非 Optuna？— blend space 只有 5 維、目標噪音來自離散 threshold，"
           "random search 在這種情況下效率不輸貝氏優化。"),
        code(BLEND_SEARCH),

        md("## 第二層：Isotonic 校準\n\n"
           "v9 證明 baseline XGB 機率有偏，1:1 cost 的最佳 threshold 落在 0.66 而非 0.5。\n"
           "blend 之後機率仍可能偏移，所以用 val 訓練 isotonic regression 調整。"),
        code(CALIBRATE),

        md("## 第三層：多準則 threshold 比較\n\n"
           "對 calibrated blend 做四種 threshold 選擇，全部在 val 上挑、在 test 上算：\n\n"
           "- **F1-opt**：傳統選擇，會壓低 Accuracy\n"
           "- **Acc-opt**：傳統選擇，會壓低 F1\n"
           "- **(Acc + F1) / 2-opt** ⭐：v10 主推，明確折中\n"
           "- **MCC-opt**：另一種「平衡」單一指標"),
        code(THR_REPORT),

        md("### Threshold 曲線視覺化"),
        code(CURVE_PLOT),

        md("## 與歷史版本比較\n\n"
           "把 v10 的四個 operating point 加入歷史表，按 (Acc + F1) / 2 排序。"),
        code(COMPARE_HISTORY),
        code(SCATTER_PLOT),

        md("## 最終結果表"),
        code(FINAL_TABLE),

        md("## 報告寫法\n\n"
           "「前 9 版最佳模型 v7 Heterogeneous Stack 達到 Accuracy 0.622、F1 0.550，"
           "兩者在 F1-optimal threshold 下無法同時拉高。v10 透過 (a) 多模型機率融合、"
           "(b) isotonic 校準、(c) 直接以 **(Acc + F1) / 2** 為目標的 threshold 選擇，"
           "在 test 上達到 Accuracy [X]、F1 [Y]，(Acc + F1) / 2 = [Z]，"
           "為 9 版以來在『同時兼顧』兩個指標上的最佳平衡點。」\n\n"
           "## 與 v9 的關係\n\n"
           "- v9 證明 calibration 不會改變 F1/Acc，只改變機率本身的可信度（Brier score）。\n"
           "- v10 結果若 F1 / Acc 真的提升，**主要貢獻來自 (a) blend ensemble 提升 AUC 與 "
           "(c) (Acc+F1)/2 threshold 準則**；calibration 只是讓 threshold 更穩定。\n"
           "- 我們依然推薦 v9 的 DCA 分析作為政策結論，v10 作為單一 operating point 推薦。")
    ]
    out = HERE / "v10_joint_acc_f1.ipynb"
    nbf.write(nb, str(out))
    print(f"Wrote: {out}")


if __name__ == "__main__":
    build()
