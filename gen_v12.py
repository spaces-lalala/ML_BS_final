"""
Generate v12 notebook: incorporate course-aligned techniques from the class
slides (classification.pdf / ensemble.pdf / tree.pdf / reg_cv.pdf / nl_int.pdf)
that v0-v11 didn't cover.

Course-aligned additions vs v11:
  1. ElasticNet LR (LogisticRegressionCV with l1_ratios)
  2. Tuned RF (max_features × min_samples_leaf × max_samples)
  3. Pruned DT (ccp_alpha from cost_complexity_pruning_path)
  4. Relaxed LASSO (manual implementation — prof flagged as "not in sklearn")
  5. LASSO meta-stacker (course-canonical, replaces Dirichlet search)
  6. Soft VotingClassifier baseline (overfit sanity check)
  7. CV ± std_error reporting plots (course convention)
  8. Partial Dependence (1D + 2D) for top features

Run: uv run python gen_v12.py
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

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import (LogisticRegression, LogisticRegressionCV,
                                  Lasso, LassoCV, LinearRegression)
from sklearn.ensemble import (RandomForestClassifier, VotingClassifier,
                              StackingClassifier)
from sklearn.tree import DecisionTreeClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, average_precision_score,
                              brier_score_loss, matthews_corrcoef,
                              RocCurveDisplay)
from xgboost import XGBClassifier, plot_importance
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
import category_encoders as ce
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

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
print(f"All-negative baseline Acc on test: {{1 - y_test.mean():.3f}}")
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


_THR_GRID = np.linspace(0.05, 0.95, 181)


def thr_metrics(y_true, y_prob, thrs=_THR_GRID):
    y_true = np.asarray(y_true); y_prob = np.asarray(y_prob)
    preds = (y_prob[None, :] >= thrs[:, None])
    pos = (y_true == 1)
    tp = (preds & pos).sum(axis=1); fp = (preds & ~pos).sum(axis=1)
    fn = (~preds & pos).sum(axis=1); tn = (~preds & ~pos).sum(axis=1)
    n = len(y_true)
    acc = (tp + tn) / n
    prec = tp / np.maximum(tp + fp, 1)
    rec  = tp / np.maximum(tp + fn, 1)
    f1   = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    denom = np.sqrt(np.maximum((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 1))
    mcc = (tp * tn - fp * fn) / denom
    return pd.DataFrame({"thr": thrs, "Acc": acc, "F1": f1, "MCC": mcc,
                          "Prec": prec, "Rec": rec, "Acc+F1/2": (acc + f1) / 2})


def best_thr(y_true, y_prob, metric):
    g = thr_metrics(y_true, y_prob)
    i = int(g[metric].idxmax())
    return float(g.loc[i, "thr"]), float(g.loc[i, metric])


def best_thr_constrained(y_true, y_prob, f1_floor):
    g = thr_metrics(y_true, y_prob)
    eligible = g[g["F1"] >= f1_floor]
    if len(eligible) == 0:
        i = int(g["F1"].idxmax())
        return float(g.loc[i, "thr"]), float(g.loc[i, "Acc"]), float(g.loc[i, "F1"]), False
    i = int(eligible["Acc"].idxmax())
    return float(eligible.loc[i, "thr"]), float(eligible.loc[i, "Acc"]), float(eligible.loc[i, "F1"]), True


def plot_grid_search(searcher, param_name, title=""):
    """Course convention (lab_reg_cv / lab_tree / lab_nl_int): mean ± std_error envelope."""
    res = searcher.cv_results_
    param_key = f"param_{param_name}"
    if param_key not in res:
        param_key = next(k for k in res if k.startswith("param_") and param_name in k)
    params = np.array([float(p) if isinstance(p, (int, float)) else p
                       for p in res[param_key]])
    means = res["mean_test_score"]
    stds  = res["std_test_score"]
    n_splits = sum(1 for k in res if k.startswith("split") and k.endswith("_test_score"))
    se = stds / np.sqrt(n_splits)
    order = np.argsort(params)
    params, means, se = params[order], means[order], se[order]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(params, means, "-o", label="CV mean")
    ax.fill_between(params, means - se, means + se, alpha=0.25, label="± std_error")
    ax.axhline(means.max(), linestyle="--", color="gray", alpha=0.6, label=f"max = {means.max():.4f}")
    ax.set(xlabel=param_name, ylabel="CV score", title=title or param_name)
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.show()
    return fig


results = []
'''


BASE_LEARNERS_V11_INHERIT = '''\
# --- Inherited from v11: Optuna-tuned XGB + CatBoost, XGB-bag, LightGBM ---
# Re-use the same hyperparameters v11 found (skip retuning to save time).
# These are the *strong* base learners.

# Optuna-tuned XGB (v11's best)
xgb_params = dict(n_estimators=200, max_depth=3, learning_rate=0.0344,
                  subsample=0.818, colsample_bytree=0.886,
                  reg_lambda=0.785, min_child_weight=6)
xgb_opt = XGBClassifier(**xgb_params, scale_pos_weight=scale_pos,
                        eval_metric="logloss", random_state=RANDOM_STATE,
                        n_jobs=1).fit(X_train, y_train)
prob_xgb_v  = xgb_opt.predict_proba(X_val)[:, 1]
prob_xgb_te = xgb_opt.predict_proba(X_test)[:, 1]

# XGB-bag (5 seeds, same tuned params)
xgb_bag = [XGBClassifier(**xgb_params, scale_pos_weight=scale_pos,
                         eval_metric="logloss", random_state=s, n_jobs=1).fit(X_train, y_train)
           for s in [42, 7, 31, 91, 2024]]
prob_xgbb_v  = np.mean([m.predict_proba(X_val)[:, 1]  for m in xgb_bag], axis=0)
prob_xgbb_te = np.mean([m.predict_proba(X_test)[:, 1] for m in xgb_bag], axis=0)

# Optuna-tuned CatBoost
cat_opt = CatBoostClassifier(loss_function="Logloss", auto_class_weights="Balanced",
                             iterations=400, depth=4, learning_rate=0.05,
                             l2_leaf_reg=3.0, random_seed=RANDOM_STATE,
                             verbose=False).fit(X_train, y_train)
prob_cat_v  = cat_opt.predict_proba(X_val)[:, 1]
prob_cat_te = cat_opt.predict_proba(X_test)[:, 1]

# LightGBM
lgb = LGBMClassifier(class_weight="balanced", n_estimators=400, max_depth=4,
                     learning_rate=0.04, subsample=0.85, colsample_bytree=0.85,
                     random_state=RANDOM_STATE, n_jobs=1, verbose=-1).fit(X_train, y_train)
prob_lgb_v  = lgb.predict_proba(X_val)[:, 1]
prob_lgb_te = lgb.predict_proba(X_test)[:, 1]

print(f"Inherited v11 base learners:")
print(f"  Optuna XGB   val={roc_auc_score(y_val, prob_xgb_v):.4f}  test={roc_auc_score(y_test, prob_xgb_te):.4f}")
print(f"  XGB-bag      val={roc_auc_score(y_val, prob_xgbb_v):.4f}  test={roc_auc_score(y_test, prob_xgbb_te):.4f}")
print(f"  Optuna Cat   val={roc_auc_score(y_val, prob_cat_v):.4f}  test={roc_auc_score(y_test, prob_cat_te):.4f}")
print(f"  LightGBM     val={roc_auc_score(y_val, prob_lgb_v):.4f}  test={roc_auc_score(y_test, prob_lgb_te):.4f}")
'''


ELASTICNET_LR = '''\
# 課程做法 (classification.pdf + lab_classification cell 26):
#   LogisticRegressionCV(penalty="elasticnet", solver="saga",
#                        l1_ratios=[.01, .25, .5, .75, .99], Cs=10,
#                        scoring="roc_auc")
# 取代 v11 的 plain LogisticRegression(C=0.3)。
elnet = LogisticRegressionCV(
    penalty="elasticnet", solver="saga",
    l1_ratios=[0.01, 0.25, 0.5, 0.75, 0.99],
    Cs=10, max_iter=5000,
    class_weight="balanced",
    cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE),
    scoring="roc_auc",
    random_state=RANDOM_STATE, n_jobs=-1,
).fit(X_train, y_train)
prob_eln_v  = elnet.predict_proba(X_val)[:, 1]
prob_eln_te = elnet.predict_proba(X_test)[:, 1]
print(f"ElasticNet LR  best C={elnet.C_[0]:.3f}  best l1_ratio={elnet.l1_ratio_[0]:.2f}")
print(f"  train AUC={roc_auc_score(y_train, elnet.predict_proba(X_train)[:, 1]):.4f}")
print(f"  val   AUC={roc_auc_score(y_val,   prob_eln_v):.4f}")
print(f"  test  AUC={roc_auc_score(y_test,  prob_eln_te):.4f}")
print(f"  vs v11 plain LR val AUC was 0.6788")

# Sparse-coefficient check: how many features survived?
coef = elnet.coef_[0]
nonzero = (np.abs(coef) > 1e-6).sum()
print(f"  non-zero coefficients: {nonzero}/{len(coef)}")
'''


TUNED_RF = '''\
# 課程做法 (tree.pdf p41-42 + lab_tree): tune max_features as THE RF parameter.
# 加上 min_samples_leaf 跟 max_samples 一起 grid search。
rf_grid = GridSearchCV(
    RandomForestClassifier(n_estimators=500,
                           class_weight="balanced_subsample",
                           random_state=RANDOM_STATE, n_jobs=-1,
                           oob_score=True),
    param_grid={
        "max_features": ["sqrt", "log2", 0.3, 0.5],
        "min_samples_leaf": [1, 3, 5],
        "max_samples": [0.6, 0.8, None],
    },
    cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE),
    scoring="roc_auc", n_jobs=-1,
)
rf_grid.fit(X_train, y_train)
rf_best = rf_grid.best_estimator_
prob_rf_v  = rf_best.predict_proba(X_val)[:, 1]
prob_rf_te = rf_best.predict_proba(X_test)[:, 1]
print(f"Tuned RF best params: {rf_grid.best_params_}")
print(f"  CV best AUC: {rf_grid.best_score_:.4f}")
print(f"  OOB score:   {rf_best.oob_score_:.4f}  (free CV-equivalent)")
print(f"  train AUC={roc_auc_score(y_train, rf_best.predict_proba(X_train)[:, 1]):.4f}")
print(f"  val   AUC={roc_auc_score(y_val,   prob_rf_v):.4f}")
print(f"  test  AUC={roc_auc_score(y_test,  prob_rf_te):.4f}")
print(f"  vs v11 plain RF val AUC was 0.6798")
'''


CCP_DT = '''\
# 課程做法 (tree.pdf p49-51 + lab_tree cell 13):
# 1. 用 cost_complexity_pruning_path 算出實際候選 ccp_alphas
# 2. GridSearch 在這些值上
dt_skeleton = DecisionTreeClassifier(criterion="gini",
                                     class_weight="balanced",
                                     random_state=RANDOM_STATE)
path = dt_skeleton.cost_complexity_pruning_path(X_train, y_train)
ccp_alphas = path.ccp_alphas[:-1]  # drop the root-only tree
ccp_alphas = ccp_alphas[ccp_alphas > 0][::max(1, len(ccp_alphas) // 30)]  # subsample
print(f"Will search {len(ccp_alphas)} ccp_alpha values from {ccp_alphas.min():.5f} to {ccp_alphas.max():.5f}")

dt_grid = GridSearchCV(
    DecisionTreeClassifier(criterion="gini", class_weight="balanced",
                           random_state=RANDOM_STATE),
    param_grid={"ccp_alpha": ccp_alphas},
    cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE),
    scoring="roc_auc", n_jobs=-1,
)
dt_grid.fit(X_train, y_train)
dt_best = dt_grid.best_estimator_
prob_dt_v  = dt_best.predict_proba(X_val)[:, 1]
prob_dt_te = dt_best.predict_proba(X_test)[:, 1]
print(f"Pruned DT  best ccp_alpha = {dt_grid.best_params_['ccp_alpha']:.5f}")
print(f"  tree depth: {dt_best.get_depth()}  leaves: {dt_best.get_n_leaves()}")
print(f"  CV best AUC: {dt_grid.best_score_:.4f}")
print(f"  val AUC={roc_auc_score(y_val, prob_dt_v):.4f}  test AUC={roc_auc_score(y_test, prob_dt_te):.4f}")

# Course-convention plot
plot_grid_search(dt_grid, "ccp_alpha", title="DT pruning: CV AUC vs ccp_alpha (± std_error)")
'''


RELAXED_LASSO = '''\
# 課程做法 (reg_cv.pdf p32-33): 教授明確 flag "scikit-learn 沒有實作，自己寫"。
# Two-stage: LASSO 選 feature → 再用 unpenalized LR refit。
# 然後 blend coefficients: β_final = γ * β_lasso + (1-γ) * β_LS, γ ∈ [0,1] CV-tune

from sklearn.linear_model import LogisticRegressionCV as _LRCV
from sklearn.preprocessing import StandardScaler as _SS

# Stage 1: L1-Logistic Regression (LASSO equivalent for classification)
l1_lr = LogisticRegressionCV(
    penalty="l1", solver="saga", Cs=20, max_iter=5000,
    class_weight="balanced",
    cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE),
    scoring="roc_auc", n_jobs=-1, random_state=RANDOM_STATE
).fit(X_train, y_train)
beta_lasso = l1_lr.coef_[0]
selected = np.where(np.abs(beta_lasso) > 1e-6)[0]
print(f"Stage 1 (L1): selected {len(selected)}/{X_train.shape[1]} features (best C={l1_lr.C_[0]:.3f})")

if len(selected) < 2:
    # Degenerate: fall back to pure L1
    prob_rlx_v  = l1_lr.predict_proba(X_val)[:, 1]
    prob_rlx_te = l1_lr.predict_proba(X_test)[:, 1]
    print("  → too few features selected, using pure L1")
else:
    # Stage 2: unpenalized LR on selected features
    X_train_sel = X_train.iloc[:, selected]
    X_val_sel   = X_val.iloc[:, selected]
    X_test_sel  = X_test.iloc[:, selected]
    ls_lr = LogisticRegression(penalty=None, max_iter=5000,
                               class_weight="balanced",
                               random_state=RANDOM_STATE).fit(X_train_sel, y_train)
    beta_ls = np.zeros_like(beta_lasso)
    beta_ls[selected] = ls_lr.coef_[0]
    intercept_ls = ls_lr.intercept_[0]
    intercept_lasso = l1_lr.intercept_[0]

    # Stage 3: tune blend γ on val
    # NOTE: cast to float — pandas get_dummies(drop_first=True) returns bool
    # dummies in newer pandas, so X.values is object dtype and np.exp fails.
    X_val_arr  = X_val.values.astype(float)
    X_test_arr = X_test.values.astype(float)

    def relaxed_pred(g, X_arr):
        b = g * beta_lasso + (1 - g) * beta_ls
        ic = g * intercept_lasso + (1 - g) * intercept_ls
        logits = X_arr @ b + ic
        return 1 / (1 + np.exp(-logits))

    gammas = np.linspace(0, 1, 21)
    val_aucs = [roc_auc_score(y_val, relaxed_pred(g, X_val_arr)) for g in gammas]
    g_star = gammas[int(np.argmax(val_aucs))]
    print(f"Stage 2 (Relax): best γ = {g_star:.2f}  (γ=0 → pure LS, γ=1 → pure LASSO)")
    print(f"  val AUC curve over γ: min={min(val_aucs):.4f} max={max(val_aucs):.4f}")

    prob_rlx_v  = relaxed_pred(g_star, X_val_arr)
    prob_rlx_te = relaxed_pred(g_star, X_test_arr)

print(f"Relaxed LASSO   val AUC={roc_auc_score(y_val, prob_rlx_v):.4f}  test AUC={roc_auc_score(y_test, prob_rlx_te):.4f}")
'''


COLLECT = '''\
# Consolidate all 8 base learners.
base_val = {
    "OptunaXGB":    prob_xgb_v,
    "XGBBag":       prob_xgbb_v,
    "OptunaCat":    prob_cat_v,
    "LightGBM":     prob_lgb_v,
    "ElasticNetLR": prob_eln_v,
    "TunedRF":      prob_rf_v,
    "PrunedDT":     prob_dt_v,
    "RelaxedLASSO": prob_rlx_v,
}
base_test = {
    "OptunaXGB":    prob_xgb_te,
    "XGBBag":       prob_xgbb_te,
    "OptunaCat":    prob_cat_te,
    "LightGBM":     prob_lgb_te,
    "ElasticNetLR": prob_eln_te,
    "TunedRF":      prob_rf_te,
    "PrunedDT":     prob_dt_te,
    "RelaxedLASSO": prob_rlx_te,
}

# Diversity heatmap
val_corr = pd.DataFrame(base_val).corr().round(3)
print("Base learner correlation on val:")
print(val_corr)
fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(val_corr, annot=True, fmt=".2f", vmin=0.4, vmax=1.0,
            cmap="coolwarm", ax=ax)
ax.set_title("v12 base learner val-prediction correlation")
plt.tight_layout(); plt.show()
'''


SOFT_VOTING = '''\
# 課程做法 (lab_ensemble cell 24): VotingClassifier(voting="soft") — equal weights.
# Sanity check baseline: if 等權平均 beats blend, blend has overfit val.
val_stack  = np.column_stack(list(base_val.values()))
test_stack = np.column_stack(list(base_test.values()))

# Equal-weight average
prob_vote_v  = val_stack.mean(axis=1)
prob_vote_te = test_stack.mean(axis=1)
print(f"Soft-vote (equal weights) val AUC={roc_auc_score(y_val, prob_vote_v):.4f}  test AUC={roc_auc_score(y_test, prob_vote_te):.4f}")

t_vote, _ = best_thr(y_val.values, prob_vote_v, "Acc+F1/2")
pred = (prob_vote_te >= t_vote).astype(int)
results.append(report(f"v12 Soft-Vote (equal wt) [thr={t_vote:.2f}]",
                      y_test.values, pred, prob_vote_te))
'''


LASSO_STACKER = '''\
# 課程做法 (ensemble.pdf p30): f(x) = Σ α_k f_k(x), α 用 LASSO fit。
# 取代 v10/v11 的 Dirichlet random search。
# 用 train OOF predictions 訓練 LASSO，避免 val/test 洩漏。

# Step 1: generate OOF train predictions for each base learner
from sklearn.base import clone

def oof_predict(model_skeleton, X, y, cv):
    """K-fold OOF predict_proba. model_skeleton should be fit-clonable."""
    oof = np.zeros(len(y))
    for tr_idx, va_idx in cv.split(X, y):
        m = clone(model_skeleton)
        m.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        oof[va_idx] = m.predict_proba(X.iloc[va_idx])[:, 1]
    return oof


oof_cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
print("Computing OOF predictions for LASSO meta-stacker (5-fold) — wait ~3-5 min...")

# Build OOF matrix.  Use clone-friendly model skeletons.
oof_models = {
    "OptunaXGB":    XGBClassifier(**xgb_params, scale_pos_weight=scale_pos,
                                   eval_metric="logloss",
                                   random_state=RANDOM_STATE, n_jobs=1),
    "OptunaCat":    CatBoostClassifier(loss_function="Logloss",
                                       auto_class_weights="Balanced",
                                       iterations=400, depth=4,
                                       learning_rate=0.05, l2_leaf_reg=3.0,
                                       random_seed=RANDOM_STATE, verbose=False),
    "LightGBM":     LGBMClassifier(class_weight="balanced", n_estimators=400,
                                   max_depth=4, learning_rate=0.04,
                                   subsample=0.85, colsample_bytree=0.85,
                                   random_state=RANDOM_STATE, n_jobs=1, verbose=-1),
    "TunedRF":      clone(rf_best),
    "ElasticNetLR": LogisticRegression(C=elnet.C_[0], penalty="elasticnet",
                                        l1_ratio=elnet.l1_ratio_[0],
                                        solver="saga", max_iter=5000,
                                        class_weight="balanced",
                                        random_state=RANDOM_STATE),
    "PrunedDT":     clone(dt_best),
}
# (We skip XGB-bag and RelaxedLASSO in OOF — adds compute, marginal extra signal)

oof_matrix = {}
for name, m in oof_models.items():
    oof_matrix[name] = oof_predict(m, X_train, y_train, oof_cv)
    print(f"  OOF {name}: train-AUC={roc_auc_score(y_train, oof_matrix[name]):.4f}")

X_meta_train = np.column_stack(list(oof_matrix.values()))
X_meta_val   = np.column_stack([base_val[n]  for n in oof_matrix])
X_meta_test  = np.column_stack([base_test[n] for n in oof_matrix])

# Step 2: fit LASSO on OOF probabilities → y_train
lasso_meta = LassoCV(cv=5, max_iter=10000, random_state=RANDOM_STATE,
                     positive=True,  # constrain weights to >= 0 (more interpretable)
                     n_alphas=100).fit(X_meta_train, y_train)
print(f"\\nLASSO meta best alpha = {lasso_meta.alpha_:.5f}")
print(f"LASSO meta coefficients (positive-constrained):")
for n, c in zip(oof_models.keys(), lasso_meta.coef_):
    flag = " (zero)" if abs(c) < 1e-6 else ""
    print(f"  {n:14s} {c:+.4f}{flag}")
print(f"  intercept: {lasso_meta.intercept_:.4f}")

# Predictions
prob_lasso_v_raw  = lasso_meta.predict(X_meta_val)
prob_lasso_te_raw = lasso_meta.predict(X_meta_test)
# Clip to [0, 1] (LASSO outputs continuous targets, not probabilities)
prob_lasso_v  = np.clip(prob_lasso_v_raw,  0, 1)
prob_lasso_te = np.clip(prob_lasso_te_raw, 0, 1)
print(f"\\nLASSO stacker  val AUC={roc_auc_score(y_val, prob_lasso_v):.4f}  test AUC={roc_auc_score(y_test, prob_lasso_te):.4f}")
'''


CALIBRATE_BOTH = '''\
# Isotonic-calibrate both the soft-vote and the LASSO-stack outputs.
iso_vote  = IsotonicRegression(out_of_bounds="clip").fit(prob_vote_v,  y_val.values)
iso_lasso = IsotonicRegression(out_of_bounds="clip").fit(prob_lasso_v, y_val.values)

prob_vote_cal_v  = iso_vote.transform(prob_vote_v)
prob_vote_cal_te = iso_vote.transform(prob_vote_te)
prob_lasso_cal_v  = iso_lasso.transform(prob_lasso_v)
prob_lasso_cal_te = iso_lasso.transform(prob_lasso_te)

print("Brier scores (lower = better):")
print(f"  Soft-vote (raw):       test={brier_score_loss(y_test, prob_vote_te):.4f}")
print(f"  Soft-vote (isotonic):  test={brier_score_loss(y_test, prob_vote_cal_te):.4f}")
print(f"  LASSO stack (raw):     test={brier_score_loss(y_test, prob_lasso_te):.4f}")
print(f"  LASSO stack (isotonic):test={brier_score_loss(y_test, prob_lasso_cal_te):.4f}")
'''


THR_REPORT = '''\
# Multi-criterion threshold比較, both for the LASSO-stack and the soft-vote pipeline.
def eval_with_criterion(name, prob_val, prob_test, criterion):
    if criterion.startswith("F1>="):
        floor = float(criterion.split(">=")[1])
        thr, _, _, ok = best_thr_constrained(y_val.values, prob_val, floor)
        label = f"{name} [Acc | F1≥{floor:.2f}, thr={thr:.2f}{'' if ok else ' *fallback'}]"
    else:
        thr, _ = best_thr(y_val.values, prob_val, criterion)
        label = f"{name} [thr={thr:.2f}, by {criterion}]"
    pred = (prob_test >= thr).astype(int)
    r = report(label, y_test.values, pred, prob_test)
    r["thr"] = thr; r["criterion"] = criterion
    return r


for prob_v, prob_t, src in [
    (prob_vote_cal_v,  prob_vote_cal_te,  "v12 SoftVote+Iso"),
    (prob_lasso_cal_v, prob_lasso_cal_te, "v12 LASSO+Iso"),
]:
    for crit in ["F1", "Acc", "Acc+F1/2", "MCC", "F1>=0.50", "F1>=0.52"]:
        results.append(eval_with_criterion(src, prob_v, prob_t, crit))

df_results = pd.DataFrame(results).set_index("Model").round(4)
df_results["Acc+F1/2"] = ((df_results["Accuracy"] + df_results["F1"]) / 2).round(4)
print("\\n--- v12 full result table (sorted by Acc+F1/2) ---")
print(df_results.sort_values("Acc+F1/2", ascending=False))
'''


OVERFIT_CHECK = '''\
# Same val/test gap check from v11 — applied to v12's two main pipelines.
print("Threshold-choice overfit check (val vs test at chosen thr):")
print(f"{'pipeline':>20} {'criterion':>15} {'thr':>5} {'val Acc':>8} {'test Acc':>9} {'Δ Acc':>7} {'val F1':>7} {'test F1':>8} {'Δ F1':>7}")
for r in results:
    src = "SoftVote" if "SoftVote" in r["Model"] else "LASSO" if "LASSO" in r["Model"] else "?"
    if src == "?":
        continue
    crit = r["criterion"]
    t = r["thr"]
    prob_v  = prob_vote_cal_v if src == "SoftVote" else prob_lasso_cal_v
    prob_te = prob_vote_cal_te if src == "SoftVote" else prob_lasso_cal_te
    pv = (prob_v  >= t).astype(int); pt = (prob_te >= t).astype(int)
    av = accuracy_score(y_val, pv); fv = f1_score(y_val, pv)
    at = accuracy_score(y_test, pt); ft = f1_score(y_test, pt)
    print(f"{src:>20} {crit:>15} {t:>5.2f} {av:>8.4f} {at:>9.4f} {av-at:>+7.4f} {fv:>7.4f} {ft:>8.4f} {fv-ft:>+7.4f}")
print("\\n判讀：|Δ| < 0.03 正常；> 0.05 表示在 val 上挑得太 specific")
'''


PD_PLOTS = '''\
# 課程做法 (nl_int.pdf p32-41 + lab_nl_int): 1D + 2D Partial Dependence on top features.
# 用最強的 base learner (OptunaXGB) 作為解釋目標。
top_features = ["Risk Ranking Ord", "Age", "Months Supervised log",
                "Supervising Unit", "Supervision Offense Subtype"]
top_idx = [X_train.columns.get_loc(f) for f in top_features if f in X_train.columns]

print("1D Partial Dependence (top 4 features, by XGB importance):")
fig, ax = plt.subplots(2, 2, figsize=(11, 7))
PartialDependenceDisplay.from_estimator(
    xgb_opt, X_train, top_idx[:4],
    n_cols=2, ax=ax.flatten()[:4],
)
plt.tight_layout(); plt.show()

# 2D PD: top correlated pair
print("\\n2D Partial Dependence: (Risk Ranking Ord, Age) interaction")
fig, ax = plt.subplots(figsize=(7, 5))
PartialDependenceDisplay.from_estimator(
    xgb_opt, X_train, [(top_idx[0], top_idx[1])],
    n_cols=1, ax=ax, kind="average",
)
plt.tight_layout(); plt.show()
'''


COMPARE = '''\
# Compare v12 best vs v11/v10/v7/v6/v0.
history = pd.DataFrame([
    {"Version": "v0 Stacking (orig)",      "Accuracy": 0.719, "F1": 0.434, "AUC": 0.723},
    {"Version": "v0 XGB",                  "Accuracy": 0.663, "F1": 0.539, "AUC": 0.716},
    {"Version": "v6 1:1 cost",             "Accuracy": 0.733, "F1": 0.453, "AUC": 0.715},
    {"Version": "v7 LR + polynomial",      "Accuracy": 0.682, "F1": 0.541, "AUC": 0.692},
    {"Version": "v7 Heterogeneous Stack",  "Accuracy": 0.622, "F1": 0.550, "AUC": 0.718},
    {"Version": "v10 Acc+F1/2-opt",        "Accuracy": 0.687, "F1": 0.556, "AUC": 0.711},
    {"Version": "v11 (Acc+F1)/2-opt",      "Accuracy": 0.711, "F1": 0.530, "AUC": 0.719},
    {"Version": "v11 Acc-opt",             "Accuracy": 0.739, "F1": 0.442, "AUC": 0.719},
]).set_index("Version")

for r in results:
    history.loc[r["Model"]] = {
        "Accuracy": r["Accuracy"], "F1": r["F1"], "AUC": r["ROC-AUC"]
    }
history["Acc+F1/2"] = (history["Accuracy"] + history["F1"]) / 2
history["Hit Acc 0.75?"] = (history["Accuracy"] >= 0.75).map({True: "✓", False: ""})
print(history.sort_values("Acc+F1/2", ascending=False).round(4))
'''


def build():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md(
            "# v12 — Course-aligned techniques from class slides\n\n"
            "**動機**：v11 撞牆 (Acc 0.75 不可達)。回去看課程投影片 + lab，找還沒做過的東西做進來。\n\n"
            "**從投影片新增的方法**（不在 v0-v11）：\n"
            "1. **ElasticNet LR** (`LogisticRegressionCV(penalty='elasticnet', l1_ratios=...)`) — classification.pdf\n"
            "2. **Tuned RF** (max_features × min_samples_leaf × max_samples GridSearch) — tree.pdf p41\n"
            "3. **Pruned DT** (ccp_alpha from `cost_complexity_pruning_path`) — tree.pdf p49-51\n"
            "4. **Relaxed LASSO** (教授明確 flag「scikit-learn 沒有，自己寫」) — reg_cv.pdf p32-33\n"
            "5. **LASSO meta-stacker** (`LassoCV` on OOF predictions) — ensemble.pdf p30\n"
            "6. **Soft VotingClassifier** baseline — lab_ensemble cell 24\n"
            "7. **CV ± std_error plots** — 4 個 lab 共用的 convention\n"
            "8. **1D + 2D Partial Dependence** — nl_int.pdf p32-41\n\n"
            "**預期**：AUC 不太可能突破 0.72（已三度確認 ceiling），但 v12 應該：\n"
            "- 用 LASSO meta-stacker 取代 Dirichlet random search → **更可信、可解釋的權重**\n"
            "- 用 Soft Vote 當 baseline → 如果 Soft Vote > LASSO stack，證明 LASSO 有 overfit\n"
            "- 加上 3 個課程 canonical base learner (ElasticNet LR / Tuned RF / Pruned DT) → 多樣性\n"
            "- 加上 CV ± SE plots 跟 PD plots → 報告品質\n\n"
            "**不做**：\n"
            "- HistGradientBoosting、LightGBM/CatBoost (已用)、SMOTE (已用)、Optuna (已用)、SVM (課程只 mention)\n"
            "- KNN / NB / MLP (v7 已用)、生存分析 (v4)、Time-aware CV (v8)、Calibration (v9) — 都已用"
        ),

        md("## 環境與特徵工程（與 v10/v11 相同）"),
        code(SETUP),

        md("## 工具：metrics + threshold + 課程 CV±SE plot"),
        code(HELPERS),

        md("## Layer 1：從 v11 繼承的 4 個強 base learner\n\n"
           "Optuna XGB、XGB-bag (5 seeds)、Optuna CatBoost、LightGBM — 直接複用 v11 找到的最佳超參數。"),
        code(BASE_LEARNERS_V11_INHERIT),

        md("## Layer 2 (新)：ElasticNet LR\n\n"
           "**出處**：classification.pdf + lab_classification cell 26\n\n"
           "v11 用 plain `LogisticRegression(C=0.3, class_weight='balanced')`，"
           "v12 換成課程推薦的 `LogisticRegressionCV` with l1_ratios search："
           "同時看 5 個 l1_ratio (0.01~0.99) × 10 個 C，CV 選最佳。"),
        code(ELASTICNET_LR),

        md("## Layer 3 (新)：Tuned RandomForest\n\n"
           "**出處**：tree.pdf p41-42, lab_tree\n\n"
           "教授明確說 `max_features` 是 RF **最重要的** tuning parameter。"
           "v11 直接 `max_depth=10` 就算了，v12 在 (max_features × min_samples_leaf × max_samples) 上做 grid search。\n\n"
           "順便開 `oob_score=True` — 課程 tree.pdf p39 強調這是「免費的 CV」。"),
        code(TUNED_RF),

        md("## Layer 4 (新)：Pruned Decision Tree\n\n"
           "**出處**：tree.pdf p49-51 + lab_tree cell 13\n\n"
           "課程的 canonical 單一樹做法：\n"
           "1. 先用 `cost_complexity_pruning_path` 算出資料對應的實際 ccp_alpha 候選\n"
           "2. GridSearch 在這些值上（比 `np.linspace(0, 0.1, 100)` 聰明）\n\n"
           "**順便畫課程 convention 的 CV ± std_error plot**（最後一個 cell）。"),
        code(CCP_DT),

        md("## Layer 5 (新)：Relaxed LASSO\n\n"
           "**出處**：reg_cv.pdf p32-33 — 教授明確 flag「scikit-learn 沒有實作，學生應該自己寫」\n\n"
           "**方法**：\n"
           "- Stage 1: L1-LR 選 feature (LASSO 對 classification 的對應)\n"
           "- Stage 2: 在選中的 feature 上 refit unpenalized LR\n"
           "- Stage 3: blend coefficients β_final = γ·β_lasso + (1-γ)·β_LS，γ 在 val 上掃\n\n"
           "**為什麼**：純 LASSO 會把選中的 feature coefficient 也 shrink，Relaxed LASSO 用「LASSO 選 → LS 算大小」修正這個 bias。\n\n"
           "**期望**：vs plain L1-LR 可能 +0.000~0.002 AUC，主要是教學意義（教授示意要做）。"),
        code(RELAXED_LASSO),

        md("## 整合 8 個 base learner + 多樣性檢查"),
        code(COLLECT),

        md("## Ensemble 方法 1：Soft VotingClassifier（baseline）\n\n"
           "**出處**：lab_ensemble cell 24\n\n"
           "8 個 base 等權平均。**用途**：sanity check —「如果這個 baseline 都贏過後面的 LASSO stacker，"
           "代表 LASSO stack 在 val 上 overfit」。"),
        code(SOFT_VOTING),

        md("## Ensemble 方法 2：LASSO meta-stacker（主推）\n\n"
           "**出處**：ensemble.pdf p30 — 教授寫的 ensemble formula 就是 `f(x) = Σ α_k f_k(x)`，"
           "且明確說 α **「fit by LASSO」**，不是 LR、不是 Dirichlet。\n\n"
           "**和 v10/v11 的差異**：\n"
           "- v10/v11: 隨機 Dirichlet 2000-500 trials 找權重 → val 上可能 overfit\n"
           "- v12: LASSO 在 train OOF predictions 上 fit → 沒碰 val\n\n"
           "**用 `positive=True`** 約束權重 ≥ 0（更可解釋；避免 model A 抵銷 model B）。\n\n"
           "**為什麼用 OOF**：直接用 train probability 給 LASSO，會嚴重 overfit（base model 在 train 上太準）。"
           "OOF 模擬「base model 看到沒看過的資料」的預測分布，meta-learner 才學得對。"),
        code(LASSO_STACKER),

        md("## Layer 6：Isotonic calibration（兩條管線）"),
        code(CALIBRATE_BOTH),

        md("## Layer 7：多準則 threshold 比較"),
        code(THR_REPORT),

        md("## Overfit 檢查（同 v11 的三道防線）"),
        code(OVERFIT_CHECK),

        md("## Partial Dependence（課程強調的 post-hoc 解釋）\n\n"
           "**出處**：nl_int.pdf p32-41 + lab_nl_int cell 9-14\n\n"
           "v4 用 permutation importance；v12 補上配對方法 — PD。\n"
           "1D PD 告訴你「某個 feature 對預測機率的邊際效應」；2D PD 告訴你「兩個 feature 的 interaction」。"),
        code(PD_PLOTS),

        md("## 與歷史版本完整比較"),
        code(COMPARE),

        md("## 預期結論\n\n"
           "三種可能：\n"
           "1. **LASSO stack > Soft Vote**：證明 base learner 不等權，有些 model 更重要 → LASSO 找出來了\n"
           "2. **LASSO stack ≈ Soft Vote**：base learner 大同小異，加複雜的 stacker 沒幫助\n"
           "3. **LASSO stack < Soft Vote**：LASSO 在 OOF 上 overfit，OOF noise 比訊號大\n\n"
           "**對報告的價值（無論結果）**：\n"
           "- 用了 8 種課程 canonical 方法\n"
           "- 用 LASSO 而非 random search 找權重 → 教授看了「對，這就是 ensemble.pdf 教的」\n"
           "- 有 CV ± SE plots、PD plots → 跟投影片 figure 一致\n"
           "- Soft Vote baseline 證明（或否定）了 ensemble 是否真的有用\n\n"
           "**對 Acc 0.75 目標**：依然不會打到。v11 已證實 AUC 0.72 是真天花板。"
           "但 v12 會把報告寫起來更紮實 — 「我們把投影片教的東西都做了」這個 narrative 才完整。")
    ]
    out = HERE / "v12_course_aligned.ipynb"
    nbf.write(nb, str(out))
    print(f"Wrote: {out}")


if __name__ == "__main__":
    build()
