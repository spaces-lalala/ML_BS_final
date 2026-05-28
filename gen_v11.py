"""
Generate v11 notebook: push Accuracy > 0.75 while keeping F1 reasonable.

Strategy:
  1. Optuna-tune XGB + CatBoost on ROC-AUC (try to lift the AUC ceiling)
  2. Build blend over Optuna-tuned + v10's diverse base learners
  3. Constrained blend search: max Acc s.t. F1 >= 0.50 on val
  4. Isotonic calibration
  5. Constrained threshold search at several F1 floors
  6. Explicit Pareto frontier visualisation

Run: uv run python gen_v11.py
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

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, average_precision_score,
                              brier_score_loss, matthews_corrcoef, fbeta_score)
from xgboost import XGBClassifier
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


# Vectorised threshold scan with Fβ + constrained-Acc support.
_THR_GRID = np.linspace(0.05, 0.95, 181)  # finer than v10 (was 91)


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
    f05  = (1 + 0.25) * prec * rec / np.maximum(0.25 * prec + rec, 1e-9)  # F0.5 (precision-heavy)
    f07  = (1 + 0.49) * prec * rec / np.maximum(0.49 * prec + rec, 1e-9)  # F0.7
    denom = np.sqrt(np.maximum((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 1))
    mcc = (tp * tn - fp * fn) / denom
    return pd.DataFrame({
        "thr": thrs, "Acc": acc, "F1": f1, "F0.5": f05, "F0.7": f07,
        "MCC": mcc, "Prec": prec, "Rec": rec,
        "Acc+F1/2": (acc + f1) / 2,
    })


def best_thr(y_true, y_prob, metric):
    g = thr_metrics(y_true, y_prob)
    i = int(g[metric].idxmax())
    return float(g.loc[i, "thr"]), float(g.loc[i, metric])


def best_thr_constrained(y_true, y_prob, f1_floor):
    """Maximise Accuracy on (y_true, y_prob) subject to F1 >= f1_floor.
    Returns (thr, acc_at_thr, f1_at_thr).  Falls back to F1-opt if no thr clears the floor."""
    g = thr_metrics(y_true, y_prob)
    eligible = g[g["F1"] >= f1_floor]
    if len(eligible) == 0:
        # No threshold meets the floor — return the one with highest F1
        i = int(g["F1"].idxmax())
        return float(g.loc[i, "thr"]), float(g.loc[i, "Acc"]), float(g.loc[i, "F1"]), False
    i = int(eligible["Acc"].idxmax())
    return float(eligible.loc[i, "thr"]), float(eligible.loc[i, "Acc"]), float(eligible.loc[i, "F1"]), True


results = []
'''


TUNE = '''\
# --- Optuna-tuned XGBoost (scoring = ROC-AUC) -----------------------------
# Smaller search space than typical to keep wall time ~2 min on 5-fold CV.
def xgb_objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 600, step=100),
        "max_depth": trial.suggest_int("max_depth", 3, 6),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.1, log=True),
        "subsample": trial.suggest_float("subsample", 0.7, 0.95),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 0.95),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 10.0, log=True),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
    }
    m = XGBClassifier(scale_pos_weight=scale_pos, eval_metric="logloss",
                      random_state=RANDOM_STATE, n_jobs=1, **params)
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    return cross_val_score(m, X_train, y_train, cv=cv,
                           scoring="roc_auc", n_jobs=-1).mean()

xgb_study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
xgb_study.optimize(xgb_objective, n_trials=40, show_progress_bar=False)
print(f"XGB Optuna best AUC: {xgb_study.best_value:.4f}")
print(f"XGB Optuna best params: {xgb_study.best_params}")

best_xgb = XGBClassifier(scale_pos_weight=scale_pos, eval_metric="logloss",
                         random_state=RANDOM_STATE, n_jobs=1,
                         **xgb_study.best_params).fit(X_train, y_train)
prob_xgb_val  = best_xgb.predict_proba(X_val)[:, 1]
prob_xgb_test = best_xgb.predict_proba(X_test)[:, 1]


# --- Optuna-tuned CatBoost -----------------------------------------------
def cat_objective(trial):
    params = {
        "iterations": trial.suggest_int("iterations", 300, 700, step=100),
        "depth": trial.suggest_int("depth", 3, 6),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.1, log=True),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0, log=True),
    }
    m = CatBoostClassifier(loss_function="Logloss",
                           auto_class_weights="Balanced",
                           random_seed=RANDOM_STATE, verbose=False, **params)
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    return cross_val_score(m, X_train, y_train, cv=cv,
                           scoring="roc_auc", n_jobs=-1).mean()

cat_study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
cat_study.optimize(cat_objective, n_trials=30, show_progress_bar=False)
print(f"CatBoost Optuna best AUC: {cat_study.best_value:.4f}")

best_cat = CatBoostClassifier(loss_function="Logloss",
                              auto_class_weights="Balanced",
                              random_seed=RANDOM_STATE, verbose=False,
                              **cat_study.best_params).fit(X_train, y_train)
prob_cat_val  = best_cat.predict_proba(X_val)[:, 1]
prob_cat_test = best_cat.predict_proba(X_test)[:, 1]


# --- Multi-seed XGB bag (kept from v10) ----------------------------------
xgb_models = []
for s in [42, 7, 31, 91, 2024]:
    m = XGBClassifier(**xgb_study.best_params,  # reuse tuned hyperparams
                      scale_pos_weight=scale_pos, eval_metric="logloss",
                      random_state=s, n_jobs=1)
    m.fit(X_train, y_train)
    xgb_models.append(m)
prob_xgbbag_val  = np.mean([m.predict_proba(X_val)[:, 1]  for m in xgb_models], axis=0)
prob_xgbbag_test = np.mean([m.predict_proba(X_test)[:, 1] for m in xgb_models], axis=0)


# --- LightGBM ------------------------------------------------------------
lgb = LGBMClassifier(class_weight="balanced", n_estimators=400, max_depth=4,
                     learning_rate=0.04, subsample=0.85, colsample_bytree=0.85,
                     random_state=RANDOM_STATE, n_jobs=1, verbose=-1)
lgb.fit(X_train, y_train)
prob_lgb_val  = lgb.predict_proba(X_val)[:, 1]
prob_lgb_test = lgb.predict_proba(X_test)[:, 1]


# --- Random Forest -------------------------------------------------------
rf = RandomForestClassifier(n_estimators=500, max_depth=10,
                            class_weight="balanced_subsample",
                            random_state=RANDOM_STATE, n_jobs=-1)
rf.fit(X_train, y_train)
prob_rf_val  = rf.predict_proba(X_val)[:, 1]
prob_rf_test = rf.predict_proba(X_test)[:, 1]


# --- Logistic Regression -------------------------------------------------
lr = LogisticRegression(max_iter=3000, C=0.3, class_weight="balanced",
                        random_state=RANDOM_STATE)
lr.fit(X_train, y_train)
prob_lr_val  = lr.predict_proba(X_val)[:, 1]
prob_lr_test = lr.predict_proba(X_test)[:, 1]


print(f"\\nIndividual val AUCs:")
print(f"  Optuna XGB    : {roc_auc_score(y_val, prob_xgb_val):.4f}")
print(f"  Optuna CatBoost: {roc_auc_score(y_val, prob_cat_val):.4f}")
print(f"  XGB bag       : {roc_auc_score(y_val, prob_xgbbag_val):.4f}")
print(f"  LightGBM      : {roc_auc_score(y_val, prob_lgb_val):.4f}")
print(f"  Random Forest : {roc_auc_score(y_val, prob_rf_val):.4f}")
print(f"  Logistic Reg  : {roc_auc_score(y_val, prob_lr_val):.4f}")
print(f"\\nv10 best single base val AUC was 0.6984 — Optuna 提升空間檢查")
'''


OVERFIT_CHECK_BASE = '''\
# Overfitting sanity check: train vs val vs test AUC for each base learner.
# Big train-val gap = the model memorised train; big val-test gap = val itself
# is not representative.  Both are red flags.
def auc_triple(name, p_train, p_val, p_test):
    tr = roc_auc_score(y_train, p_train)
    va = roc_auc_score(y_val,   p_val)
    te = roc_auc_score(y_test,  p_test)
    gap_tr_va = tr - va
    gap_va_te = va - te
    flag = " ⚠️ train>>val" if gap_tr_va > 0.05 else ""
    print(f"  {name:15s} train={tr:.4f}  val={va:.4f}  test={te:.4f}"
          f"  (Δtr-va={gap_tr_va:+.4f}, Δva-te={gap_va_te:+.4f}){flag}")

print("Per-model AUC: train / val / test  (gap > 0.05 train-val = overfit on train)")
auc_triple("Optuna XGB",
           best_xgb.predict_proba(X_train)[:, 1], prob_xgb_val,  prob_xgb_test)
auc_triple("Optuna CatBoost",
           best_cat.predict_proba(X_train)[:, 1], prob_cat_val,  prob_cat_test)
auc_triple("XGB bag",
           np.mean([m.predict_proba(X_train)[:, 1] for m in xgb_models], axis=0),
           prob_xgbbag_val, prob_xgbbag_test)
auc_triple("LightGBM",
           lgb.predict_proba(X_train)[:, 1], prob_lgb_val, prob_lgb_test)
auc_triple("Random Forest",
           rf.predict_proba(X_train)[:, 1], prob_rf_val, prob_rf_test)
auc_triple("Logistic Reg",
           lr.predict_proba(X_train)[:, 1], prob_lr_val, prob_lr_test)
'''


BLEND_CONSTRAINED = '''\
# Constrained blend search: maximise val Acc subject to val F1 >= F1_FLOOR.
# Six base learners → 6-simplex.  3000 Dirichlet draws.

F1_FLOOR = 0.50

base_val = {
    "OptunaXGB":  prob_xgb_val,
    "OptunaCat":  prob_cat_val,
    "XGBBag":     prob_xgbbag_val,
    "LightGBM":   prob_lgb_val,
    "RandomForest": prob_rf_val,
    "LogisticReg":  prob_lr_val,
}
base_test = {
    "OptunaXGB":  prob_xgb_test,
    "OptunaCat":  prob_cat_test,
    "XGBBag":     prob_xgbbag_test,
    "LightGBM":   prob_lgb_test,
    "RandomForest": prob_rf_test,
    "LogisticReg":  prob_lr_test,
}

names = list(base_val.keys())
val_stack  = np.column_stack([base_val[n]  for n in names])
test_stack = np.column_stack([base_test[n] for n in names])

rng = np.random.default_rng(0)
# Reduced from 3000 → 500 to avoid val overfit (6-simplex random search
# converges in ~200 trials; 500 is plenty without exploiting val noise).
N_TRIALS = 500

best = {"acc": -np.inf}
fallback = {"obj": -np.inf}  # used if no blend meets F1 floor
all_trials = []  # for overfit diagnostic — keep top-K to inspect val/test gap

for _ in range(N_TRIALS):
    w = rng.dirichlet(np.ones(len(names)))
    p_val = val_stack @ w
    thr, acc_at, f1_at, ok = best_thr_constrained(y_val.values, p_val, F1_FLOOR)
    all_trials.append((acc_at, f1_at, thr, w, ok))
    # Track best constrained
    if ok and acc_at > best["acc"]:
        best.update({"acc": acc_at, "f1": f1_at, "thr": thr, "w": w})
    # Track fallback: max (Acc+F1)/2 in case no blend meets floor
    obj = (acc_at + f1_at) / 2
    if obj > fallback["obj"]:
        fallback.update({"obj": obj, "thr": thr, "w": w, "acc": acc_at, "f1": f1_at})

if "w" in best:
    w_star = best["w"]
    print(f"Done {N_TRIALS} blend trials — best constrained (val F1 >= {F1_FLOOR}):")
    print(f"  val Acc: {best['acc']:.4f}, val F1: {best['f1']:.4f}, val thr: {best['thr']:.3f}")
else:
    w_star = fallback["w"]
    print(f"No blend met F1 >= {F1_FLOOR} on val — falling back to (Acc+F1)/2 optimum:")
    print(f"  val Acc: {fallback['acc']:.4f}, val F1: {fallback['f1']:.4f}")

print("Best blend weights:")
for n, wv in zip(names, w_star):
    print(f"  {n:14s} {wv:.3f}")

prob_blend_val  = val_stack  @ w_star
prob_blend_test = test_stack @ w_star
print(f"\\nBlend AUC: train n/a (no train blend), val={roc_auc_score(y_val, prob_blend_val):.4f}, "
      f"test={roc_auc_score(y_test, prob_blend_test):.4f}")
print(f"v10 blend test AUC was 0.7154 — 比較")

# ----- Overfit diagnostic: how much does the val-best blend overfit? -----
# Re-evaluate the top-10 val-best blends ON TEST.  If test Acc << val Acc,
# the val-best blend is exploiting val noise.
ok_trials = [t for t in all_trials if t[4]]
ok_trials.sort(key=lambda x: -x[0])  # by val Acc desc
top10 = ok_trials[:10] if ok_trials else []
print(f"\\nTop-10 val-best blends (constrained): how do they actually perform on test?")
print(f"{'rank':>4} {'val Acc':>8} {'val F1':>7} {'test Acc':>9} {'test F1':>8} {'val-test Δ':>11}")
for i, (acc_v, f1_v, thr_v, w, _) in enumerate(top10, 1):
    p_te = test_stack @ w
    pred_te = (p_te >= thr_v).astype(int)
    acc_t = accuracy_score(y_test, pred_te)
    f1_t  = f1_score(y_test, pred_te)
    flag = " ⚠️" if (acc_v - acc_t) > 0.04 else ""
    print(f"{i:>4} {acc_v:>8.4f} {f1_v:>7.4f} {acc_t:>9.4f} {f1_t:>8.4f} {acc_v-acc_t:>+11.4f}{flag}")
print("\\n如果 top-10 平均 val-test Δ Acc > 0.03，blend search 正在 overfit val")
'''


CALIBRATE = '''\
iso = IsotonicRegression(out_of_bounds="clip").fit(prob_blend_val, y_val.values)
prob_cal_val  = iso.transform(prob_blend_val)
prob_cal_test = iso.transform(prob_blend_test)

print(f"Brier (test, uncalib blend): {brier_score_loss(y_test, prob_blend_test):.4f}")
print(f"Brier (test, isotonic):      {brier_score_loss(y_test, prob_cal_test):.4f}")
'''


THR_REPORT = '''\
# Multi-criterion thresholding with constraints.
def evaluate_threshold(name, prob_val, prob_test, criterion):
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


thr_results = []
for crit in ["F1", "Acc", "Acc+F1/2", "MCC", "F0.5", "F0.7",
             "F1>=0.45", "F1>=0.50", "F1>=0.52", "F1>=0.55"]:
    thr_results.append(evaluate_threshold(
        "v11 Blend+Iso", prob_cal_val, prob_cal_test, crit))

thr_df = pd.DataFrame(thr_results).set_index("Model").round(4)
print(thr_df[["Accuracy", "F1", "Precision", "Recall", "MCC", "thr"]])

# ----- Overfit diagnostic for threshold choice -----
# Compute val Acc & F1 at the SAME thresholds we picked, then compare to test.
print("\\nThreshold-choice overfit check (val vs test metrics at the chosen thr):")
print(f"{'criterion':>15} {'thr':>5} {'val Acc':>8} {'test Acc':>9} {'Δ Acc':>7} "
      f"{'val F1':>7} {'test F1':>8} {'Δ F1':>7}")
for r in thr_results:
    t = r["thr"]
    pred_v = (prob_cal_val  >= t).astype(int)
    pred_t = (prob_cal_test >= t).astype(int)
    av = accuracy_score(y_val,  pred_v); fv = f1_score(y_val,  pred_v)
    at = accuracy_score(y_test, pred_t); ft = f1_score(y_test, pred_t)
    print(f"{r['criterion']:>15} {t:>5.2f} {av:>8.4f} {at:>9.4f} {av-at:>+7.4f} "
          f"{fv:>7.4f} {ft:>8.4f} {fv-ft:>+7.4f}")
print("\\n判讀：|Δ| < 0.03 屬正常 (small sample noise)；> 0.05 表示該 threshold 在 val 上挑得太 specific")
'''


PARETO = '''\
# Explicit Pareto frontier: for every val threshold, plot (val Acc, val F1)
# and overlay v10 / v7 / v6 operating points for context.
g_val  = thr_metrics(y_val.values,  prob_cal_val,  thrs=np.linspace(0.05, 0.95, 301))
g_test = thr_metrics(y_test.values, prob_cal_test, thrs=np.linspace(0.05, 0.95, 301))

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, g, title in zip(axes, [g_val, g_test], ["Validation", "Test"]):
    ax.plot(g["F1"], g["Acc"], "-", color="C0", alpha=0.7, lw=1, label="v11 Pareto curve")
    # Annotate special points
    for crit, marker in [("F1", "o"), ("Acc", "^"), ("Acc+F1/2", "s"), ("MCC", "D")]:
        if title == "Test":
            i = int(g[crit].idxmax())
        else:
            i = int(g[crit].idxmax())
        ax.scatter(g.loc[i, "F1"], g.loc[i, "Acc"], s=80, marker=marker,
                   label=f"{crit}-opt thr={g.loc[i, 'thr']:.2f}")
    # Reference operating points (test-only)
    if title == "Test":
        refs = [
            ("v10 Acc+F1/2", 0.687, 0.556, "C2"),
            ("v7 HetStack",  0.622, 0.550, "C3"),
            ("v6 1:1 cost",  0.733, 0.453, "C4"),
        ]
        for nm, a, f, c in refs:
            ax.scatter(f, a, s=120, marker="*", color=c, edgecolor="black",
                       linewidth=0.5, label=nm)
    # Acc = 0.75 reference line
    ax.axhline(0.75, color="red", linestyle=":", alpha=0.5, label="Acc = 0.75 target")
    ax.set(xlabel="F1", ylabel="Accuracy", title=f"{title} — Pareto frontier")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)
plt.tight_layout(); plt.show()
'''


HISTORY = '''\
history = pd.DataFrame([
    {"Version": "v0 Stacking (orig)",      "Accuracy": 0.719, "F1": 0.434},
    {"Version": "v0 XGB",                  "Accuracy": 0.663, "F1": 0.539},
    {"Version": "v6 1:1 cost",             "Accuracy": 0.733, "F1": 0.453},
    {"Version": "v7 LR + polynomial",      "Accuracy": 0.682, "F1": 0.541},
    {"Version": "v7 Heterogeneous Stack",  "Accuracy": 0.622, "F1": 0.550},
    {"Version": "v10 Acc+F1/2-opt",        "Accuracy": 0.687, "F1": 0.556},
    {"Version": "v10 Acc-opt",             "Accuracy": 0.731, "F1": 0.427},
]).set_index("Version")

for r in thr_results:
    history.loc[r["Model"]] = {"Accuracy": r["Accuracy"], "F1": r["F1"]}

history["Acc+F1/2"] = (history["Accuracy"] + history["F1"]) / 2
history["Hit Acc 0.75?"] = (history["Accuracy"] >= 0.75).map({True: "✓", False: ""})
print(history.sort_values("Accuracy", ascending=False).round(4))
'''


def build():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md(
            "# v11 — Pushing Accuracy ≥ 0.75 (without crushing F1)\n\n"
            "**目標**：在不讓 F1 跌破 0.50 的前提下，把 Accuracy 從 v10 的 0.687 推到 **≥ 0.75**。\n\n"
            "**現實檢查**：\n"
            "- 測試集 67.2% 為負類，all-negative baseline = Acc 0.672\n"
            "- v10 Acc-opt (thr=0.47) 得到 Acc 0.731 / F1 0.427 — 這已經是 AUC 0.71 下的精準度上限\n"
            "- 要再推 +0.02 Acc 而不犧牲 F1，**必須先把 AUC 推上去**\n\n"
            "**三個 lever**：\n"
            "1. **Optuna 調 XGB / CatBoost**（scoring=roc_auc, 40+30 trials）— 嘗試突破 AUC 上限\n"
            "2. **Constrained blend 搜尋**：max val Acc s.t. val F1 ≥ 0.50（v10 是 max (Acc+F1)/2）\n"
            "3. **Constrained threshold 搜尋**：F1≥0.45 / 0.50 / 0.52 / 0.55 四種地板，看 Acc 各能爬多高\n\n"
            "**如果 Acc 0.75 不到**：notebook 會明確顯示為什麼（Pareto frontier 上沒這個點），不是黑箱。\n\n"
            "**Overfit 防護**（這版特別強化，三道關卡）：\n"
            "- 每個 base learner 印 **train / val / test AUC**，看 train-val 跟 val-test 落差\n"
            "- Blend 搜尋 trials 從 v10 的 2000 砍到 **500**（避免吃 val noise），並印出 top-10 val-best blends 的 val→test 落差\n"
            "- Threshold 比較表附帶 **每個被選中 threshold 的 val/test Δ Acc & Δ F1**，> 0.05 標警告\n"
            "- **Optuna 跑在 train 上的 5-fold CV**（不碰 val），所以即使 Optuna 找到的最佳 AUC 是 train-CV 數字，val/test 是真實 holdout"
        ),

        md("## 環境與特徵工程（與 v10 / v7 相同）"),
        code(SETUP),

        md("## 工具：metrics + Fβ + 受限搜尋\n\n"
           "新增 **F0.5** / **F0.7**（precision-weighted Fβ） 與 **best_thr_constrained**"
           "（給定 F1 下限、最大化 Acc）。"),
        code(HELPERS),

        md("## 訓練 6 個 base learner（含 Optuna 調過的 XGB / CatBoost）\n\n"
           "Optuna 用 5-fold CV + ROC-AUC scoring，跑 40 + 30 trials。\n"
           "預期 wall time 2-4 分鐘。其餘 4 個（XGB-bag / LGB / RF / LR）沿用 v10 設定。"),
        code(TUNE),

        md("### Overfit 檢查 1：每個 base learner 的 train / val / test AUC\n\n"
           "**讀法**：\n"
           "- `Δtr-va`（train − val AUC）> 0.05 ⚠️ → 該模型 overfit 在 train\n"
           "- `Δva-te`（val − test AUC）> 0.03 → val 不夠代表性，調 val 上的東西要保守"),
        code(OVERFIT_CHECK_BASE),

        md("## 第一層：受限 blend 搜尋\n\n"
           "**v10 vs v11 的關鍵差異**：\n"
           "- v10 目標：max (Acc + F1) / 2 → 自然落在 Acc 0.68 附近\n"
           "- v11 目標：**max Acc s.t. F1 ≥ 0.50** → 自然往 Acc 0.72-0.75 推\n\n"
           "若沒有 blend 滿足 F1 ≥ 0.50 的硬約束，會 fallback 到 (Acc+F1)/2 最大者並標註。\n\n"
           "**Overfit 防護**：\n"
           "1. trial 數從 v10 的 2000 砍到 **500**（6-simplex 隨機搜尋 ~200 trials 就收斂，再多只是吃 val noise）\n"
           "2. 跑完印出 top-10 val-best blend 的 **val/test 落差**，> 0.04 標 ⚠️"),
        code(BLEND_CONSTRAINED),

        md("## 第二層：Isotonic 校準（同 v10）"),
        code(CALIBRATE),

        md("## 第三層：多準則 threshold 比較\n\n"
           "10 種準則，重點看後 4 個 **F1 ≥ X** 約束下能達到的 Acc。\n\n"
           "**Overfit 防護**：除了 test 表，下方還會印 **val vs test 在同一個 threshold 上的落差**——\n"
           "如果某個 threshold 在 val 上看起來很好但 test 差很多（|Δ| > 0.05），表示是在 val 上挑得太 specific。"),
        code(THR_REPORT),

        md("## Pareto frontier 視覺化\n\n"
           "曲線上的每個點都是「某個 threshold 下 (F1, Acc) 對」。\n"
           "**紅色虛線 = Acc 0.75 目標**。"
           "如果曲線只能勉強碰到、F1 已經很低 — 那是 AUC 上限不夠。"),
        code(PARETO),

        md("## 與歷史版本比較"),
        code(HISTORY),

        md("## 預期結論\n\n"
           "三種可能結果：\n"
           "1. **理想情況**：Optuna 把 AUC 推到 0.73+ → constrained threshold 拿到 Acc 0.75+ / F1 0.50+，**達標**\n"
           "2. **接近情況**：Acc 推到 0.74-0.749 但 F1 約 0.45-0.50 → 沒到 0.75 但接近，誠實寫成 v11 sub-optimal\n"
           "3. **撞牆情況**：Acc 仍卡在 0.73-0.74 / F1 < 0.45，證實 AUC 0.72 是真的上限\n\n"
           "三種情況都對報告有貢獻——撞牆本身就是「資料受限」的強力證據。")
    ]
    out = HERE / "v11_acc_focused.ipynb"
    nbf.write(nb, str(out))
    print(f"Wrote: {out}")


if __name__ == "__main__":
    build()
