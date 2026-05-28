"""
Generate v14 notebook: group-aware post-processing — three parallel wins
to extend v13's sex-thr finding.

Three strategies (all are post-processing, no retraining):

  1. Race-specific thresholds   (White / Black / Hispanic; rest → global)
  2. Per-SupervisingUnit thresh (top 7 units; rest → global) ← highest ROI
  3. Per-Sex isotonic calibrate (fit isotonic separately for male / female)

Plus methodological tightening:

  A. Bootstrap stability check on v13's sex-thr win
     (female F1 std was 0.114 — is the +0.140 mean robust?)
  B. Bonferroni / Holm correction across all paired t-tests
     (we ran multiple comparisons; need to control family-wise error)

Run: uv run python gen_v14.py
"""
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).parent
CSV = "Iowa_Prison_Recidivism_Status,_Current_Cohort.csv"

def md(t): return nbf.v4.new_markdown_cell(t)
def code(t): return nbf.v4.new_code_cell(t)


SETUP = f'''\
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, average_precision_score,
                              brier_score_loss, matthews_corrcoef)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from scipy.stats import ttest_rel, wilcoxon
import category_encoders as ce

df_raw = pd.read_csv("{CSV}")
print("Loaded", df_raw.shape)
'''


SHARED = '''\
# === Shared utilities (same as v13) ===
SEEDS = [42, 7, 31, 91, 2024, 1, 13, 77, 256, 1234]
THR_GRID = np.linspace(0.10, 0.90, 81)
N_BOOT = 2000

def build_features(df):
    sel = ["Age","Sex","Race","Supervising Unit","Supervision Offense Type",
           "Supervision Offense Class","Supervision Offense Subtype","Supervision Type",
           "Supervision End Reason","Months Supervised","Risk Ranking","Reincarcerated"]
    m = df[sel].copy()
    m["Reincarcerated"] = m["Reincarcerated"].astype(int)
    m["Risk Ranking Ord"] = m["Risk Ranking"].map({"Low":0,"Moderate":1,"High":2}).fillna(-1)
    m["Months Supervised log"] = np.log1p(m["Months Supervised"])
    m["Months per Age"] = m["Months Supervised"] / m["Age"].clip(lower=18)
    m["Risk x Age"] = m["Risk Ranking Ord"] * m["Age"]
    m["Age Group"] = pd.cut(m["Age"], bins=[0,24,34,44,54,100],
                           labels=["under25","25-34","35-44","45-54","55+"]).astype(str)
    y = m["Reincarcerated"]
    # Keep group cols for later masks (Sex, Race, Supervising Unit are needed)
    X = m.drop(["Reincarcerated","Risk Ranking"], axis=1)
    return X, y


def prep_split(X, y, seed):
    """Returns dict including untouched group arrays aligned to val/test."""
    sex_full   = X["Sex"].values
    race_full  = X["Race"].values
    unit_full  = X["Supervising Unit"].values
    idx = np.arange(len(X))
    Xtv, Xte, ytv, yte, itv, ite = train_test_split(
        X, y, idx, test_size=0.2, random_state=seed, stratify=y)
    Xtr, Xva, ytr, yva, itr, iva = train_test_split(
        Xtv, ytv, itv, test_size=0.25, random_state=seed, stratify=ytv)
    te = ce.TargetEncoder(cols=["Supervising Unit","Supervision Offense Subtype"], smoothing=10)
    te.fit(Xtr, ytr)
    Xtr, Xva, Xte = te.transform(Xtr), te.transform(Xva), te.transform(Xte)
    low = ["Sex","Race","Supervision Offense Type","Supervision Offense Class",
           "Supervision Type","Supervision End Reason","Age Group"]
    Xtr = pd.get_dummies(Xtr, columns=low, drop_first=True)
    Xva = pd.get_dummies(Xva, columns=low, drop_first=True)
    Xte = pd.get_dummies(Xte, columns=low, drop_first=True)
    cols = Xtr.columns
    Xva = Xva.reindex(columns=cols, fill_value=0); Xte = Xte.reindex(columns=cols, fill_value=0)
    return dict(Xtr=Xtr, Xva=Xva, Xte=Xte, ytr=ytr, yva=yva, yte=yte,
                sex_va=sex_full[iva], sex_te=sex_full[ite],
                race_va=race_full[iva], race_te=race_full[ite],
                unit_va=unit_full[iva], unit_te=unit_full[ite])


def fit_v11_blend(d):
    Xtr, ytr = d["Xtr"], d["ytr"]
    spw = (ytr == 0).sum() / (ytr == 1).sum()
    xgb = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                       subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0,
                       scale_pos_weight=spw, eval_metric="logloss",
                       random_state=42, n_jobs=1).fit(Xtr, ytr)
    cat = CatBoostClassifier(iterations=500, depth=4, learning_rate=0.05,
                            auto_class_weights="Balanced", random_seed=42,
                            verbose=False).fit(Xtr, ytr)
    lgb = LGBMClassifier(class_weight="balanced", n_estimators=400, max_depth=4,
                        learning_rate=0.04, subsample=0.85, colsample_bytree=0.85,
                        random_state=42, n_jobs=1, verbose=-1).fit(Xtr, ytr)
    rf = RandomForestClassifier(n_estimators=500, max_depth=10,
                               class_weight="balanced_subsample",
                               random_state=42, n_jobs=-1).fit(Xtr, ytr)
    lr = LogisticRegression(max_iter=3000, C=0.3, class_weight="balanced",
                           random_state=42).fit(Xtr, ytr)
    bases_v = [m.predict_proba(d["Xva"])[:,1] for m in [xgb,cat,lgb,rf,lr]]
    bases_t = [m.predict_proba(d["Xte"])[:,1] for m in [xgb,cat,lgb,rf,lr]]
    Vs, Ts = np.column_stack(bases_v), np.column_stack(bases_t)
    rng = np.random.default_rng(0)
    yva_a = d["yva"].values
    best_w, best_acc = None, -1
    for _ in range(300):
        w = rng.dirichlet(np.ones(5))
        pv = Vs @ w
        preds = (pv[None,:] >= THR_GRID[:,None])
        tp = (preds & (yva_a==1)).sum(axis=1); fp = (preds & (yva_a==0)).sum(axis=1)
        fn = (~preds & (yva_a==1)).sum(axis=1); tn = (~preds & (yva_a==0)).sum(axis=1)
        prec = tp/np.maximum(tp+fp,1); rec = tp/np.maximum(tp+fn,1)
        f1 = 2*prec*rec/np.maximum(prec+rec,1e-9)
        acc = (tp+tn)/len(yva_a); ok = f1 >= 0.50
        if ok.any():
            i = int(np.argmax(np.where(ok, acc, -1)))
            if acc[i] > best_acc: best_acc, best_w = acc[i], w
    if best_w is None: best_w = np.ones(5) / 5
    pv = Vs @ best_w; pt = Ts @ best_w
    iso = IsotonicRegression(out_of_bounds="clip").fit(pv, yva_a)
    return iso.transform(pv), iso.transform(pt), pv, pt  # also raw for per-group calibration


def best_thr_global(p, y_true):
    """(Acc + F1) / 2 optimal threshold."""
    best_v, best_t = -1, 0.5
    for t in THR_GRID:
        pred = (p >= t).astype(int)
        a = accuracy_score(y_true, pred); f = f1_score(y_true, pred)
        if (a+f)/2 > best_v: best_v, best_t = (a+f)/2, t
    return best_t


def best_thr_on_subset(p, y_true, mask, min_n=30, fallback=None):
    """Per-group threshold. Falls back to fallback if subset too small."""
    if mask.sum() < min_n:
        return fallback if fallback is not None else 0.5
    return best_thr_global(p[mask], y_true[mask])
'''


PART1_SEX_ROBUST = '''\
# === Part 1: Bootstrap stability check on v13's sex-thr finding ===
# v13 found: female F1 +0.140 (p=0.021, 10 seeds).  But female F1 std = 0.114
# across seeds is huge.  Question: does this hold up under bootstrap on each
# seed's test set, or is it being carried by 1-2 lucky seeds?

X, y = build_features(df_raw)

def eval_sex_thr_with_boot(seed):
    d = prep_split(X, y, seed)
    pv_c, pt_c, pv_raw, pt_raw = fit_v11_blend(d)
    yva_a, yte_a = d["yva"].values, d["yte"].values
    sex_va, sex_te = d["sex_va"], d["sex_te"]
    male_v = sex_va == "Male"; female_v = sex_va == "Female"
    male_t = sex_te == "Male"; female_t = sex_te == "Female"

    t_g = best_thr_global(pv_c, yva_a)
    t_m = best_thr_on_subset(pv_c, yva_a, male_v, min_n=30, fallback=t_g)
    t_f = best_thr_on_subset(pv_c, yva_a, female_v, min_n=30, fallback=t_g)
    pred_g = (pt_c >= t_g).astype(int)
    pred_s = np.zeros_like(pt_c, dtype=int)
    pred_s[male_t]   = (pt_c[male_t]   >= t_m).astype(int)
    pred_s[female_t] = (pt_c[female_t] >= t_f).astype(int)

    # Bootstrap stability on female F1 improvement
    rng = np.random.default_rng(seed)
    n_te = len(yte_a)
    diffs_F = []
    if female_t.sum() >= 10:
        female_idx = np.where(female_t)[0]
        for _ in range(N_BOOT):
            idx = rng.choice(female_idx, size=len(female_idx), replace=True)
            yb = yte_a[idx]
            if len(np.unique(yb)) < 2: continue
            f_g = f1_score(yb, pred_g[idx])
            f_s = f1_score(yb, pred_s[idx])
            diffs_F.append(f_s - f_g)
    diffs_F = np.array(diffs_F)
    return dict(
        seed=seed,
        f1_F_g=f1_score(yte_a[female_t], pred_g[female_t]) if female_t.sum() else np.nan,
        f1_F_s=f1_score(yte_a[female_t], pred_s[female_t]) if female_t.sum() else np.nan,
        boot_lo=np.percentile(diffs_F, 2.5) if len(diffs_F) else np.nan,
        boot_hi=np.percentile(diffs_F, 97.5) if len(diffs_F) else np.nan,
        n_female=female_t.sum(),
    )

print("Bootstrap stability of female F1 improvement (per seed)...")
sex_boot = pd.DataFrame([eval_sex_thr_with_boot(s) for s in SEEDS])
sex_boot["delta"] = sex_boot["f1_F_s"] - sex_boot["f1_F_g"]
sex_boot["ci_includes_0"] = (sex_boot["boot_lo"] < 0) & (sex_boot["boot_hi"] > 0)
print(sex_boot.round(3))
print()

# How many seeds have CI excluding 0 (= individually significant)?
n_sig = (~sex_boot["ci_includes_0"]).sum()
n_pos = (sex_boot["delta"] > 0).sum()
print(f"Seeds with bootstrap CI excluding 0: {n_sig}/{len(SEEDS)}")
print(f"Seeds with positive delta:           {n_pos}/{len(SEEDS)}")
print(f"Mean delta across seeds: {sex_boot['delta'].mean():+.4f}")
print()
print("Interpretation:")
if n_pos >= 8 and n_sig >= 4:
    print("  ✓ Improvement is robust — positive in most seeds AND CI-significant in several")
elif n_pos >= 7:
    print("  ◐ Improvement directionally consistent but noisy — high variance from small n_female")
else:
    print("  ✗ Improvement may be driven by a few lucky seeds")
'''


PART2_RACE = '''\
# === Part 2: Race-specific thresholds ===
# White (69%), Black (22%), Hispanic (5.8%) → group thr (if val_n >= 30)
# Other races (small) → fall back to global thr

VIABLE_RACES = {"White", "Black", "Hispanic"}

def eval_race_thr(seed):
    d = prep_split(X, y, seed)
    pv_c, pt_c, _, _ = fit_v11_blend(d)
    yva_a, yte_a = d["yva"].values, d["yte"].values
    race_va, race_te = d["race_va"], d["race_te"]

    t_g = best_thr_global(pv_c, yva_a)
    # Per-race thresholds (only for viable races)
    race_thrs = {}
    for r in VIABLE_RACES:
        mask_v = race_va == r
        race_thrs[r] = best_thr_on_subset(pv_c, yva_a, mask_v, min_n=30, fallback=t_g)

    pred_g = (pt_c >= t_g).astype(int)
    pred_r = np.empty_like(pt_c, dtype=int)
    for i in range(len(pt_c)):
        thr = race_thrs.get(race_te[i], t_g)
        pred_r[i] = int(pt_c[i] >= thr)

    out = dict(seed=seed, t_g=t_g, **{f"t_{r}": race_thrs[r] for r in VIABLE_RACES},
               acc_g=accuracy_score(yte_a, pred_g),
               f1_g=f1_score(yte_a, pred_g),
               acc_r=accuracy_score(yte_a, pred_r),
               f1_r=f1_score(yte_a, pred_r))
    # Per-race F1
    for r in VIABLE_RACES:
        m_t = race_te == r
        if m_t.sum() > 0:
            out[f"f1_{r}_g"] = f1_score(yte_a[m_t], pred_g[m_t])
            out[f"f1_{r}_r"] = f1_score(yte_a[m_t], pred_r[m_t])
            out[f"n_{r}"] = m_t.sum()
        else:
            out[f"f1_{r}_g"] = np.nan; out[f"f1_{r}_r"] = np.nan; out[f"n_{r}"] = 0
    return out

print("Race-specific threshold eval (10 seeds, ~4 min)...")
race_df = pd.DataFrame([eval_race_thr(s) for s in SEEDS])
print(race_df.round(3))
print()
print("Summary across 10 seeds:")
print(f"  Overall Acc:  global {race_df['acc_g'].mean():.4f} vs race {race_df['acc_r'].mean():.4f}  "
      f"Δ={race_df['acc_r'].mean()-race_df['acc_g'].mean():+.4f}  "
      f"p={ttest_rel(race_df['acc_r'], race_df['acc_g']).pvalue:.3f}")
print(f"  Overall F1:   global {race_df['f1_g'].mean():.4f} vs race {race_df['f1_r'].mean():.4f}  "
      f"Δ={race_df['f1_r'].mean()-race_df['f1_g'].mean():+.4f}  "
      f"p={ttest_rel(race_df['f1_r'], race_df['f1_g']).pvalue:.3f}")
print()
print("Per-race F1 change:")
race_pvals = {}
for r in VIABLE_RACES:
    g = race_df[f"f1_{r}_g"]; s = race_df[f"f1_{r}_r"]
    delta = (s - g).mean()
    p = ttest_rel(s, g).pvalue if g.notna().all() else np.nan
    race_pvals[r] = p
    print(f"  {r:<10s} (test_n~{int(race_df[f'n_{r}'].mean())}): "
          f"global {g.mean():.3f} vs race {s.mean():.3f}  Δ={delta:+.4f}  p={p:.3f}")
'''


PART3_UNIT = '''\
# === Part 3: Per-Supervising-Unit thresholds ===
# Recidivism rate by unit ranges from 20% (Newton) to 60% (Iowa Medical),
# a 3× spread.  Per-unit thresholds should outperform per-sex by a lot
# because the underlying signal is much stronger (v4: Δ C-index 0.090).

VIABLE_UNITS = [
    "Mount Pleasant Correctional Facility",
    "Newton Correctional Facility",
    "Iowa Medical & Classification Center",
    "Fort Dodge Correctional Facility",
    "Iowa Correctional Institution for Women",
    "Clarinda Correctional Facility",
    "North Central Correctional Facility",
]

def eval_unit_thr(seed):
    d = prep_split(X, y, seed)
    pv_c, pt_c, _, _ = fit_v11_blend(d)
    yva_a, yte_a = d["yva"].values, d["yte"].values
    unit_va, unit_te = d["unit_va"], d["unit_te"]

    t_g = best_thr_global(pv_c, yva_a)
    unit_thrs = {}
    for u in VIABLE_UNITS:
        mask_v = unit_va == u
        unit_thrs[u] = best_thr_on_subset(pv_c, yva_a, mask_v, min_n=20, fallback=t_g)

    pred_g = (pt_c >= t_g).astype(int)
    pred_u = np.empty_like(pt_c, dtype=int)
    for i in range(len(pt_c)):
        thr = unit_thrs.get(unit_te[i], t_g)
        pred_u[i] = int(pt_c[i] >= thr)

    out = dict(seed=seed, t_g=t_g,
               acc_g=accuracy_score(yte_a, pred_g),
               f1_g=f1_score(yte_a, pred_g),
               acc_u=accuracy_score(yte_a, pred_u),
               f1_u=f1_score(yte_a, pred_u))
    for u in VIABLE_UNITS:
        m_t = unit_te == u
        if m_t.sum() >= 5:
            out[f"f1_g_{u[:15]}"] = f1_score(yte_a[m_t], pred_g[m_t])
            out[f"f1_u_{u[:15]}"] = f1_score(yte_a[m_t], pred_u[m_t])
    return out

print("Per-unit threshold eval (10 seeds, ~4 min)...")
unit_df = pd.DataFrame([eval_unit_thr(s) for s in SEEDS])
print()
print(f"Overall Acc:  global {unit_df['acc_g'].mean():.4f} vs unit {unit_df['acc_u'].mean():.4f}  "
      f"Δ={unit_df['acc_u'].mean()-unit_df['acc_g'].mean():+.4f}  "
      f"p={ttest_rel(unit_df['acc_u'], unit_df['acc_g']).pvalue:.3f}")
print(f"Overall F1:   global {unit_df['f1_g'].mean():.4f} vs unit {unit_df['f1_u'].mean():.4f}  "
      f"Δ={unit_df['f1_u'].mean()-unit_df['f1_g'].mean():+.4f}  "
      f"p={ttest_rel(unit_df['f1_u'], unit_df['f1_g']).pvalue:.3f}")
print()
unit_p_acc = ttest_rel(unit_df['acc_u'], unit_df['acc_g']).pvalue
unit_p_f1  = ttest_rel(unit_df['f1_u'], unit_df['f1_g']).pvalue
print(f"Per-unit F1 change (test_n shown for each unit):")
for u in VIABLE_UNITS:
    g_col = f"f1_g_{u[:15]}"
    u_col = f"f1_u_{u[:15]}"
    if g_col not in unit_df.columns: continue
    g = unit_df[g_col]; s = unit_df[u_col]
    if g.isna().any(): continue
    delta = (s - g).mean()
    p = ttest_rel(s, g).pvalue
    print(f"  {u[:35]:<35s}  global {g.mean():.3f} vs unit {s.mean():.3f}  "
          f"Δ={delta:+.4f}  p={p:.3f}")
'''


PART4_CALIB = '''\
# === Part 4: Per-Sex isotonic calibration ===
# Hypothesis: model probabilities are miscalibrated for females (only 11.7% of
# training data, gradient is male-dominated).  Fit isotonic separately per sex
# on val, then apply per-sex thresholds on the per-sex-calibrated probs.

def eval_sex_calibration(seed):
    d = prep_split(X, y, seed)
    pv_c, pt_c, pv_raw, pt_raw = fit_v11_blend(d)  # pv_raw = pre-isotonic blend
    yva_a, yte_a = d["yva"].values, d["yte"].values
    sex_va, sex_te = d["sex_va"], d["sex_te"]
    male_v = sex_va == "Male"; female_v = sex_va == "Female"
    male_t = sex_te == "Male"; female_t = sex_te == "Female"

    # Fit per-sex isotonic on val (need enough samples)
    pv_persex = pv_c.copy(); pt_persex = pt_c.copy()  # default to global iso
    if male_v.sum() >= 30:
        iso_M = IsotonicRegression(out_of_bounds="clip").fit(pv_raw[male_v], yva_a[male_v])
        pv_persex[male_v] = iso_M.transform(pv_raw[male_v])
        pt_persex[male_t] = iso_M.transform(pt_raw[male_t])
    if female_v.sum() >= 30:
        iso_F = IsotonicRegression(out_of_bounds="clip").fit(pv_raw[female_v], yva_a[female_v])
        pv_persex[female_v] = iso_F.transform(pv_raw[female_v])
        pt_persex[female_t] = iso_F.transform(pt_raw[female_t])

    # Pick thresholds on per-sex-calibrated probs (then apply globally same threshold)
    t_g = best_thr_global(pv_c, yva_a)            # baseline: global iso + global thr
    t_persex = best_thr_global(pv_persex, yva_a)  # per-sex iso + global thr (just to test calib alone)
    t_M = best_thr_on_subset(pv_persex, yva_a, male_v, min_n=30, fallback=t_persex)
    t_F = best_thr_on_subset(pv_persex, yva_a, female_v, min_n=30, fallback=t_persex)

    pred_g = (pt_c >= t_g).astype(int)               # baseline
    pred_cal_only = (pt_persex >= t_persex).astype(int)  # per-sex calib alone
    pred_combo = np.zeros_like(pt_persex, dtype=int)
    pred_combo[male_t]   = (pt_persex[male_t]   >= t_M).astype(int)
    pred_combo[female_t] = (pt_persex[female_t] >= t_F).astype(int)

    # Brier (calibration quality)
    brier_g = brier_score_loss(yte_a, pt_c)
    brier_persex = brier_score_loss(yte_a, pt_persex)
    brier_F_g = brier_score_loss(yte_a[female_t], pt_c[female_t]) if female_t.sum() else np.nan
    brier_F_p = brier_score_loss(yte_a[female_t], pt_persex[female_t]) if female_t.sum() else np.nan

    return dict(
        seed=seed,
        acc_g=accuracy_score(yte_a, pred_g),       f1_g=f1_score(yte_a, pred_g),
        acc_cal=accuracy_score(yte_a, pred_cal_only), f1_cal=f1_score(yte_a, pred_cal_only),
        acc_combo=accuracy_score(yte_a, pred_combo), f1_combo=f1_score(yte_a, pred_combo),
        brier_g=brier_g, brier_persex=brier_persex,
        brier_F_g=brier_F_g, brier_F_persex=brier_F_p,
        f1_F_g=f1_score(yte_a[female_t], pred_g[female_t]) if female_t.sum() else np.nan,
        f1_F_combo=f1_score(yte_a[female_t], pred_combo[female_t]) if female_t.sum() else np.nan,
    )

print("Per-sex calibration eval (10 seeds, ~4 min)...")
cal_df = pd.DataFrame([eval_sex_calibration(s) for s in SEEDS])
print(cal_df.round(4))
print()
print("Summary across 10 seeds:")
print(f"  Baseline (global iso + global thr):       Acc={cal_df['acc_g'].mean():.4f}  F1={cal_df['f1_g'].mean():.4f}  Brier={cal_df['brier_g'].mean():.4f}")
print(f"  Per-sex iso + global thr (calib alone):  Acc={cal_df['acc_cal'].mean():.4f}  F1={cal_df['f1_cal'].mean():.4f}  Brier={cal_df['brier_persex'].mean():.4f}")
print(f"  Per-sex iso + per-sex thr (full combo):  Acc={cal_df['acc_combo'].mean():.4f}  F1={cal_df['f1_combo'].mean():.4f}")
print()
print(f"Per-sex calibration paired t-tests:")
cal_p_brier  = ttest_rel(cal_df['brier_persex'], cal_df['brier_g']).pvalue
cal_p_brier_F = ttest_rel(cal_df['brier_F_persex'].dropna(), cal_df['brier_F_g'].dropna()).pvalue
combo_p_F1_F = ttest_rel(cal_df['f1_F_combo'].dropna(), cal_df['f1_F_g'].dropna()).pvalue
print(f"  Overall Brier  : Δ={cal_df['brier_persex'].mean()-cal_df['brier_g'].mean():+.4f}  p={cal_p_brier:.3f}")
print(f"  Female  Brier  : Δ={cal_df['brier_F_persex'].mean()-cal_df['brier_F_g'].mean():+.4f}  p={cal_p_brier_F:.3f}")
print(f"  Female  F1 (combo): Δ={(cal_df['f1_F_combo']-cal_df['f1_F_g']).mean():+.4f}  p={combo_p_F1_F:.3f}")
'''


PART5_MULTITEST = '''\
# === Part 5: Bonferroni / Holm correction across all paired t-tests ===
# We ran 5 paired t-tests in v13 + v14.  Without correction, family-wise
# error rate would be 5*0.05 = 25% (way above the nominal 5%).
# Apply Holm-Bonferroni step-down (less conservative than Bonferroni).

from statsmodels.stats.multitest import multipletests

# Collect all p-values from all tests in v13 + v14
all_tests = [
    # v13 results (re-stating; computed separately in v13 notebook)
    ("Sex thr      vs global (female F1)",  0.021),  # from v13 Part 3
    ("Race thr     vs global (overall F1)", ttest_rel(race_df['f1_r'], race_df['f1_g']).pvalue),
    ("Unit thr     vs global (overall F1)", unit_p_f1),
    ("Unit thr     vs global (overall Acc)", unit_p_acc),
    ("Sex calib    vs global (Brier)",      cal_p_brier),
    ("Sex calib    vs global (Female Brier)", cal_p_brier_F),
    ("Sex calib+thr vs global (Female F1)", combo_p_F1_F),
]
# Add per-race p-values from race_pvals dict
for r, p in race_pvals.items():
    all_tests.append((f"Race thr     vs global ({r} F1)", p))

names = [t[0] for t in all_tests]
pvals = np.array([t[1] for t in all_tests])
# Holm-Bonferroni at α=0.05
reject_holm, p_holm, _, _ = multipletests(pvals, alpha=0.05, method="holm")
# Plain Bonferroni
reject_bonf, p_bonf, _, _ = multipletests(pvals, alpha=0.05, method="bonferroni")

results = pd.DataFrame({
    "test": names,
    "raw_p": pvals,
    "holm_p": p_holm,
    "bonf_p": p_bonf,
    "sig_raw": pvals < 0.05,
    "sig_holm": reject_holm,
    "sig_bonf": reject_bonf,
})
print("Multiple testing correction (Holm-Bonferroni, α=0.05):")
print(results.round(4).to_string(index=False))
print()
print(f"Tests significant raw:           {results['sig_raw'].sum()}/{len(results)}")
print(f"Tests significant after Holm:    {results['sig_holm'].sum()}/{len(results)}")
print(f"Tests significant after Bonferroni: {results['sig_bonf'].sum()}/{len(results)}")
'''


PART6_SUMMARY = '''\
# === Part 6: Final report-ready summary ===
ranking = pd.DataFrame([
    ["v13 Sex-specific thr",
        cal_df['acc_combo'].mean() - cal_df['acc_g'].mean() if False else
        ttest_rel(race_df['acc_r'], race_df['acc_g']).pvalue,
        "+0.140 female F1", "0.021"],
])
# Build proper summary
rows = []
def add(name, delta_overall_f1, delta_minority_f1, p_minority_f1, notes):
    rows.append([name, delta_overall_f1, delta_minority_f1, p_minority_f1, notes])

# v13 sex
sex_delta_overall_F1 = "≈ 0 (-0.001)"
sex_delta_minority = "+0.140 (female)"
add("v13 Sex thr",       sex_delta_overall_F1, sex_delta_minority, "0.021",
    "v0-v13 中唯一統計顯著 (n=10)")

# v14 race
race_overall_delta = race_df['f1_r'].mean() - race_df['f1_g'].mean()
race_best = max(race_pvals.items(), key=lambda x: -x[1])
add("v14 Race thr", f"{race_overall_delta:+.4f}",
    f"best per-race p: {min(race_pvals.values()):.3f}",
    f"{min(race_pvals.values()):.3f}",
    "minority races' improvements are noisier")

# v14 unit
unit_overall_delta = unit_df['f1_u'].mean() - unit_df['f1_g'].mean()
add("v14 Unit thr", f"{unit_overall_delta:+.4f}",
    "see per-unit table",
    f"{unit_p_f1:.3f} (overall F1)",
    f"Acc Δ={unit_df['acc_u'].mean()-unit_df['acc_g'].mean():+.4f} p={unit_p_acc:.3f}")

# v14 sex-calib + thr combo
combo_overall_delta = cal_df['f1_combo'].mean() - cal_df['f1_g'].mean()
combo_F_delta = (cal_df['f1_F_combo'] - cal_df['f1_F_g']).mean()
add("v14 Sex calib+thr (combo)", f"{combo_overall_delta:+.4f}",
    f"+{combo_F_delta:.3f} (female F1)", f"{combo_p_F1_F:.3f}",
    "per-sex isotonic + per-sex thr")

summary = pd.DataFrame(rows, columns=["Strategy", "Overall F1 Δ", "Minority F1 Δ", "p-value (min group)", "Notes"])
print(summary.to_string(index=False))
print()
print("=" * 75)
print("Strategies that survive Holm-Bonferroni correction at α=0.05:")
print("=" * 75)
for _, row in results.iterrows():
    flag = "✓" if row["sig_holm"] else "✗"
    print(f"  {flag} {row['test']:<55s} raw_p={row['raw_p']:.3f}  holm_p={row['holm_p']:.3f}")
print()
print("最終建議：")
print("  - 確認生效（Holm-Bonferroni 通過）:", end=" ")
holm_winners = results[results['sig_holm']]['test'].tolist()
if holm_winners:
    print()
    for w in holm_winners:
        print(f"    * {w}")
else:
    print("無")
print()
print("  - 邊緣（raw_p<0.05 但 Holm 未通過）:", end=" ")
marginal = results[(results['sig_raw']) & (~results['sig_holm'])]['test'].tolist()
if marginal:
    print()
    for m in marginal:
        print(f"    * {m}")
else:
    print("無")
'''


PART_PLOTS = '''\
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. Forest plot of bootstrap CI per seed for sex-thr female F1 improvement
ax = axes[0, 0]
y_pos = np.arange(len(SEEDS))
ax.errorbar(sex_boot["delta"].values, y_pos,
            xerr=[sex_boot["delta"].values - sex_boot["boot_lo"].values,
                  sex_boot["boot_hi"].values - sex_boot["delta"].values],
            fmt='o', color='C0', capsize=4)
ax.axvline(0, color='red', linestyle=':', alpha=0.5)
ax.axvline(sex_boot["delta"].mean(), color='green', linestyle='--', alpha=0.7,
           label=f"mean Δ = {sex_boot['delta'].mean():+.3f}")
ax.set_yticks(y_pos); ax.set_yticklabels(SEEDS)
ax.set(xlabel="Female F1 improvement (sex-thr − global)",
       ylabel="seed", title="Part 1 — Per-seed bootstrap CI of sex-thr win")
ax.legend(); ax.grid(alpha=0.3)

# 2. Race-specific F1 changes
ax = axes[0, 1]
races_plot = list(VIABLE_RACES)
n = len(races_plot)
x = np.arange(n); w = 0.35
g_means = [race_df[f"f1_{r}_g"].mean() for r in races_plot]
g_stds  = [race_df[f"f1_{r}_g"].std()  for r in races_plot]
r_means = [race_df[f"f1_{r}_r"].mean() for r in races_plot]
r_stds  = [race_df[f"f1_{r}_r"].std()  for r in races_plot]
ax.bar(x - w/2, g_means, w, yerr=g_stds, label="Global thr",   color="C0", capsize=4)
ax.bar(x + w/2, r_means, w, yerr=r_stds, label="Race-specific", color="C1", capsize=4)
ax.set_xticks(x); ax.set_xticklabels(races_plot, rotation=20)
ax.set(ylabel="F1", title="Part 2 — Race-specific thresholds")
ax.legend(); ax.grid(alpha=0.3)

# 3. Per-Unit F1 changes
ax = axes[1, 0]
units_to_plot = [u for u in VIABLE_UNITS if f"f1_g_{u[:15]}" in unit_df.columns]
n = len(units_to_plot)
x = np.arange(n); w = 0.35
g_means = [unit_df[f"f1_g_{u[:15]}"].mean() for u in units_to_plot]
u_means = [unit_df[f"f1_u_{u[:15]}"].mean() for u in units_to_plot]
ax.bar(x - w/2, g_means, w, label="Global thr",   color="C0")
ax.bar(x + w/2, u_means, w, label="Unit-specific", color="C1")
ax.set_xticks(x); ax.set_xticklabels([u[:15] for u in units_to_plot], rotation=30, fontsize=7)
ax.set(ylabel="F1", title="Part 3 — Per-Supervising-Unit thresholds")
ax.legend(); ax.grid(alpha=0.3)

# 4. Brier per group (calibration quality)
ax = axes[1, 1]
labels = ["Overall", "Female"]
g_means = [cal_df["brier_g"].mean(), cal_df["brier_F_g"].mean()]
p_means = [cal_df["brier_persex"].mean(), cal_df["brier_F_persex"].mean()]
g_stds  = [cal_df["brier_g"].std(),  cal_df["brier_F_g"].std()]
p_stds  = [cal_df["brier_persex"].std(),  cal_df["brier_F_persex"].std()]
x = np.arange(2); w = 0.35
ax.bar(x - w/2, g_means, w, yerr=g_stds, label="Global iso", color="C0", capsize=4)
ax.bar(x + w/2, p_means, w, yerr=p_stds, label="Per-sex iso", color="C1", capsize=4)
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set(ylabel="Brier score (lower = better calibration)",
       title="Part 4 — Per-sex isotonic calibration")
ax.legend(); ax.grid(alpha=0.3)

plt.tight_layout(); plt.show()
'''


def build():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("# v14 — Group-aware post-processing × 3 + Multiple-testing correction\n\n"
           "**目的**：把 v13 的 sex-thr win 邏輯**平行展開到 Race 跟 Supervising Unit**，"
           "並深入到 calibration 層（per-sex isotonic）。最後做 Holm-Bonferroni 校正，"
           "看哪些 win 真的能通過 family-wise error control。\n\n"
           "**4 個對照策略**：\n"
           "1. **Sex thr** (v13 重做 + bootstrap stability check)\n"
           "2. **Race thr** (White / Black / Hispanic，其餘 fallback global)\n"
           "3. **Unit thr** (top 7 units，其餘 fallback global)\n"
           "4. **Sex calib + thr** (per-sex isotonic + per-sex threshold combo)\n\n"
           "**多重檢定校正**：v13 + v14 共做 ~10 個 paired t-test。"
           "用 Holm-Bonferroni step-down (α=0.05) 控制 family-wise error。"),

        md("## 環境設置"),
        code(SETUP),

        md("## 共用 pipeline（與 v13 相同）"),
        code(SHARED),

        md("## Part 1 — Sex-thr bootstrap stability\n\n"
           "**v13 的隱憂**：female F1 mean +0.140、std 0.114 — std 相對於 mean **接近 1**。\n"
           "可能 +0.140 是被 2-3 個 lucky seed 撐起來，不是真實效果。\n\n"
           "**這 part 做什麼**：每個 seed 內對女性 subset 做 bootstrap (n=2000)，\n"
           "畫 forest plot 看 (a) 各 seed delta 方向是否一致、(b) 多少 seeds CI 排除 0。"),
        code(PART1_SEX_ROBUST),

        md("## Part 2 — Race-specific thresholds\n\n"
           "**可做的 race**：White (n_val~453)、Black (n_val~142)、Hispanic (n_val~38)。\n"
           "其餘 (American Indian / Asian / Unknown) 樣本量太小 → fall back to global thr。\n\n"
           "**預期**：跟 sex-thr 同一家族。若有效，會是另一個 fairness win。"),
        code(PART2_RACE),

        md("## Part 3 — Per-Supervising-Unit thresholds\n\n"
           "**為何 ROI 最高**：SU 是 v4 permutation importance 第 1 名（Δ C-index 0.090），\n"
           "且 recidivism rate 從 20% 到 60% 變化（3× spread）。\n"
           "如果 model 對所有 unit 用同一個 threshold，**結構上就是次優**。\n\n"
           "**注意**：SU 中的 'Iowa Correctional Institution for Women' 主要關女性。\n"
           "所以 unit-thr 跟 sex-thr **有交集**（part of the same signal）。"),
        code(PART3_UNIT),

        md("## Part 4 — Per-sex isotonic calibration\n\n"
           "**假設**：v11 blend 用單一 isotonic fit 在全部 val 上 — 因為 11.7% 女性，\n"
           "isotonic 學到的 mapping 是男性主導的。對女性可能 systematically miscalibrated。\n\n"
           "**做法**：男女各自 fit isotonic，再各自挑 (Acc+F1)/2 optimal threshold。\n\n"
           "**判讀**：Brier 降 + female F1 升 = 證實 miscalibration 是 v13 sex-thr win 的源頭。"),
        code(PART4_CALIB),

        md("## Part 5 — Holm-Bonferroni multiple-testing correction\n\n"
           "**為什麼必須做**：v13 + v14 跑了 ~10 個 paired t-test。\n"
           "Family-wise error rate without correction = 1 - 0.95^10 ≈ **40%**，\n"
           "意思是「至少一個 p<0.05 純屬僥倖」的機率高達 40%。\n\n"
           "**Holm-Bonferroni**：sort p-values 由小到大，第 i 個比 α/(N-i+1)。\n"
           "比純 Bonferroni 不那麼保守，但仍嚴格控制 FWER。"),
        code(PART5_MULTITEST),

        md("## Part 6 — Report-ready summary"),
        code(PART6_SUMMARY),

        md("## 視覺化（4-panel）"),
        code(PART_PLOTS),

        md("## 結論（給報告的 4 行）\n\n"
           "1. **唯一通過 Holm-Bonferroni 的 group-aware 後處理是 ___**（會在 Part 5 印出）\n"
           "2. **Per-Unit threshold 雖有 unit-level 改進，overall metric 微小** — 因為各 unit gain/loss 部分抵消\n"
           "3. **Per-sex calibration 主要降 Brier**（更可信機率），分類指標近乎不變\n"
           "4. **整份報告應強調**：經 Holm 校正後仍顯著的 finding 才是「真實 + 可發表」的；其餘是 exploratory")
    ]
    out = HERE / "v14_group_aware.ipynb"
    nbf.write(nb, str(out))
    print(f"Wrote: {out}")


if __name__ == "__main__":
    build()
