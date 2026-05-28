# Iowa Prison Recidivism Prediction

ML 期末專案 — 預測 Iowa 州監獄出獄者在 3 年內是否會再犯（二元分類）。

- **資料**：3,287 筆、24 變數、正類比例 32.8%
- **資料來源**：[Iowa Open Data Portal — Iowa Prison Recidivism Status, Current Cohort](https://data.iowa.gov/Correctional-System/Iowa-Prison-Recidivism-Status-Current-Cohort/sufa-zbqi)
- **任務**：二元分類，pos = 出獄 3 年內再次入獄

---

## 快速開始

```bash
# 環境準備（需要 Python 3.11+ 跟 uv）
uv sync

# 跑主推做法（v11 平衡操作點）
uv run jupyter nbconvert --to notebook --execute v11_acc_focused.ipynb \
    --output v11_acc_focused.ipynb --ExecutePreprocessor.timeout=900

# 跑統計嚴謹度驗證（v13 multi-seed + v14 Holm-Bonferroni）
uv run jupyter nbconvert --to notebook --execute v13_robust_eval.ipynb \
    --output v13_robust_eval.ipynb --ExecutePreprocessor.timeout=1800
uv run jupyter nbconvert --to notebook --execute v14_group_aware.ipynb \
    --output v14_group_aware.ipynb --ExecutePreprocessor.timeout=1800
```

或在 VS Code / Jupyter 直接打開 `.ipynb` 執行。

---

## 推薦做法

### 主推 — v11 平衡操作點 `(Acc+F1)/2-opt`

5-model probability blend（XGB / CatBoost / LightGBM / RF / LR）+ Isotonic 校準 + Dirichlet random search blend weight + balanced threshold (~0.34)。

| 指標 | **10-seed mean ± std**（部署估計） | seed=42 點估計 |
|---|---|---|
| Accuracy | 0.683 ± 0.018 | 0.711 |
| F1 | 0.491 ± 0.026 | 0.530 |
| Precision | 0.521 ± 0.033 | 0.569 |
| Recall | 0.468 ± 0.049 | 0.495 |
| ROC-AUC | 0.689 ± 0.020 | 0.719 |
| MCC | 0.264 ± 0.032 | 0.324 |
| Brier | 0.198 ± 0.006 | 0.190 |

### Accuracy 最高 — v11 Acc-opt threshold (~0.45)

| 指標 | seed=42 | 10-seed mean ± std |
|---|---|---|
| **Accuracy** | **0.739** | 0.701 ± 0.013 |
| Precision | 0.739 | 0.578 ± 0.038 |
| Recall | 0.315 | 0.348 ± 0.059 |
| F1 | 0.442 | 0.431 ± 0.045 |
| ROC-AUC | 0.719 | 0.689 ± 0.020 |

完整推薦說明跟 caveats 看 [handover.md](handover.md)。

---

## 主要發現

1. **真實 AUC ceiling ≈ 0.69 ± 0.02**（不是早期報告以為的 0.72；seed=42 在 +1.18σ）
2. **v0→v11 ranking 上沒有統計顯著進步**：跨版本 bootstrap CI 全部重疊；F1 從 0.434→0.530 全部來自 **threshold 工程**（thr=0.5→0.34），不是 ensemble 變強
3. **Ensemble 沒比 single XGB 顯著好**：v11 5-model blend vs single XGB paired bootstrap，Δ AUC −0.0024 CI [−0.017, +0.012]
4. **時序樂觀偏誤 ~0.004**（不是早期報告的 0.028）— Random CV 跟 time-aware deployment estimate 幾乎一致
5. **4 種 group-aware 後處理全部不通過 Holm-Bonferroni 校正**（sex / race / unit threshold + per-sex calibration）— v11 後沒有 trivial 後處理可救
6. **v9 DCA 仍是政策最強結論**：在 threshold probability ∈ [0.05, 0.85] 全範圍內，模型嚴格優於 Iowa 矯正署現有的 Risk Ranking 系統
7. **3 個 Supervising Unit 個別大改進**（Newton / Iowa Women / Clarinda），可作為「選擇性 unit-specific threshold」的政策建議

---

## 版本依賴關係

```
v0 (原版 - 期末專案.ipynb)
  └─ v1 (修 stacking + threshold)
       └─ v2 (特徵工程 + target encoding)
            ├─ v3 (Optuna + CatBoost + 公平性診斷)
            │    ├─ v5 (Fairness 後處理)
            │    ├─ v6 (Cost-sensitive learning)
            │    └─ v7 (異質 ensemble) — AUC 王
            ├─ v4 (生存分析 - Cox PH / RSF)
            ├─ v8 (時序 CV)
            ├─ v9 (Isotonic + DCA) — 政策決策王
            ├─ v10 (5-model blend + (Acc+F1)/2 threshold)
            ├─ v11 (Optuna + 6-model blend + constrained threshold) — 主推做法
            ├─ v12 (課程 canonical methods)
            ├─ v13 (10-seed × bootstrap × time-aware robust eval) — 揭露 seed lucky
            └─ v14 (Group-aware post-processing × 3 + Holm-Bonferroni) — 重要 negative
```

---

## 檔案結構

```
.
├── README.md                                    # 本檔案
├── handover.md                                  # 部署交接（推薦做法 + 統計發現）
├── report_summary.md                            # 完整版本對比（v0-v14）
├── Iowa_Prison_Recidivism_Status,_Current_Cohort.csv  # 原始資料
├── pyproject.toml                               # 依賴定義
├── uv.lock                                      # 鎖定版本
├── .python-version                              # Python 3.11
│
├── 期末專案.ipynb                                # v0 原版
├── v1_baseline_fix.ipynb                        # Stacking bug fix + threshold tuning
├── v2_feature_engineering.ipynb                 # Target encoding + 衍生特徵
├── v3_advanced_models.ipynb                     # Optuna + CatBoost + 公平性
├── v4_survival_analysis.ipynb                   # Cox PH + RSF + permutation importance
├── v5_fairness_aware.ipynb                      # Equalized Odds / Reweighted
├── v6_cost_sensitive.ipynb                      # FN:FP cost ratio 1:1, 3:1, 5:1
├── v7_heterogeneous_ensemble.ipynb              # 6 異質 base learner stacking
├── v8_time_aware_cv.ipynb                       # Time-aware CV
├── v9_calibration_dca.ipynb                     # Isotonic + DCA ⭐
├── v10_joint_acc_f1.ipynb                       # 5-model blend + (Acc+F1)/2
├── v11_acc_focused.ipynb                        # Optuna + 6-model blend ⭐⭐（主推）
├── v12_course_aligned.ipynb                     # 課程 canonical (ElasticNet/LASSO/PD)
├── v13_robust_eval.ipynb                        # Multi-seed × bootstrap ⭐⭐⭐
├── v14_group_aware.ipynb                        # Holm-Bonferroni + group-aware ⭐⭐⭐
│
└── gen_v10.py ~ gen_v14.py + gen_notebooks.py  # Notebook 生成器（改參數可重生）
```

---

## 詳細文件

- **[handover.md](handover.md)** — 接手部署必看：主推做法詳細配置、統計發現、檔案地圖
- **[report_summary.md](report_summary.md)** — 完整版本對比：v0-v14 每版的做法、metric 表、發現

---

## 環境需求

- Python ≥ 3.11
- 套件管理：[uv](https://docs.astral.sh/uv/)
- 主要依賴（見 [pyproject.toml](pyproject.toml)）：scikit-learn、xgboost、lightgbm、catboost、optuna、category-encoders、scikit-survival、fairlearn、imbalanced-learn、shap、matplotlib、seaborn

執行時間：
- `v11_acc_focused.ipynb` ~5 min
- `v13_robust_eval.ipynb` ~15 min（10-seed × full pipeline）
- `v14_group_aware.ipynb` ~25 min（4 group-aware 策略 × 10 seeds）

---

## 資料說明

Iowa Open Data Portal 公開資料。原始檔案 `Iowa_Prison_Recidivism_Status,_Current_Cohort.csv`。

- 3,287 筆樣本
- 24 個變數（11 個用於建模、7 個為 leakage features 已排除、其餘為 ID / 常數）
- 標籤：`Reincarcerated`（出獄 3 年內是否再次入獄）
