# 交接文件 — Iowa Prison Recidivism 預測專案

> 任務：預測 Iowa 州監獄出獄者在 3 年內是否會再犯（二元分類）
> 資料：3,287 筆、24 個變數、正類比例 32.8%
> 來源：Iowa Open Data Portal — Iowa Prison Recidivism Status, Current Cohort

> ⚠️ **接手前必看**
>
> 報告中所有「最佳數字」都是 `random_state=42` 下的點估計。v13 用 10-seed 重跑後發現 seed=42 在 +1.18σ（運氣偏好），v14 進一步用 Holm-Bonferroni 證實所有 group-aware 後處理在嚴格校正下都不顯著。**部署前請用 §3 的 10-seed CI 為準，不是 seed=42 的點估計**。

---

## 1. 主推做法 — v11 平衡操作點 (Acc+F1)/2-opt

**這是建議部署的版本**。沿用 v11 base learners + isotonic 校準 + 平衡 threshold，**不加任何 group-aware 後處理**（v14 證實全部通不過 Holm 校正）。

### 1.1 表現

| 指標 | **10-seed mean ± std**（部署估計） | seed=42 點估計（報告數字） |
|---|---|---|
| Accuracy | **0.683 ± 0.018** | 0.711 |
| F1 | **0.491 ± 0.026** | 0.530 |
| Precision | 0.521 ± 0.033 | 0.569 |
| Recall | 0.468 ± 0.049 | 0.495 |
| ROC-AUC | **0.689 ± 0.020** | 0.719 |
| MCC | 0.264 ± 0.032 | 0.324 |
| Brier | 0.198 ± 0.006 | 0.190 |

部署到新資料的真實 AUC 95% CI 估計 **[0.65, 0.73]**。

### 1.2 Pipeline 配置

```
資料前處理：
  - 11 個原始特徵 + 5 個衍生特徵（Risk Ord、Months log、Months/Age、Risk×Age、Age Group）
  - 高基數類別 → Target encoding (smoothing=10): Supervising Unit、Offense Subtype
  - 低基數類別 → One-hot
  - 切分: 60/20/20 train/val/test, stratified
  - 刪除常數欄 Cohort Fiscal Year (全為 2022)

5 個 base learners (全部 class_weight='balanced' 或 scale_pos_weight):
  - Optuna-tuned XGBoost (40 trials, scoring=ROC-AUC)
  - Optuna-tuned CatBoost (30 trials)
  - LightGBM (n_est=400, max_depth=4, lr=0.04)
  - Random Forest (n_est=500, max_depth=10, balanced_subsample)
  - Logistic Regression (C=0.3, balanced)

Blending: Dirichlet random search 500 trials
  - 目標: max val Acc s.t. val F1 ≥ 0.50
  - 典型最佳權重: XGB ~0.33, CatBoost ~0.21, LGB ~0.22, LR ~0.12, RF ~0.08

校準: Isotonic Regression（fit on val blend probs）

決策: threshold = (Acc + F1)/2-optimal on val ≈ 0.34
```

### 1.3 重現

```bash
uv run jupyter nbconvert --to notebook --execute v11_acc_focused.ipynb \
    --output v11_acc_focused.ipynb --ExecutePreprocessor.timeout=900
```

操作點：`v11 Optuna+Blend [Acc | F1≥0.50, thr=0.34]`

---

## 2. Accuracy 最高做法 — v11 Acc-opt threshold

如果**唯一目標是 Accuracy**（不在乎 Recall），同樣模型只是換 threshold = Acc-opt on val ≈ 0.45：

### 2.1 表現

| 指標 | seed=42 點估計 | **10-seed mean ± std**（部署估計） |
|---|---|---|
| **Accuracy** | **0.739** | **0.701 ± 0.013** |
| Precision | **0.739** | 0.578 ± 0.038 |
| Recall | 0.315 | 0.348 ± 0.059 |
| F1 | 0.442 | 0.431 ± 0.045 |
| ROC-AUC | 0.719 | 0.689 ± 0.020 |
| MCC | 0.353 | 0.262 ± 0.035 |
| Brier | 0.190 | 0.198 ± 0.006 |

⚠️ seed=42 在這個 threshold 下特別 lucky：Acc 0.739 是 10-seed 第 1 名（mean 0.701），**換 seed 部署的真實 Acc 期望值 ~0.70**。10-seed 真實 Acc 範圍 [0.678, 0.722]。

### 2.2 跟主推做法的差異

**唯一差別是 threshold**：0.45（Acc-opt）vs 0.34（balanced）。base learners、blend、校準完全相同。

### 2.3 適用情境與不適用情境

✅ **適用**：成本上 FP（誤標再犯者）跟 FN（漏報再犯者）大致對等，或 Iowa 矯正署只想看「最確信的高風險案例」（74% Precision 表示「模型說會再犯時，74% 是對的」）

❌ **不適用**：政策目標是「盡量抓出再犯者」— Recall 只有 0.32 表示**漏掉 2/3 的真實再犯**

### 2.4 重現

同 §1.3，在 notebook 中看 `v11 Optuna+Blend [thr=0.45, by Acc]` 那個 cell。

### 2.5 為什麼 Acc 不能再推到 0.75

v11 的 Pareto frontier 顯示：在 F1 ≥ 0.50 的約束下，**max Acc = 0.711**（不是 0.75）。要 Acc 0.75 + F1 0.50 同時達成，需要 AUC > 0.75；當前資料 AUC ceiling ≈ 0.69，**數學上不可達**。

---

## 3. 關鍵統計發現（v13 + v14）

### 3.1 報告數字全部來自 lucky seed

| 指標 | seed=42（報告） | 10-seed mean ± std | seed=42 z-score |
|---|---|---|---|
| ROC-AUC | 0.719 | 0.689 ± 0.020 | **+1.50σ** |
| Accuracy | 0.711 | 0.683 ± 0.018 | +1.55σ |
| F1 | 0.530 | 0.491 ± 0.026 | +1.50σ |

換 seed 31 → test AUC 0.664；換 seed 1234 → 0.664。**所有版本 (v0-v12) 的「最佳」數字實際是 noise band 的上緣（~75 percentile）**。

### 3.2 v0 → v11 在 ranking 上沒有統計顯著進步

seed=42 上做 2000-resample bootstrap，paired Δ AUC vs v11：

| 比較 | Δ AUC | 95% CI |
|---|---|---|
| v11 − v0 Stacking | −0.0007 | [−0.022, +0.020] |
| v11 − v3 XGB (Optuna) | +0.0095 | [−0.005, +0.024] |
| v11 − v7 Het Stack | −0.0016 | [−0.010, +0.007] |

**CI 全跨 0** → v0 Stacking 的 ranking 從來不是 broken。所謂「Stacking bug」只在 threshold 邏輯（passthrough=True + thr=0.5 偏多數類）。**v0→v11 的 F1 從 0.434 → 0.530 全部來自 threshold 工程（0.5 → 0.34），不是 model ranking 變強**。

### 3.3 v11 blend ≈ single XGB

seed=42 paired bootstrap：v11 blend − single XGB AUC = **−0.0024 CI [−0.017, +0.012]**

5-model blend + Dirichlet search + isotonic 在 ranking 上**沒有顯著贏 single XGB**。Soft Vote ≈ LASSO Stack ≈ Dirichlet blend ≈ single XGB。

### 3.4 v8 的「時序樂觀偏誤 0.028」是 single-seed 偽訊號

4 個 time-aware 滑動窗口的真實估計：

| 評估方式 | mean AUC | std |
|---|---|---|
| Random multi-seed (10 splits) | 0.689 | 0.020 |
| Time-aware multi-window (4 splits) | **0.685** | 0.017 |

**真實 gap = +0.004**（不是 0.028）。部署 AUC 估計 ~0.685，跟 random CV 幾乎一致。

### 3.5 v14 — 4 種 group-aware 後處理全部不通過 Holm 校正

v13+v14 一共做了 10 個 paired t-test，Holm-Bonferroni at α=0.05：

| Test | raw p | **holm p** | 通過 |
|---|---|---|---|
| **Unit thr (overall Acc)** | 0.0001 | **0.0009** | ✓ （**負效果** Δ=−0.049） |
| Sex thr (female F1) | 0.021 | 0.189 | ✗ |
| Unit thr (overall F1) | 0.027 | 0.219 | ✗ |
| Sex calib+thr (female F1) | 0.034 | 0.239 | ✗ |
| 其餘 6 個 | > 0.07 | > 0.4 | ✗ |

**唯一通過校正的是負效果**（unit thr 讓 overall Acc 變差）。v13 報告的 sex-thr「fairness win」(raw p=0.021) 在 Holm 後失去顯著性 — 且 10 seeds 中只有 6 個 positive、2 個 zero、**2 個 negative**（seed=42 上甚至讓 female F1 變差 0.286 → 0.167）。

**結論**：v11 後沒有 trivial 後處理可救。要再進步必須換資料，不是換方法。

### 3.6 個別 unit 仍有大改進（單一比較未校正，可作政策建議）

| Unit | Global F1 | Unit thr F1 | Δ | raw p |
|---|---|---|---|---|
| Newton Correctional Facility | 0.224 | 0.371 | **+0.147** | 0.002 |
| Iowa Correctional Institution for Women | 0.161 | 0.301 | **+0.140** | 0.021 |
| Clarinda Correctional Facility | 0.240 | 0.330 | **+0.090** | 0.047 |

**政策意涵**：如果 Iowa 矯正署要部署模型，可以「**只對這 3 個 unit 客製化 threshold**、其他 unit 維持 global」— 介於「全 unit 客製」(Acc 大降) 跟「全 global」(浪費 unit 信號) 之間的折衷。

### 3.7 v9 DCA — 本研究最強的政策層級結論（未被 v13/v14 撼動）

**在 threshold probability ∈ [0.05, 0.85] 整個合理區間內，校準後的模型嚴格優於 Iowa 矯正署現有的 Risk Ranking 系統**。Sanity check：單獨用 Risk Ranking 訓練 → AUC 僅 0.55（幾乎隨機）→ 證實連 Iowa 自己的風險評估也缺關鍵變數。

---

## 4. 為什麼 AUC 卡在 ~0.69（資料層級的 Bayes 風險）

3 種獨立評估方式給出一致答案 **AUC 0.68-0.70**：

| 評估方式 | AUC |
|---|---|
| Random multi-seed (10 splits) | 0.689 ± 0.020 |
| Bootstrap on seed=42 | 0.712 ± 0.021 |
| Time-aware multi-window | 0.685 ± 0.017 |

根本原因：資料缺乏文獻證實的關鍵 predictor — 犯罪史、就業/收入、物質濫用、精神健康、家庭支持、出獄後居住穩定性。11 個變數裡真正有信號的只有 4-5 個（Supervising Unit、Risk Ranking、Months Supervised、Age、Sex）。

**結論：要突破 AUC 0.69 必須換資料，不是換模型**。

---

## 5. 檔案地圖

| 檔案 | 內容 |
|---|---|
| `期末專案.ipynb` | 組員的 v0 原版（LR / RF / XGB / Stacking） |
| `v1` ~ `v8`.ipynb | 早期版本（threshold fix / 特徵工程 / Optuna / 公平性診斷 / cost-sensitive / het stack / time-aware） |
| `v9_calibration_dca.ipynb` | Isotonic + DCA ⭐ 政策層級結論（仍成立） |
| `v10_joint_acc_f1.ipynb` | (Acc+F1)/2 threshold 出處 |
| **`v11_acc_focused.ipynb`** | **主推做法 + Acc 最高做法都在這** |
| `v12_course_aligned.ipynb` | 課程 canonical methods (LASSO stack / PD) |
| `v13_robust_eval.ipynb` | 10-seed × bootstrap × time-aware |
| **`v14_group_aware.ipynb`** | **Holm-Bonferroni + 4 group-aware 策略對照** |
| `report_summary.md` | 完整版本對比與發現總結 |
| `handover.md` | 本檔案 |
| `gen_v10.py` ~ `gen_v14.py` | Notebook 生成器 |
| `Iowa_Prison_Recidivism_Status,_Current_Cohort.csv` | 原始資料 |
| `pyproject.toml` / `uv.lock` | 環境依賴（用 `uv run` 執行） |

---

## 6. 如何重現

```bash
uv sync

# 主推 + Acc 最高做法（一個 notebook 兩個 operating point）
uv run jupyter nbconvert --to notebook --execute v11_acc_focused.ipynb \
    --output v11_acc_focused.ipynb --ExecutePreprocessor.timeout=900

# v13/v14（驗證統計發現）
uv run jupyter nbconvert --to notebook --execute v13_robust_eval.ipynb \
    --output v13_robust_eval.ipynb --ExecutePreprocessor.timeout=1800
uv run jupyter nbconvert --to notebook --execute v14_group_aware.ipynb \
    --output v14_group_aware.ipynb --ExecutePreprocessor.timeout=1800
```

時間：v11 ~5 min、v13 ~15 min、v14 ~25 min。

---

## 7. 如果接手後想繼續改

| 方向 | 預期效果 | 難度 |
|---|---|---|
| **加新資料欄位**（犯罪史 / 就業 / 物質濫用） | AUC +0.05~0.10，會打破 ceiling | 困難（要找新資料） |
| **縮短預測窗口**（3 年 → 6 月） | 降低 Bayes 風險，AUC 可能 +0.05 | 中（要重定義 label） |
| **只對 Newton / Iowa Women / Clarinda 客製 threshold** | 這 3 unit F1 大幅↑、overall Acc 不損 | 簡單，**v14 推薦的折衷** |
| 加 SHAP 解釋 | 不影響 metric 但報告更專業 | 簡單 |
| 更多 Optuna trials / 更複雜 ensemble | v13 證實無幫助 | 簡單但無效 |
| Race-thr / Per-sex calibration | v14 證實全部 null | 不要再試 |
| Deep learning（TabNet / FT-Transformer） | 預期 AUC ±0.005 | 中等，預期無效 |

**強烈不建議**：threshold 工程（除「3 個 unit 客製」外）、blend 權重搜尋、加更多 boosting model、更深 Optuna — v13/v14 證實全部在 noise band 內。
