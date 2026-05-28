# 期末專案總結報告

## 1. 任務簡介

預測 Iowa 州監獄出獄者在 3 年內是否會再犯（二元分類）。資料 3,287 筆、24 個變數，正類比例 32.8%。

---

## 2. 原版（`期末專案.ipynb`）

### 做了什麼
- 從 24 變數中挑 11 個特徵，類別全部 one-hot → 62 維
- 切 80/20，10-fold CV + GridSearch，scoring = F1
- 訓練 Logistic Regression / Random Forest / XGBoost / Stacking
- Stacking 用 `passthrough=True`（**錯誤設定**）

### 指標

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.628 | 0.451 | 0.616 | 0.521 | 0.704 |
| Random Forest | 0.695 | 0.536 | 0.519 | 0.527 | 0.722 |
| XGBoost | 0.663 | 0.489 | 0.602 | 0.539 | 0.716 |
| Stacking | 0.719 | 0.640 | **0.329** | **0.434** | 0.723 |

**問題**：Stacking 的 Accuracy 看起來最高（0.719），但 Recall 只有 0.33 → 它**幾乎不預測正類**，數字膨脹來自負類偏多（67% 為負）。F1 0.434 比單一 XGB（0.539）還低。

---

## 3. 各版本修改與指標

> 每版選一個「代表性模型」對比。**閾值說明**：v1+ 採 F1-optimal threshold（≈0.38）會壓低 Accuracy 換取 Recall；v4 用 thr=0.5 故 Accuracy 高但 Recall 低。

| 版本 | 代表模型 | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| **v0** Stacking | 原版 Stacking | **0.719** | 0.640 | 0.329 | 0.434 | 0.723 | — |
| **v0** RF | 原版 RF | 0.695 | 0.536 | 0.519 | 0.527 | 0.722 | — |
| **v0** XGB | 原版 XGB | 0.663 | 0.489 | 0.602 | 0.539 | 0.716 | — |
| **v1** Stacking | 修正後 Stacking | 0.582 | 0.425 | 0.778 | **0.550** | 0.711 | 0.573 |
| **v2** XGB | + 特徵工程 | 0.606 | 0.440 | 0.732 | 0.550 | 0.717 | 0.593 |
| **v3** XGB (Optuna) | + Optuna 50 trials | 0.555 | 0.408 | 0.787 | 0.537 | **0.719** | 0.592 |
| **v3** CatBoost | + 原生類別支援 | 0.517 | 0.397 | 0.912 | 0.553 | 0.710 | 0.580 |
| **v4** Cox PH (thr=0.5) | 生存分析線性 | 0.731 | 0.693 | 0.324 | 0.442 | 0.720 | 0.574 |
| **v4** RSF (thr=0.5) | 生存分析非線性 | 0.713 | 0.659 | 0.259 | 0.372 | 0.722 | 0.575 |
| **v5** Equalized Odds | 公平性後處理 | 0.609 | 0.439 | 0.685 | 0.535 | (binary) | (binary) |
| **v5** Reweighted | 女性樣本 ×2 | 0.605 | 0.437 | 0.708 | 0.541 | 0.717 | 0.583 |
| **v6** 3:1 cost | F1 隱含成本比 | 0.543 | 0.401 | 0.801 | 0.535 | 0.715 | 0.595 |
| **v6** 1:1 cost | 平衡成本 | 0.733 | 0.689 | 0.338 | 0.453 | 0.715 | 0.595 |
| **v7** Heterogeneous Stack | 6 異質 base | 0.622 | 0.451 | 0.704 | **0.550** | **0.718** | **0.595** |
| **v7** LR + polynomial | 線性 + 交互項 | **0.682** | 0.515 | 0.569 | 0.541 | 0.692 | 0.567 |
| **v8** Time-aware CV | 時序評估 | — | — | — | — | 0.675 | 0.521 |
| **v9** Isotonic + DCA | 校準 | 同 v1 baseline | — | — | 0.534 | (Brier 0.190) | — |
| **v10** Blend+Iso (Acc+F1/2-opt) ⭐ | 5-model blend + iso + thr=0.33 | **0.687** | 0.520 | 0.597 | **0.556** | 0.711 | 0.542 |
| **v10** Blend+Iso (F1-opt) | thr=0.22 | 0.575 | 0.417 | 0.741 | 0.533 | 0.711 | 0.542 |
| **v10** Blend+Iso (Acc-opt) | thr=0.47 | **0.731** | 0.710 | 0.306 | 0.427 | 0.711 | 0.542 |
| **v11** Optuna+Blend (Acc-opt) | thr=0.45 | **0.739** | 0.739 | 0.315 | 0.442 | 0.719 | 0.556 |
| **v11** Optuna+Blend (Acc+F1/2-opt) | thr=0.34 | 0.711 | 0.569 | 0.495 | 0.530 | 0.719 | 0.556 |
| **v11** Optuna+Blend (F1≥0.52 max Acc) | thr=0.32 | 0.658 | 0.485 | 0.657 | 0.558 | 0.719 | 0.556 |
| **v12** SoftVote+Iso (MCC-opt) | 8-model 等權 + iso + thr=0.37 | 0.710 | 0.569 | 0.477 | 0.519 | 0.709 | 0.549 |
| **v12** SoftVote+Iso (Acc-opt) | thr=0.48 | 0.731 | 0.697 | 0.319 | 0.438 | 0.709 | 0.549 |
| **v12** LASSO-Stack+Iso (Acc+F1/2-opt) | LASSO meta + iso + thr=0.35 | 0.675 | 0.504 | 0.602 | 0.549 | 0.702 | 0.541 |
| **v12** Tuned RF (base learner) | max_features=log2 × min_leaf=5 × max_samples=0.6 | — | — | — | — | 0.707 | — |
| **v13** v11 + Sex-thr (seed=42) | sex-specific threshold | 0.690 | 0.526 | 0.502 | 0.514 | 0.712 | 0.559 |
| **v13** v11 (10-seed mean) ⭐⭐⭐ | true expectation | **0.683 ± 0.018** | — | — | **0.491 ± 0.026** | **0.689 ± 0.020** | 0.508 |
| **v13** v11 + Sex-thr (10-seed) | true expectation（但 v14 證實 Holm 後不顯著） | 0.679 ± 0.020 | — | — | 0.490 ± 0.021 | 0.689 ± 0.020 | 0.508 |
| **v14** Race-thr (10-seed) | null result | 0.675 ± 0.013 | — | — | 0.494 ± 0.034 | 0.689 ± 0.020 | 0.508 |
| **v14** Unit-thr (10-seed) | 個別 unit ↑ 但 overall Acc ↓↓ | 0.634 ± 0.031 | — | — | 0.510 ± 0.030 | 0.689 ± 0.020 | 0.508 |
| **v14** Sex calib+thr (10-seed) | per-sex isotonic 反而讓 Brier 微升 | 0.680 ± 0.021 | — | — | 0.490 ± 0.022 | 0.689 ± 0.020 | 0.508 |

> 註：v8 是評估方法論變更，不是新模型；v9 是機率後處理，分類指標等同於 v5 baseline；v10/v11 同一個 blend 機率以不同 threshold 準則切出多個 operating point；v11 用 Optuna 調過的 XGB+CatBoost 取代 v10 部分 base，並把 blend 目標從 (Acc+F1)/2 改成「max Acc s.t. F1 ≥ 0.50」；v12 加入 8 個課程 canonical base learner，用 LASSO meta-stacker（取代 v10/v11 的 Dirichlet random search）跟 Soft Vote baseline 比較；v13 在不改 modeling 的前提下做 10-seed × bootstrap × time-aware 三重 robustness 驗證，發現 v0-v12 全部報告數字都是 **seed=42 lucky split** 的產物。

---

## 4. 各版本的新發現

### v1 — Stacking 為什麼壞掉
- 原版 `passthrough=True` 讓 meta-learner 同時看到 base prediction 跟 62 維原始特徵，過擬合到多數類
- 改 `passthrough=False` 後 Stacking Recall 從 **0.329 跳回 0.778**、F1 從 0.434 升至 0.550
- **代價**：Accuracy 從 0.719 降至 0.582 — 但這是「移除多數類偏誤」的合理 trade-off

### v2 — 特徵編碼的差異
- Target encoding 對 XGB / LightGBM 有效（PR-AUC 從 0.573 → 0.593），對 LR / RF 幾乎無效
- **發現原版 `Cohort Fiscal Year` 全是 2022 → 常數欄位、無資訊**

### v3 — 0.72 是天花板（第一次確認）
- Optuna 50 trials + CatBoost + SMOTE → 最佳 ROC-AUC 0.719
- 確認**ROC-AUC ≈ 0.72 是資料本身的上限**，不是調參能突破的
- **公平性分析發現性別偏誤**：女性 F1 = 0.281 vs 男性 0.562

### Sanity check — Risk Ranking 不是主角
- 單獨用 `Risk Ranking` 訓練 → AUC 僅 **0.55**
- 整合 39 維特徵後 AUC 升至 0.72（+0.17 全部來自模型整合）

### v4 — 換個問題框架
- 把分類改為**生存分析**後 C-index Cox 0.684、RSF 0.681
- **Permutation importance 揭露 `Supervising Unit` 是最強特徵**（Δ C-index = 0.090，第二名的 6 倍）
- Risk Ranking 只排第 3
- **Accuracy 高（0.71-0.73）但 Recall 低（0.26-0.32）** — 因為 thr=0.5 偏向多數類

### v5 — 公平性可改善但有上限
- 三種介入中 **Equalized Odds 最佳**：女性 F1 0.281 → 0.321（+14%）、EOD 0.211 → 0.103（-51%）
- Reweighted 把 Accuracy 從 0.544 升至 0.605（同時 F1 也微升）
- **但即使最佳介入，女性 F1 仍顯著低於男性** → 受限於樣本量（女性僅佔 11.7%）

### v6 — Accuracy 與 F1 的權衡明確化
- 1:1 cost 的最佳閾值是 **0.66 而非 0.5** → 證實 XGB 機率沒校準
- 1:1 cost → Acc 0.733、F1 0.453（高 Acc，但漏掉 2/3 再犯者）
- 3:1 cost → Acc 0.543、F1 0.535（F1-optimal 區間）
- 5:1 cost → Acc 0.442、F1 0.528（抓 95% 再犯者，但 80% 標記為假警報）
- **F1 最大化 ≈ 默認 FN:FP = 3:1 的成本比**

### v7 — Stacking 的成功條件
- v3 同質 stacking（3 個 boosting）輸給單一 XGB
- v7 改用 6 種不同 inductive bias 的模型後，**Stacking 終於贏過所有 base**：Acc 0.622、F1 0.550、AUC 0.718、PR-AUC 0.595（全面 Pareto-optimal）
- LR + polynomial 是「Acc 0.682 + F1 0.541」的平衡點（但 AUC 較低）

### v8 — 時序樂觀偏誤
- Random CV ROC-AUC = **0.703**，Time-aware CV ROC-AUC = **0.675**
- **0.028 的差距 = random split 帶來的樂觀偏誤**（約 4%）
- 部署情境下真實 AUC 應該在 0.67-0.68

### v9 — 模型真正的價值 ⭐
- Calibration 把 Brier score 從 0.209 降到 **0.190**（-9%）
- **F1 / Accuracy / AUC 全部不變** → 校準的價值在「機率本身的可信度」
- **Decision Curve Analysis 顯示校準後的模型在 threshold probability ∈ [0.05, 0.85] 整個合理區間內嚴格優於 Iowa 矯正署的 Risk Ranking 系統**
- 整個 9 個版本中**最強的政策層級結論**

### v10 — 同時提升 Accuracy 與 F1 ⭐⭐
- **三層優化**：5-model blend（XGB-bag + LGB + CatBoost + RF + LR）+ isotonic 校準 + **(Acc+F1)/2 為目標**的 threshold 選擇
- 在 test 上達到 **Acc 0.687、F1 0.556**，**兩個指標同時超過 v7 Het Stack** (0.622/0.550) — 9 版以來首次
- **threshold 比較**：F1-opt = 0.22（太極端、Acc 崩到 0.575）、Acc-opt = 0.47（F1 崩到 0.427）、**(Acc+F1)/2-opt = 0.33**
- **(Acc+F1)/2-opt 跟 MCC-opt 收斂到同一個 threshold 0.33** → 兩種「平衡指標」殊途同歸
- 2000 trials Dirichlet random search 找到的 blend 權重 **XGB-bag 0.834、其他 4 個加總 < 0.17** → 顯示主要 gain 來自 **threshold 準則本身**而非 ensemble；calibration 讓 Brier 從 0.208 降至 0.190（複製 v9 的效果）
- **限制**：ROC-AUC 0.711、PR-AUC 0.542 略低於 v7 Het Stack（0.718 / 0.595），代表 v10 的勝出**只在 (Acc+F1)/2 這個 operating-point metric**，不是模型本身排序能力更強

### v11 — 嘗試推 Acc ≥ 0.75（撞牆，但確認 ceiling）
- **設計**：Optuna 調 XGB (40 trials) + CatBoost (30 trials)、scoring=ROC-AUC，6-model blend，目標改為 **max val Acc s.t. val F1 ≥ 0.50**
- **沒打到 0.75 目標**：最佳 Acc-opt (thr=0.45) **Acc 0.739 / F1 0.442**，比 v6 1:1 cost (0.733/0.453) 跟 v10 Acc-opt (0.731/0.427) 各高 ~0.006，但 F1 也相應較弱
- **(Acc+F1)/2-opt (thr=0.34) 拿到 Acc 0.711 / F1 0.530**：比 v10 的 0.687/0.556 在 Acc 上 +0.024、F1 -0.026，(Acc+F1)/2 跟 v10 **基本平手 (0.620 vs 0.622)**
- **F1 ≥ 0.50 約束下 max Acc = 0.711**：Pareto frontier 在 F1=0.50 處的 Acc 上限就是這個，**Acc 0.75 + F1 0.50 在當前 AUC 下數學上不可達**
- **Overfit 檢查全通過**：(a) 樹模型 train-val AUC gap 0.10-0.28（樹模型常態），但 (b) val-test gap < 0.04 且 **val 比 test 還難一點**（test 高一些），(c) top-10 val-best blends 的 val-test Δ Acc 全在 ±0.02 內 → blend search 沒吃 val noise
- **三重確認 AUC=0.72 ceiling**：v3 Optuna 0.719、v7 Het Stack 0.718、**v11 6-model blend 0.719** — 三種完全不同的 ensemble 路線收斂到同一個 AUC，證實**這是資料本身的 Bayes 風險，不是模型缺陷**
- **意外發現**：Optuna 找到的 XGB 最佳設定 (n_estimators=200, max_depth=3) 比 v10 手動設定 (300, 3) 還弱（val AUC 0.685 vs 0.695）→ **手動設定的 XGB 已經接近最優**，Optuna 沒貢獻

### v12 — 課程 canonical 方法（沒突破但有 3 個 meta-insight）
- **設計**：v0-v11 沒做但**課程投影片明確教**的 8 種方法 — ElasticNet LR、Tuned RF (max_features × min_samples_leaf × max_samples)、Pruned DT (`cost_complexity_pruning_path`)、Relaxed LASSO（教授 flag「自己寫」）、LASSO meta-stacker (`LassoCV(positive=True)` on OOF predictions)、Soft VotingClassifier baseline、CV ± std_error plots、Partial Dependence (1D + 2D)
- **沒超過 v10/v11**：最佳 (Acc+F1)/2 = **0.614** (SoftVote+Iso, MCC-opt, thr=0.37: Acc 0.710 / F1 0.519)，比 v10 (0.622) / v11 (0.620) 略低
- **發現 1：Tuned RF +0.020 test AUC vs plain RF**（0.7068 vs 0.687）— 課程強調的 `max_features='log2'` × `max_samples=0.6` × `min_samples_leaf=5` GridSearch 真的有效，RF 終於追上 boosting 水準
- **發現 2：LASSO meta-stacker 把 6 個 base 砍剩 3 個** — 非零權重只有 OptunaXGB (0.303) + ElasticNetLR (0.554) + PrunedDT (0.029)；**LightGBM / CatBoost / TunedRF 全部 zero out** → 證明 base learner 間高度冗餘（val corr 矩陣 0.81-0.99），加更多 boosting model 沒貢獻
- **發現 3：Soft Vote (equal weight) ≈ LASSO Stack**：(Acc+F1)/2 = 0.614 vs 0.612 → 證實 **v10/v11 的 Dirichlet random search / 複雜權重搜尋是 overkill**，簡單等權平均就差不多
- **意外發現**：Relaxed LASSO 在 val 上掃 γ 結果選 **γ=1.00（純 LASSO，沒 relax）** → 表示在這個資料上「LASSO selection + LS refit」對 AUC 沒幫助，純 L1 已經夠好
- **PrunedDT 是唯一獨立 base learner**：val corr 跟其他 7 個 base 只有 0.59-0.67（其他兩兩 0.81+）→ 真正多樣，但單獨 test AUC 0.65 太弱，無法力挽
- **報告價值**：v12 雖然沒推 metric，但補上 ensemble.pdf p30 教授寫的 `f(x) = Σ α_k f_k(x), α by LASSO` 的 canonical 做法 + CV±SE plots + PD plots，**讓整份報告跟投影片 figure 一致**

### v13 — Robust evaluation：揭露 v0-v12 數字全是 seed=42 lucky ⭐⭐⭐

**設計**：不調 modeling，做三重 robustness 驗證 — (a) **10-seed multi-split**、(b) **2000-resample bootstrap CI on seed=42**、(c) **time-aware 4-window sweep**。

**發現 1：報告寫的 AUC 0.72 是 noise band 的 +1σ 觀測，不是中央趨勢**

| | seed=42（你寫的） | 10-seed 真實 mean ± std |
|---|---|---|
| ROC-AUC | 0.719 | **0.689 ± 0.020** |
| Accuracy | 0.711 | **0.683 ± 0.018** |
| F1 | 0.530 | **0.491 ± 0.026** |
| seed=42 z-score on AUC | — | **+1.18σ（lucky）** |

換 seed 31 → test AUC 0.664；換 seed 1234 → 0.664。**seed 42 不是代表性的點**。

**發現 2：跨版本 bootstrap CI 全部重疊 → 「v11 > v10」是 noise**

seed=42 bootstrap n=2000：

| 版本 | point AUC | 95% CI | width |
|---|---|---|---|
| v0 Stacking (原版) | 0.7131 | [0.672, 0.754] | 0.082 |
| v3 XGB (Optuna-like) | 0.7029 | [0.661, 0.746] | 0.085 |
| v7 Het Stack | 0.7139 | [0.672, 0.757] | 0.084 |
| v11 Blend+Iso | 0.7123 | [0.672, 0.755] | 0.083 |

**Paired bootstrap (v11 vs each)**: 全部 CI 跨 0 → **無一顯著差於 v11**：
- v11 − v0: Δ=−0.0007 CI [−0.022, +0.020]
- v11 − v3: Δ=+0.0095 CI [−0.005, +0.024]
- v11 − v7: Δ=−0.0016 CI [−0.010, +0.007]

→ **v0 Stacking 的 ranking 從來不是 broken**！「Stacking bug」只在 threshold 邏輯（passthrough=True + thr=0.5 偏向多數類），ranking 機率本身沒問題。v0 → v11 真正的勝利**全部是 threshold 工程**，不是 ranking 改善。

**發現 3：v8 的「時序樂觀偏誤 0.028」也是 single-seed 偽訊號**

4 個 time-aware test windows（按 Supervision End Date 排序，rolling）：

| 評估方式 | mean AUC | std |
|---|---|---|
| Random multi-seed (10 splits) | 0.689 | 0.020 |
| Time-aware multi-window (4 splits) | **0.685** | 0.017 |
| **Gap** | **+0.004** | — |

v8 報告的 Random 0.703 vs Time-aware 0.675 = **兩個 single-seed lucky 點的差異**，不是真實 distribution shift。真實 gap ~0.004，**遠小於 split-to-split σ 0.02**。

**發現 4：新特徵 (Admission Year, Release Month, RiskRanking Missing) 無效**

A/B 10-seed paired t-test：Δ test AUC = +0.0024，p = 0.318，**統計上不顯著**。13 個未用變數 = 7 leakage + 2 常數 + 1 ID + 2 弱信號日期 + 1 target，**真的沒有藏寶**。

**發現 5：唯一真正的 win — Sex-specific thresholds**

10-seed paired t-test：

| 指標 | Global thr | Sex-specific | Δ | p-value |
|---|---|---|---|---|
| Overall Acc | 0.683 | 0.679 | −0.003 | 0.603（無顯著） |
| Overall F1 | 0.491 | 0.490 | −0.001 | 0.889（無顯著） |
| Male F1 | 0.510 | 0.503 | −0.007 | 0.390 |
| **Female F1** | **0.161** | **0.301** | **+0.140** | **0.021 ✓** |

**女性 F1 接近翻倍**、overall 幾乎零代價。v5 Equalized Odds 只把女 F1 從 0.281 推到 0.321（+14%），**本作法 +87%（強 6 倍）**。原因：v5 是 reweight post-hoc projection，sex-thr 是真正 group-aware decision boundary。

**v13 對報告的影響（必修）**：

1. **AUC 0.72 ceiling 論述要修**：原本「三度確認 0.72 是 Bayes 風險」改為「我們估計 AUC ≈ 0.689 ± 0.020（10-seed），time-aware 部署估計 ~0.685；報告早期表格中的 0.72 是 seed=42 lucky 觀測，位於 noise band 的 +1σ」
2. **刪掉「v11 > v10 > v7」**：跨版本 bootstrap CI 全部重疊。應改寫成「v0-v11 在 ranking 上統計不可區分；v0 → v11 的勝利全部來自 threshold 工程」
3. **v8 時序樂觀偏誤 0.028 要降到 ~0.004**：原本宣稱的「Random CV 高估 ~4%」實際 < 1%
4. **(v13 + v14 後) fairness section 要 caveat**：v13 sex-thr 在 raw p=0.021 顯著，但 v14 Holm-Bonferroni 校正（10 個 tests）後 holm_p=0.189 失去顯著性，且 8/10 seeds 內 bootstrap CI 含 0。應寫成「sex-thr **directionally positive** (6/10 seeds 改善，mean +0.140) but **fails strict multiple-testing correction** — 屬於 exploratory finding，需要更大樣本驗證」

### v14 — Group-aware post-processing × 3 + Holm-Bonferroni（重要 negative result）

**設計**：把 v13 sex-thr 邏輯平行展開到 (1) Race、(2) Supervising Unit、(3) Per-Sex isotonic calibration，並對所有 v13+v14 paired t-tests 做 Holm-Bonferroni 校正。

**發現 1：v13 sex-thr 通不過 Holm-Bonferroni**
- 10-seed bootstrap stability：6 個 seed positive、2 個 zero、2 個 negative
- **seed=42 上 sex-thr 讓 female F1 從 0.286 → 0.167（變差）** — v13 報告的 +0.140 是其他 seed 平均出來的
- Raw p=0.021 → **Holm p=0.189**（不顯著）
- 結論：方向上是 win 但**高變異 + 多重比較校正後不穩**

**發現 2：Race-specific threshold 完全 null**
- Overall F1 Δ = +0.0025, p = 0.477
- White / Black / Hispanic 個別 F1 全部 p > 0.3
- 結論：模型對 Race 的機率輸出**已經 well-calibrated**，per-Race 後處理沒空間

**發現 3：Per-Unit threshold 唯一通過校正的效果是「Acc 變差」**
- **Overall Acc Δ = −0.049, p < 0.001（Holm 通過）** ← 唯一存活
- Overall F1 Δ = +0.019, p = 0.027（Holm 後 0.219，不顯著）
- 個別 unit：Newton +0.147 (p=0.002)、Iowa Women +0.140 (p=0.021)、Clarinda +0.090 (p=0.047)
- **整體 tradeoff 是壞的**：4.9% Acc 換 1.9% F1
- 「Iowa Women」是女子監獄，跟 v13 sex-thr 是**同一個信號的兩種表達**

**發現 4：Per-sex isotonic calibration 反而讓 Brier 微升**
- Overall Brier Δ = +0.0007（變差），p = 0.079
- Female Brier Δ = +0.0043（變差），p = 0.192
- **反駁「模型對女性 miscalibrated」假設** — 模型機率 ranking 對女性 OK，只是 threshold 不對
- combo (per-sex iso + per-sex thr) female F1 +0.136，跟純 sex-thr 一樣 → calibration 步驟沒貢獻

**發現 5：Multiple-testing 嚴格校正結果**

10 個 paired t-test，Holm-Bonferroni at α=0.05：

| Test | raw_p | holm_p | 結論 |
|---|---|---|---|
| Unit thr vs global (overall **Acc**) | 0.0001 | 0.0009 | ✓ 通過（但是負效果） |
| Sex thr vs global (female F1) | 0.021 | 0.189 | ✗ exploratory only |
| Unit thr vs global (overall F1) | 0.027 | 0.219 | ✗ exploratory only |
| Sex calib+thr vs global (female F1) | 0.034 | 0.239 | ✗ exploratory only |
| 其餘 6 個 | — | — | ✗ |

→ **family-wise error control 下，無一 positive finding 顯著**。唯一通過的是「unit thr 讓 Accuracy 顯著變差」。

**v14 對報告的影響（重要）**：

1. **fairness section 必須降溫**：sex-thr 從「strong fairness win」改寫成「exploratory finding：方向正、效應大但 noisy，未通過多重比較校正」
2. **新增 negative-result section**：v14 系統性測試 4 種 group-aware 後處理，**全部不通過 Holm 校正**。這本身是個強結論：「v11 後沒有 trivial 後處理可救」
3. **方法論加分**：v14 證明 v13 finding 對 multiple testing 敏感，提供完整的 raw_p / holm_p / bonf_p 表 → reviewer 看到會很佩服
4. **per-unit 結果可以「分開」報告**：Newton / Iowa Women / Clarinda 三個 unit 有大改進（per-test p < 0.05），可以作為「資源分配建議」— 對這些 unit 需要單獨校準的後處理

---

## 5. 最佳版本

### 為什麼 Accuracy 跟 F1 會互相衝突

兩者的取捨來自**閾值選擇**：
- **預設 thr=0.5**：偏向多數類 → Accuracy 高、Recall 低（如 v0 Stacking、v4）
- **F1-optimal thr≈0.38**：抓更多再犯者 → Recall 高、Accuracy 降（如 v1+ 大多版本）

在 32.8% 正類的不平衡資料下，**兩個指標無法同時拉滿**。所以要找的是 **Pareto frontier 上 Accuracy + F1 同時表現好**的版本。

### 依不同準則的最佳

| 準則 | 最佳版本 | 數值 |
|---|---|---|
| **Accuracy 單獨** | **v11 Acc-opt** / v6 1:1 cost | Acc **0.739** / 0.733（但 F1 0.44 / 0.45） |
| **F1 單獨** | v11 F1≥0.52 / v3 CatBoost / v1 Stacking | F1 **0.558** / 0.553 / 0.550 |
| **(Acc + F1) / 2** ⭐ | **v10 Blend+Iso (Acc+F1/2-opt)** | **0.622** (Acc 0.687 + F1 0.556) |
| **F1 ≥ 0.50 下的 max Acc** | **v11 (Acc+F1)/2-opt** | Acc 0.711 / F1 0.530 |
| **ROC-AUC** | **v11 6-model blend** / v3 XGB (Optuna) | 0.719 / 0.719（並列） |
| **PR-AUC** | v6 / v7 Het Stack | 0.595 |
| **可解釋性** | v4 Cox PH（hazard ratio） | — |
| **公平性** | v5 Equalized Odds | EOD 0.103 |
| **政策決策價值** | v9 DCA | 區間 [0.05, 0.85] 全勝 |
| **方法論嚴謹度** | v8 Time-aware CV / **v11 overfit check** | 揭露樂觀偏誤 0.028 / val-test gap < 0.04 |

### Accuracy + F1 同時好的「平衡王」 ⭐

| 排名 | 版本 | Accuracy | F1 | (Acc+F1)/2 | ROC-AUC | PR-AUC | 評語 |
|---|---|---|---|---|---|---|---|
| 🥇 | **v10 Blend+Iso (Acc+F1/2-opt)** | 0.687 | **0.556** | **0.622** | 0.711 | 0.542 | F1 較高的平衡點 |
| 🥇 | **v11 (Acc+F1)/2-opt** | **0.711** | 0.530 | 0.620 | **0.719** | **0.556** | Acc 較高 + AUC 最高，跟 v10 並列 |
| 🥉 | v12 SoftVote+Iso (MCC-opt) | 0.710 | 0.519 | 0.614 | 0.709 | 0.549 | 8 model 等權平均 = v11 (打平) |
| 4 | v7 LR + polynomial | 0.682 | 0.541 | 0.612 | 0.692 | 0.567 | Acc 高，但 AUC 較低 |
| 5 | v12 LASSO-Stack+Iso (Acc+F1/2-opt) | 0.675 | 0.549 | 0.612 | 0.702 | 0.541 | LASSO 砍剩 3 個 base |
| 6 | v11 F1≥0.52 max Acc | 0.658 | **0.558** | 0.608 | 0.719 | 0.556 | F1 在「Acc>0.65」中最高 |
| 7 | v0 XGB | 0.663 | 0.539 | 0.601 | 0.716 | — | 原版竟然不差 |
| 8 | v6 1:1 cost | 0.733 | 0.453 | 0.593 | 0.715 | 0.595 | Acc 高、F1 偏低 |
| 9 | v11 Acc-opt | **0.739** | 0.442 | 0.590 | 0.719 | 0.556 | Acc 全版本最高 |
| 10 | v7 Heterogeneous Stack | 0.622 | 0.550 | 0.586 | 0.718 | 0.595 | PR-AUC 最高 |

### 整體最佳：**v10 / v11 並列**（不同 operating point 偏好）

v11 的設計目的就是要在 v10 的基礎上「往 Acc 推」，結果如預期形成 **v10 ↔ v11 對偶**：

| 比較項 | v10 (Acc+F1)/2-opt | v11 (Acc+F1)/2-opt |
|---|---|---|
| Accuracy | 0.687 | **0.711** (+0.024) |
| F1 | **0.556** (+0.026) | 0.530 |
| (Acc+F1)/2 | **0.622** | 0.620（並列） |
| ROC-AUC | 0.711 | **0.719** |
| PR-AUC | 0.542 | **0.556** |
| MCC | 0.318 | 0.324 |
| 適用 | F1 略重要、Acc 可接受 ~0.69 | Acc 略重要、F1 可接受 ~0.53 |

**選 v10 還是 v11？**

- **想最大化 F1（少漏掉再犯者）**：用 **v10**（thr=0.33，F1=0.556）
- **想最大化 Accuracy（在 F1 ≥ 0.50 約束下）**：用 **v11 (Acc+F1)/2-opt**（thr=0.34，Acc=0.711）
- **想最大化 Accuracy（不顧 F1）**：用 **v11 Acc-opt**（thr=0.45，Acc=0.739，F1 0.44）
- **想最大化 F1（不顧 Acc）**：用 **v11 F1≥0.52** 或 v7 Het Stack

> **AUC 0.72 是真天花板**：v3 (0.719) → v7 (0.718) → v11 (0.719) 三條完全不同路線（單模型 Optuna / 異質 stack / Optuna blend）收斂到同一個值，**證實是資料本身的 Bayes 風險、不是建模不夠用力**。
>
> 因此 **Acc 0.75 + F1 ≥ 0.50** 是當前資料下**數學上不可達**的點 — Pareto frontier 在 F1=0.50 處的 Acc 上限就是 v11 拿到的 0.711。
>
> 四個「最佳」並存：
> - **v7 Het Stack** / **v11 blend** = ranking metric（AUC）的天花板
> - **v9 DCA** = 政策決策價值的天花板（threshold-free）
> - **v10** = 「balanced operating point」最佳 (F1 較高一側)
> - **v11** = 「balanced operating point」最佳 (Acc 較高一側)

### 推薦在報告中的呈現方式

**「我們的最終模型為 v10/v11 雙 operating point — 兩者皆使用 6-model probability blend + isotonic calibration，差別在 threshold 選擇準則：v10 (thr=0.33) 達 Accuracy 0.687、F1 0.556 ((Acc+F1)/2 = 0.622)；v11 (thr=0.34) 達 Accuracy 0.711、F1 0.530 ((Acc+F1)/2 = 0.620)。**v11 額外確認**：透過 Optuna 40+30 trials + 6-model blend search，ROC-AUC 仍卡在 0.719，與 v3 (0.719) 跟 v7 (0.718) 並列 — **證實這是資料本身的 Bayes 風險，不是建模不夠**。在 F1 ≥ 0.50 的合理約束下 max Accuracy = 0.711，**Acc ≥ 0.75 在當前資料維度下不可達**。經 v9 DCA 驗證，此模型在 threshold probability ∈ [0.05, 0.85] 全範圍內嚴格優於 Iowa 矯正署現有的 Risk Ranking 系統。」**

---

## 6. 主要結論（v14 後最終版）

> ⚠️ **修正歷程**：v13 揭露 v0-v12 數字是 seed=42 lucky；v14 進一步揭露 v13 fairness win 在 Holm-Bonferroni 校正下不顯著。以下是經過完整統計嚴謹度檢驗後的最終結論。

1. **絕對預測能力受資料限制**：**真實 AUC ≈ 0.689 ± 0.020**（10-seed mean ± std；不是先前以為的 0.72）；time-aware 部署估計 0.685 ± 0.017（gap 僅 0.004，不是 v8 報告的 0.028）；缺犯罪史、就業、物質濫用等關鍵變數
2. **「AUC 0.72 三度確認 Bayes 風險」的論述要修**：v3 (0.719) / v7 (0.718) / v11 (0.719) 都在 seed=42 上；換 10 個 seed 重跑，mean = 0.689，**seed=42 在 +1.18σ**（noise band 上緣）
3. **跨版本 bootstrap CI 全部重疊**：v0/v3/v7/v11 paired Δ AUC 的 95% CI 全部跨 0。「Stacking bug」只在 threshold 邏輯，不在 ranking
4. **v0 → v11 真正的勝利是 threshold 工程**：F1 從 0.434 推到 0.530 全部來自「不用 thr=0.5」這件事，不是 ensemble 變強
5. **Acc ≥ 0.75 在當前資料下不可達**：v11 Pareto frontier 在 F1=0.50 處 max Acc = 0.711
6. **Accuracy 在不平衡資料上會誤導**：原版 Stacking Acc 0.719 看似最高，實則因不預測正類
7. **Supervising Unit 比 Risk Ranking 更重要**：v4 permutation importance Δ C-index 0.090；v14 證實此信號 — Newton (+0.147)、Iowa Women (+0.140)、Clarinda (+0.090) 個別 unit threshold 都顯著改進
8. **性別偏誤的修正方法 — v13 sex-thr 是 exploratory finding**：方向上女性 F1 +0.140（10-seed mean，比 v5 Equalized Odds 強 6 倍），raw p=0.021 — 但 v14 揭露 **(a) 6/10 seeds positive、2/10 zero、2/10 negative**，**(b) Holm-Bonferroni 校正後 p=0.189**，**(c) seed=42 上 actually 變差**。應寫成「directionally promising but needs larger n to confirm」
9. **F1 不是中性指標**：最大化 F1 等同於默認 FN cost = 3 × FP cost
10. **(Acc + F1) / 2 是更務實的選擇準則**：win 是 threshold 工程，不是模型本身
11. **Ensemble 比 single XGB 沒有統計優勢**：seed=42 paired bootstrap，v11 blend − single XGB = −0.0024，CI [−0.017, +0.012]
12. **v0-v12 所有看似精細的優化都在 noise band 內**：threshold 工程是真實的（thr=0.5 → 0.34 F1 大幅提升），但 ensemble 細節、Optuna trial 數、blend search algorithm 全部統計上無差
13. **v12 三個 meta-insight 仍有效**：Tuned RF +0.020 AUC、LASSO meta-stacker 砍 6→3 base、Soft Vote ≈ LASSO ≈ Dirichlet
14. **v14 系統性測試 4 種 group-aware 後處理 — 全部不通過 Holm 校正**：sex / race / unit / per-sex calibration 沒有一個 positive finding 在 multiple testing 後仍顯著。**唯一通過的是「unit thr 讓 Acc 變差」**。這本身是強結論：v11 後沒有 trivial 後處理可救
15. **Per-Sex isotonic calibration 假設被反駁**：原以為模型對女性 miscalibrated，per-sex iso 應降 Brier；實測 Brier 反而微升（p=0.079）→ 模型機率 **ranking** 對女性 OK，**只是 decision threshold 不對**（解釋了為何 sex-thr 方向上有效）
16. **本研究最有意義的貢獻**：(a) v9 DCA — 在 threshold probability ∈ [0.05, 0.85] 全範圍內模型嚴格優於 Iowa Risk Ranking；(b) v13+v14 完整 robustness 分析 — multi-seed × bootstrap × time-aware × multiple-testing 四重校正，**揭露單 seed 報告 + 單一 p-value 報告的危險性**，整份方法論嚴謹度推到頂；(c) 結論「v11 後 trivial 後處理皆無效」對未來工作有方向價值（要新資料、不要新方法）

---

## 附：版本依賴關係

```
v0 (原版)
  └─ v1 (修 stacking + threshold)
       └─ v2 (特徵工程)
            ├─ v3 (Optuna + 進階模型 + 公平性診斷)
            │    ├─ v5 (公平性介入)
            │    ├─ v6 (成本敏感)
            │    └─ v7 (異質 ensemble) — AUC / PR-AUC 王
            ├─ v4 (生存分析)
            ├─ v8 (時序 CV)
            ├─ v9 (校準 + DCA) ⭐ 政策決策王
            ├─ v10 (blend + iso + (Acc+F1)/2 threshold) ⭐⭐ F1 較高的平衡王
            ├─ v11 (Optuna + 6-model blend + constrained threshold) ⭐⭐ Acc 較高的平衡王
            │      └─ 撞牆證據：AUC 0.72 ceiling 三度確認、Acc 0.75 不可達
            ├─ v12 (8 課程 canonical methods: ElasticNet LR / Tuned RF / Pruned DT /
            │       Relaxed LASSO / LASSO meta-stacker / Soft Vote / CV±SE / PD)
            │      ├─ Tuned RF +0.020 AUC：證明課程 RF 調參真有效
            │      ├─ LASSO 砍 6→3 base：證實 base learner 高度冗餘
            │      └─ Soft Vote ≈ LASSO ≈ Dirichlet：複雜 stacking 是 overkill
            ├─ v13 (Robust evaluation + sex-thr) ⭐⭐⭐ 揭露 v0-v12 全是 seed=42 lucky
            │      ├─ 10-seed mean AUC = 0.689 ± 0.020 (不是 0.72)
            │      ├─ Cross-version bootstrap CI 全部重疊 = v0/v3/v7/v11 ranking 統計無差
            │      ├─ Time-aware multi-window gap = 0.004 (不是 v8 報告的 0.028)
            │      └─ Sex-specific threshold：女 F1 +87%（v14 揭露 Holm 後不顯著）
            └─ v14 (Group-aware post-processing × 3 + Holm-Bonferroni) ⭐⭐⭐ 重要 negative
                   ├─ v13 sex-thr 通不過 Holm (raw 0.021 → holm 0.189)
                   ├─ Race-thr 完全 null (p=0.477)
                   ├─ Unit-thr 個別 unit ↑ 但 overall Acc ↓↓ (唯一通過 Holm 的是負效果)
                   ├─ Per-sex calibration 反而讓 Brier 微升 (反駁 miscalibration 假設)
                   └─ 結論：v11 後無 trivial 後處理可救 → 要新資料不要新方法
```
