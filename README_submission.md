# Beginner Track: Financial Stress Prediction Challenge (October Edition)
## Solution Documentation – Team "Hero"
# Zindi competetion

* **Competition:** Beginner Track: Financial Stress Prediction Challenge (October Edition)
* **Team Name:** Hero (`Gehan_sultan`)
* **Final Submission File:** `submission_nb4.csv` (Submission ID: `GWBnPKmb`)
* **Leaderboard Standing:** Rank #10 Private (`0.735653011`) | Public (`0.744551693`)

---

## 1. Overview and Objectives

### Problem Statement & Purpose
Mobile money transactions are central to household and small-business liquidity across Africa. Before a formal default occurs, customers exhibit subtle shifts in cash-flow behaviour—such as declining daily balances, reduced inflows, or rising outflow-to-inflow ratios. The objective of this solution is to predict the probability that a customer will experience liquidity stress (`liquidity_stress_next_30d`) within the 30 days following an observation date, using six months of historical mobile money activity.

### Objectives & Expected Outcomes
* Produce well-calibrated, raw probability estimates optimized for Zindi's weighted evaluation metric (**60% Log Loss + 40% ROC-AUC**).
* Deliver a fast, deterministic, fully reproducible pipeline built strictly with open-source Python tools that financial institutions can deploy to flag at-risk customers early for proactive intervention.

### Key Data Insights
* **Cohort Structure:** `Train.csv` contains 40,000 rows (10,000 customers × 4 consecutive monthly snapshots) and `Test.csv` contains 30,000 rows (10,000 customers × 3 consecutive monthly snapshots).
* **Consistent Stress Base Rate:** Every monthly snapshot in the training set contains exactly **1,500 positive cases out of 10,000 customers (15.0%)**.
* **Snapshot Label Independence:** Positive labels per customer across snapshots follow an independent $\text{Binomial}(4, 0.15)$ distribution with near-zero residual correlation, confirming no target leakage across customer rows.
* **Test Base-Rate Validation:** Applying the training intercept directly to `Test.csv` without forced calibration already yields mean predictions of `0.151`, `0.149`, and `0.150`, empirically confirming the 15.0% test base rate.
* **Dominant Behavioural Signals:** Contrasting recent 3-month activity (`M1–M3`) against the prior 3-month baseline (`M4–M6`) yields strong standalone predictors of liquidity stress—led by balance drop (`AUC = 0.7287`), recent outflow-to-inflow ratio (`AUC = 0.7192`), and income drop (`AUC = 0.7191`).

## 2. Architecture Diagram

```text
+-------------------------------------------------------------------------+
|                       1. EXTRACT (Raw CSV Data)                         |
|   Train.csv (40,000 x 184)   |   Test.csv (30,000 x 183)                |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|                     2. TRANSFORM & LOAD (In-Memory)                     |
|  - Derive temporal snapshot index (Train: 0..3 | Test: 4..6)            |
|  - Branch A (Structural): 7 behavioural ratios -> 99% cap -> Cohort Z   |
|  - Branch B (Residual): 201 features -> signed log1p -> Cohort Pct Rank |
+-------------------+---------------------------------+-------------------+
                    |                                 |
                    v                                 v
+-----------------------------------+   +---------------------------------+
|   3A. MODELING: Structural Probit |   |   3B. MODELING: LightGBM Resid. |
|  - Linear score S = (w . z)/|w|   |   |  - init_score = logit(P_struct) |
|  - Fit w & sigma via Nelder-Mead  |   |  - 5 param variants x 5 seeds     |
|  - Solve cohort intercept c_s     |   |  - Early-stopped tree counts    |
|    (15% base-rate calibration)    |   |  - Cohort log-odds recalibration|
+-------------------+---------------+   +-----------------+---------------+
                    |                                     |
                    +------------------+------------------+
                                       |
                                       v
+-------------------------------------------------------------------------+
|                  4. INFERENCE, VALIDATION & SUBMISSION                  |
|  - Apply residual stage only if LOMO CV Log Loss gain > 2e-5 (Passed)   |
|  - Clip probabilities to [1e-5, 1 - 1e-5] & verify schema assertions    |
|  - Export final submission_nb4.csv (30,000 rows)                        |
+-------------------------------------------------------------------------+
```

---

## 3. ETL Process

### Extract
* **Data Sources & Formats:** Official Zindi competition datasets (`Train.csv`, `Test.csv`, `SampleSubmission.csv`) in standard UTF-8 CSV format. No external datasets or pretrained models are used.
* **Data Volume:** 70,000 total customer-snapshot records across 183 feature columns plus `ID` and target (`liquidity_stress_next_30d`).
* **Extraction Method:** Automated file discovery via `find_file()` using `pandas.read_csv()` directly inside `Notebook4.ipynb` (zero manual preprocessing in Excel or external software).

### Transform
All feature engineering and preprocessing steps are executed programmatically inside `Notebook4.ipynb`:
1. **Temporal Snapshot Indexing:** Because records are stored in contiguous blocks per customer (4 rows/customer in `Train`, 3 rows/customer in `Test`), each row is assigned its snapshot cohort index (`index % 4` for Train; `4 + index % 3` for Test).
2. **Structural Behavioural Feature Engineering:** Aggregation helpers (`month_sum`, `value`, `income`, `outflow`) contrast the recent window (`M1–M3`) against the older baseline (`M4–M6`) to compute 7 financial stress indicators:
   * `bal_drop`: Relative drop in average daily balance (`recent` vs. `older`), floored at 0.
   * `inc_drop`: Relative drop in total inflows (`received` + `deposit` + `transfer_from_bank`), floored at 0.
   * `wd_ratio`: Ratio of recent withdrawals to older withdrawals.
   * `disc_ratio`: Ratio of recent discretionary spending (`paybill` + `merchantpay`) to older discretionary spending.
   * `out_in`: Ratio of total outflows to total inflows during the recent 3-month window.
   * `bal_vol`: Standard deviation of monthly daily average balances across all 6 months.
   * `inactive`: Account inactivity rate (`1 - x_90_d_activity_rate`).
3. **Winsorization & Standardization:** Each of the 7 factors is capped at its 99th percentile to control extreme outliers, then standardized (z-scored) within each snapshot cohort to remove macro and seasonal drift across observation months.
4. **Residual Feature Matrix (201 features):** Numeric features undergo a signed log transform (`sign(x) * log1p(|x|)`), categorical features (`gender`, `region`, `smartphone`, `segment`, `earning_pattern`) are one-hot encoded, and all features plus the 7 risk factors are converted into within-snapshot percentile ranks (`float32`).

### Load
* Transformed feature arrays (`Z_TR`, `Z_TE`) and DataFrames (`X_TR`, `X_TE`) are stored in contiguous NumPy/Pandas memory structures (`float32`/`float64`) for fast vectorized matrix operations and zero-overhead `lightgbm.Dataset` construction.
* Final predictions are left-merged onto `SampleSubmission.csv` by `ID` via `write_submission()` to guarantee exact row ordering before exporting `submission_nb4.csv`.

---

## 4. Data Modeling & Validation

### Theoretical Foundation & Model Architecture
1. **Stage 1 – Structural Probit Risk Model:**
   * Exploratory analysis showed that the target behaves like a thresholded latent risk index. We compute a normalized weighted risk score $S = \frac{\sum_{j=1}^{7} w_j z_j}{\sum_{j=1}^{7} |w_j|}$ and map it to a probability via the standard normal cumulative distribution function:
     $$P_{\text{struct}} = \Phi\left(c_s + \frac{S}{\sigma}\right)$$
   * Starting from domain-informed weights `[5.0, 3.0, 3.0, 2.0, 4.0, 2.0, 1.0]` and $\sigma = 0.35$, parameters are fitted by minimizing binary Log Loss via deterministic Nelder-Mead (`scipy.optimize.minimize`). Full-train fitted weights converge to `[4.97, 3.00, 2.98, 2.00, 3.87, 2.07, 1.10]` with $\sigma = 0.348$.
   * For each snapshot $s$, the intercept $c_s$ is solved via root-finding (`scipy.optimize.brentq`) so that the mean predicted probability matches the historical 15.0% stress rate.
2. **Stage 2 – LightGBM Residual Correction:**
   * Using `logit(P_struct)` as `init_score`, shallow, heavily regularized LightGBM trees (`objective="binary"`, `num_leaves=7..15`, `max_depth=3..4`, `min_data_in_leaf=100..300`, `lambda_l2=50.0`, `feature_fraction=0.7`, `bagging_fraction=0.8`) learn subtle non-linear residual adjustments across 201 rank-transformed features.
   * Five hyperparameter variants are trained across 5 random seeds (`[909, 11, 22, 33, 44]`) for 25 boosters total, followed by cohort log-odds shift recalibration (`recalibrate()`). Correlation between structural-only and final residual predictions is `0.99997`.

*(Attribution: The structural probit formulation was inspired by the public 2nd-place write-up from the September edition of this challenge, `AbderrahmaneTB/financial-stress-prediction-2nd-place`. All code in this submission was written from scratch and trained exclusively on the October competition data.)*

### Validation Strategy & Ablation Check
* **Leave-One-Snapshot-Out Cross-Validation (LOMO CV):** Each of the 4 training snapshots (10,000 customers) is held out in turn while models train on the remaining 3 snapshots, preventing temporal leakage across customer histories.
* **Gating Rule:** The residual stage is included in the final submission only if it improves LOMO CV Log Loss by more than `2e-5` (achieved gain: `0.00006`).
* **Row-Order Ablation Check:** To confirm predictive power stems from the behavioural features rather than file ordering, an ablation using global z-scores and a single global intercept achieved **0.22677 Log Loss / 0.92267 AUC** vs. **0.22670 Log Loss / 0.92271 AUC** with snapshot cohorting—demonstrating virtually identical performance.

---

## 5. Inference, Environment & Reproducibility

### Inference Pipeline & Output Interpretation
* **Execution Flow:** During inference on `Test.csv`, the fitted structural parameters (`W_FULL`, `SIGMA_FULL`) compute baseline log-odds (`init_te`), the 25 trained LightGBM residual boosters predict additive log-odds adjustments, and `recalibrate()` maps the combined scores to calibrated probabilities in $(0, 1)$.
* **Output Interpretation:** Each value in `Target` represents the raw probability of liquidity stress in the next 30 days (no hard thresholding or rounding applied).
* **Retraining & Versioning Strategy:** In production, incoming monthly customer batches can be scored immediately using the saved structural weights and LightGBM boosters, with quarterly retraining triggered as new 30-day ground-truth labels become available.

### Coding Environment & Execution Instructions
* **Environment:** Local Windows PC (CPU execution; no GPU required)
* **Python Version:** `Python 3.12.9`
* **Dependencies (`requirements.txt`):**
  * `lightgbm==4.7.0`
  * `numpy==2.5.4`
  * `pandas==3.1.0`
  * `scikit-learn==1.9.1`
  * `scipy==1.18.1`
* **How to Run:**
  1. Install exact package versions: `pip install -r requirements.txt`
  2. Place `Train.csv`, `Test.csv`, and `SampleSubmission.csv` in the same directory as `Notebook4.ipynb`.
  3. Run all cells in `Notebook4.ipynb` sequentially from top to bottom to generate `submission_structural.csv` and **`submission_nb4.csv`**.

### Reproducibility Controls
* Fixed global seeds (`SEED = 42` for `random`, `numpy`, and `PYTHONHASHSEED`).
* Deterministic LightGBM settings (`deterministic=True`, `force_row_wise=True`, `num_threads=4`, fixed seed list `[909, 11, 22, 33, 44]`).
* Deterministic Nelder-Mead and `brentq` solvers in SciPy.

---

## 6. Run Time & Performance Metrics

### Run Time Breakdown (CPU)
* **Data Loading & Feature Engineering (Cells 1–2):** ~3 seconds
* **Structural Probit CV & Full Fit (Cells 3–4):** ~5 seconds
* **LightGBM Residual 4-Fold CV (Cell 5):** ~70 seconds (`18s` fold 0, `34s` fold 1, `51s` fold 2, `70s` fold 3)
* **Final Full-Train Residual Fit & Submission Export (Cell 6):** ~20 seconds
* **Total End-to-End Notebook Run Time:** ~1.7 minutes (~100 seconds)

### Performance Metrics & Leaderboard Scores
| Evaluation Stage | Log Loss (60% wt) | ROC-AUC (40% wt) | Weighted Competition Score |
|---|---|---|---|
| **LOMO CV – Structural Model Only** | `0.22686` | `0.92261` | `0.74028` |
| **LOMO CV – Structural + Residual (Final)** | `0.22680` | `0.92267` | `0.74036` |
| **Zindi Public Leaderboard** | — | — | `0.744551693` |
| **Zindi Private Leaderboard (Final)** | — | — | **`0.735653011` (Rank #10)** |

---

## 7. Error Handling, Logging & Maintenance

### Error Handling & Logging
* **Input Path Resolution:** `find_file()` checks standard working and input directories and raises an explicit `FileNotFoundError` if required competition CSVs are missing.
* **Numerical Stability:** Probabilities are clipped via `np.clip(..., 1e-7, 1 - 1e-7)` prior to `logit` and `log_loss` computations (and `[1e-5, 1 - 1e-5]` at export) to prevent division-by-zero or infinite Log Loss values.
* **Schema & Integrity Assertions:** `write_submission()` enforces four strict assertions before saving: exact row count match (`30,000`), exact `ID` ordering match against `SampleSubmission.csv`, zero `NaN`/null values, and all predictions strictly within `[0, 1]`.
* **Execution Logging:** Progress logs print dataset dimensions, per-snapshot positive counts, single-factor AUCs, fold-by-fold validation Log Loss, cumulative elapsed runtime, and test snapshot mean calibration checks (`0.15`).

### Maintenance, Monitoring & Lifecycle Management
* **Data Drift Monitoring:** Track monthly distributions of the 7 core risk factors (especially `bal_drop`, `inc_drop`, and `out_in`) using Population Stability Index (PSI) to detect macroeconomic shifts or mobile-money tariff changes.
* **Calibration Monitoring:** Periodically audit realized 30-day liquidity stress rates against the 15.0% baseline assumption (`TARGET_RATE`); if macro conditions shift the true default rate, update `TARGET_RATE` in `solve_intercepts()` and `recalibrate()`.

* **Scalability:** Because the structural model relies on vectorized NumPy operations and LightGBM uses shallow trees (`max_depth <= 4`), the pipeline scales linearly $O(N)$ to millions of customer accounts with minimal memory footprint.

---

## 8. Rules & Compliance Confirmation
* Trained exclusively on the official competition files (`Train.csv`, `Test.csv`); no external data or pretrained models were used.
* Uses only standard open-source Python packages; no AutoML tools were used.
* Outputs raw calibrated probabilities clipped to $[10^{-5}, 1 - 10^{-5}]$ without thresholding or rounding.
* Single team account (`Hero`) adhering to all Zindi competition rules.