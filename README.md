<div align="center">

<img src="assets/banner.svg" alt="Financial Stress Prediction – 8th place on Zindi" width="100%"/>

<br/>

**Can mobile money transactions reveal financial hardship before it happens?**
<br/>
A fast, deterministic, fully reproducible solution that finished **8th** in the Zindi *Financial Stress Prediction Challenge (October Edition)*.

<br/>

![Zindi](https://img.shields.io/badge/ZINDI-8TH%20PLACE-F5C518?style=for-the-badge)
![Python](https://img.shields.io/badge/PYTHON-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LIGHTGBM-4.7.0-2dd4bf?style=for-the-badge)
![scikit-learn](https://img.shields.io/badge/SCIKIT--LEARN-1.9.1-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Runtime](https://img.shields.io/badge/RUNTIME-~100%20SEC-8957e5?style=for-the-badge)
![License](https://img.shields.io/badge/LICENSE-MIT-6aa84f?style=for-the-badge)

</div>

---

> [!NOTE]
> **Status:** ✅ Completed &nbsp;·&nbsp; 🏁 Competition closed &nbsp;·&nbsp; 🏅 8th place (private leaderboard, after Zindi's code review)

## 🏆 Achievement

<p align="center">
  <a href="COMPETITION_URL">
    <img src="assets/certificate.png" alt="Zindi certificate – 8th place" width="640"/>
  </a>
</p>

<p align="center">
  <b>8th place</b> on the private leaderboard · private score <code>0.735653011</code> · public score <code>0.744551693</code><br/>
  Code independently reviewed and reproduced by the Zindi team.
</p>

---

## ✨ Highlights

| | |
|---|---|
| 🎯 **Task** | Predict the probability that a customer faces liquidity stress in the next 30 days, from 6 months of mobile money history |
| 📏 **Metric** | 60 % Log Loss + 40 % ROC-AUC (raw probabilities, no thresholds) |
| 🧠 **Core idea** | The target behaves like a thresholded **risk index** built from 7 behavioural signals, so a small structural model beats a large generic ensemble |
| ⚡ **Speed** | About **100 seconds** end to end on a Windows CPU, no GPU |
| 🔁 **Reproducible** | Fixed seeds, deterministic LightGBM, pinned dependencies |
| 🧪 **Honest validation** | Leave-one-snapshot-out CV, ablation study, full disclosure of what the model uses |

## 📊 Results

| Stage | Log Loss | ROC-AUC | Competition score |
|---|---|---|---|
| Leave-one-snapshot-out CV: structural model only | 0.22686 | 0.92261 | 0.74028 |
| Leave-one-snapshot-out CV: structural + residual (final) | **0.22680** | **0.92267** | **0.74036** |
| Zindi public leaderboard | | | 0.744551693 |
| Zindi private leaderboard | | | **0.735653011** (8th) |

<p align="center">
  <img src="assets/journey.svg" alt="Public score by approach" width="760"/>
</p>

> [!TIP]
> The jump did not come from a bigger model. Tuning gradient boosting gained about 0.001 of Log Loss, while understanding *how the target behaves* gained about 0.007.

## 🧭 How it works

```mermaid
flowchart LR
    A[("Train.csv<br/>Test.csv")] --> B["7 behavioural risk factors<br/>recent 3 months vs older 3 months"]
    B --> C["Structural probit model<br/>fixed starting weights, fitted by Nelder-Mead"]
    C --> D["LightGBM residual stage<br/>init_score = structural log-odds"]
    D --> E["Per-snapshot recalibration"]
    E --> F[("submission.csv")]
```

### 1. Seven risk factors

Months 1 to 3 are the *recent* window and months 4 to 6 the *older* baseline. Each factor is capped at its 99th percentile and then z-scored.

| Factor | Meaning |
|---|---|
| `bal_drop` | Relative drop in average daily balance, floored at 0 |
| `inc_drop` | Relative drop in inflows (received + deposit + bank transfers), floored at 0 |
| `wd_ratio` | Recent withdrawals divided by older withdrawals |
| `disc_ratio` | Recent discretionary spending (paybill + merchant pay) divided by older spending |
| `out_in` | Outflows divided by inflows in the recent window |
| `bal_vol` | Standard deviation of the six monthly balances |
| `inactive` | `1 - x_90_d_activity_rate` |

### 2. Structural probit model

$$P_{\text{struct}} = \Phi\left(c_s + \frac{S}{\sigma}\right), \qquad S = \frac{\sum_{j=1}^{7} w_j z_j}{\sum_{j=1}^{7} |w_j|}$$

Weights start at `[5, 3, 3, 2, 4, 2, 1]` with `σ = 0.35` and are fitted by minimising Log Loss. The intercept `c_s` of each snapshot is solved so that the mean prediction matches the 15 % stress rate seen in every training snapshot.

### 3. LightGBM residual stage

Shallow, heavily regularised trees (`num_leaves` 7 to 15, `max_depth` 3 to 4) learn small non-linear corrections on top of the structural log-odds, using 201 rank-transformed features. Five parameter variants times five seeds give 25 boosters. The stage is only kept if it improves cross-validated Log Loss by more than `2e-5`. It did (`+0.00006`), so the final model is almost identical to the structural one (correlation 0.99997).

## 🔍 Transparency note

> [!IMPORTANT]
> **The notebook uses row order.** In `Train.csv` and `Test.csv` the rows of each customer are stored in consecutive blocks (4 per customer in Train, 3 in Test). The position inside the block is used as a *snapshot index* for validation folds, within-snapshot rank transforms and per-snapshot calibration.
>
> This is a property of the file layout, not a real column, so I measured how much it matters. An **ablation with no snapshot information at all** (global z-scores, one global intercept) scores **0.22677 Log Loss / 0.92267 AUC**, against **0.22670 / 0.92271** with snapshots. The predictive power comes from the behavioural features, not from the file ordering.

## 🚀 Quick start

**1. Clone and install**

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/REPO_NAME.git
cd REPO_NAME

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
pip install jupyterlab
```

**2. Get the data**

Download `Train.csv`, `Test.csv` and `SampleSubmission.csv` from the [competition page](COMPETITION_URL) and put them **in the repository root**, next to the notebook. The data is not stored in this repository.

**3. Run**

```bash
jupyter lab                      # open financial_stress_solution.ipynb and run all cells
# or headless:
jupyter nbconvert --to notebook --execute financial_stress_solution.ipynb
```

**4. Outputs**

| File | Content |
|---|---|
| `submission_structural.csv` | Structural model only |
| `submission_nb4.csv` | **Final submission** (structural + residual stage) |

## 📁 Repository structure

```text
.
├── financial_stress_solution.ipynb   # final solution (end to end, about 100 s)
├── ablation_no_row_order.ipynb       # same model with no snapshot / row-order information
├── requirements.txt
├── assets/
│   ├── banner.svg
│   ├── journey.svg
│   └── certificate.png
├── LICENSE
└── README.md                         # Train.csv, Test.csv, SampleSubmission.csv go here (git-ignored)
```

## 🔁 Reproducibility

- `SEED = 42` for `random`, `numpy` and `PYTHONHASHSEED`.
- LightGBM: `deterministic=True`, `force_row_wise=True`, `num_threads=4`, seeds `[909, 11, 22, 33, 44]`.
- Nelder-Mead and `brentq` in SciPy are deterministic.
- Tested with Python 3.12.9, `lightgbm==4.7.0`, `numpy==2.5.4`, `pandas==3.1.0`, `scikit-learn==1.9.1`, `scipy==1.18.1`.
- Competition rules respected: only the provided data, open-source packages only, no AutoML, raw probabilities clipped to `[1e-5, 1 - 1e-5]`.

## 💡 What I learned

1. **Plateaus are information.** Five rounds of feature engineering, tuning, seed averaging and stacking all stopped at the same Log Loss. That was the signal to stop tuning and study the data-generating process.
2. **Simple can win.** Seven interpretable factors and two fitted parameters beat a large gradient boosting stack.
3. **Test your assumptions.** Ablations showed which parts of the pipeline mattered and which did not.
4. **Document what you use,** including the uncomfortable parts.

## 🙏 Acknowledgements

The structural probit formulation was inspired by the public write-up of the September edition of this challenge: [`AbderrahmaneTB/financial-stress-prediction-2nd-place`](https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place). All code in this repository was written from scratch and trained only on the October competition data. Thanks to [Zindi](https://zindi.africa) for hosting the challenge.

## 📬 Contact

**Gehan Sultan** · Zindi: [`Gehan_sultan`](https://zindi.africa/users/Gehan_sultan) · [LinkedIn](https://www.linkedin.com/in/YOUR_LINKEDIN) · [GitHub](https://github.com/YOUR_GITHUB_USERNAME)

If you find this useful, a ⭐ on the repository is appreciated.

## 📄 License

Released under the [MIT License](LICENSE). The competition data remains subject to its own license (CC BY-SA 4.0) and is not redistributed here.
