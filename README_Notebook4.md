# Notebook5: structural risk model + LightGBM residual

## Why this notebook exists

Notebooks 1 to 4 used a plain GBM on raw features. They stopped at an OOF LogLoss of about 0.2339. This notebook uses a structure in the data that those notebooks ignored.

## What the data shows

- Rows are ordered by customer: 4 consecutive rows per customer in Train and 3 in Test. The position of a row inside its customer is its snapshot (month): 0 to 3 in Train, 4 to 6 in Test.
- Every training snapshot has exactly 1,500 positives out of 10,000, so the label is the top 15% of a risk score inside each snapshot.
- A fixed 7-factor risk score fits the labels very well: leave-one-month-out LogLoss 0.2269 and AUC 0.9226 with no machine learning model at all. The plain GBM got 0.2339 and 0.9180.

## Source of the idea

The approach follows the public 2nd place write-up of the September edition of this challenge (github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place). The code in this notebook is written from scratch for this dataset, and the weights are fitted on this Train file. Credit the source in your documentation for the code review.

## Method

1. Seven factors per row: balance drop, income drop, withdrawal ratio, discretionary spending ratio, outflow/income, balance volatility, inactivity. Recent = months M1 to M3, older = M4 to M6. Each factor is capped at its 99% quantile over all rows.
2. Each factor is z-scored inside its snapshot. The risk score is a weighted sum, and the probability is Phi(c + S / sigma). The intercept c is solved per snapshot so that the mean prediction is 15%.
3. Weights and sigma are fitted on the training labels by minimising LogLoss. They come out close to 5:3:3:2:4:2:1 and sigma about 0.35.
4. LightGBM residual: starts from logit(P0) as init_score and learns only small corrections, using within-snapshot percentile ranks of 201 features. Tree counts come from early stopping on a held-out month. 5 variants x 5 seeds.
5. Each test snapshot is re-calibrated to a 15% mean.
6. The residual stage is used only if it improves leave-one-month-out LogLoss.

## Outputs

- submission_structural.csv: structural model alone. This file was produced and checked on the real data (ID order, range, mean 0.15 per test snapshot).
- submission_nb4.csv: final file (structural + residual if it helps).

## Reading the results

- Reference: Notebook3 OOF LogLoss 0.2339, AUC 0.9180.
- Expected leave-one-month-out structural result: LogLoss about 0.2269, AUC about 0.9226, score about 0.7403.
- The residual gain in the original write-up was tiny (about 0.0001), so the structural file is the main result.

## Assumptions and risks

- The test snapshots are assumed to have a 15% stress rate each, as in every training snapshot. This is not stated by the organisers.
- The residual stage uses LightGBM, which is not installed in my environment, so it has not been executed. The structural part was executed fully.
- Single-month count columns can help in training months and fail in test months. If the residual file scores worse than the structural file on the leaderboard, use the structural one.
- Fixed seeds everywhere. Runtime: a few minutes for the structural part, about 10 to 20 minutes with the residual stage.
