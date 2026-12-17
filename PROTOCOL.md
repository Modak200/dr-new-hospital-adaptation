# Evaluation protocol (Phase 0, locked 2026-12-16)

These rules hold for every experiment in this repo. Code: `protocol.py`.

## A. Cleaning (per site)
- Duplicates are found by cosine similarity of RETFound features, after centering and scaling with statistics from all sites' photos (no labels used).
- **Exact twins** (cosine >= 0.999): keep one copy. If copies disagree on grade, drop the whole set, since the true grade is unknown.
- **Near twins** (cosine >= 0.98) form a group that always goes to the same split.

| Site | Photos | Kept | Dropped | Twin sets with conflicting grades | Near-twin groups |
|---|---|---|---|---|---|
| APTOS | 3662 | 3487 | 175 | 37 | 13 |
| Messidor-2 | 1744 | 1740 | 4 | 0 | 0 |
| DDR | 12522 | 12421 | 101 | 0 | 77 |

## B. Splits
- Every site, every seed (5 seeds): train 50% / val 15% / cal 15% / test 20%, stratified by grade, whole groups in one split.
- **Training site:** fit on train, tune and early stop on val, calibrate conformal sets on cal.
- **New site:** its test split is only used for evaluation. Its train split is the pool of local labeled photos (and of unlabeled photos for label free methods).
- A site's test split is the same in every experiment for a given seed.

## C. Tuning
- Hyperparameters are chosen by NLL on the training site's val split, with the same search budget for every model.
- New-site labels are never used for tuning. Label free methods may use the new site's unlabeled train-split photos, never its test photos.

## D. Metrics
Primary:
- **Referable AUROC**, ranking by P(grade >= 2).
- **Sensitivity at 80% specificity**, the ROC point on each test set.
- **Deployed sensitivity and specificity**: threshold set for 80% specificity on the training site's val split, then applied unchanged at the new site.
- **QWK** of predicted vs. true grade.
- **ECE**, top label, 15 bins.
- **% referable missed**: share of truly referable patients that the three way conformal rule (alpha = 0.1) sends home.

Secondary: NLL, coverage, set size, automation rate.

GP models predict a continuous grade N(mu, s^2). Grade probabilities are P(grade = k) = Phi((k + 0.5 - mu)/s) - Phi((k - 0.5 - mu)/s), with open ends at 0 and 4, so every metric is computed the same way for all models.

## E. Local label budget (fix experiments)
A new hospital has n_T labeled photos in total (25 to 500), drawn from its train split. A method that both adapts and calibrates splits that budget 50/50.

## F. Reporting
Mean ± standard error over 5 seeds. Comparisons use paired differences across seeds (same splits). A difference counts as real only if it is larger than 2 standard errors of the paired difference.
