# Knowing When to Refer: diabetic retinopathy grading at a new hospital

ENM 5310 (Fall 2026) final project, Mohamad Dakik.

**Report:** [Mohamad_Dakik_final_project_report.pdf](Mohamad_Dakik_final_project_report.pdf)

A diabetic retinopathy (DR) grader trained at one hospital (APTOS, India) is deployed at two others (Messidor-2, France, and DDR, China). The project asks three questions:

1. **Diagnose**: is the failure caused by the training data, model capacity, training approach, or image features?
2. **Detect**: does the model's own uncertainty flag the new hospital, and the photos it gets wrong?
3. **Fix**: what can the new hospital do with no labels, and with 25 to 500 of its own labeled photos?

Every model runs on frozen [RETFound](https://github.com/rmaphoh/RETFound) features (1024 dimensions per photo). The models are softmax regression with a Laplace posterior, MLPs, GPs, an ordinal model and a multi-fidelity GP, written in JAX and NumPy. Each experiment repeats over 5 seeds with fixed splits.

## Repository layout

```
dr-new-hospital-adaptation/
├── Mohamad_Dakik_final_project_report.pdf   the final report
├── README.md, PROTOCOL.md                   overview and the evaluation protocol (fixed before any experiment)
├── src/                                     shared modules, imported by every script
├── experiments/                             one script per experiment; each writes a CSV to results/
├── analysis/                                per-photo predictions for the figures, then all figures and tables
├── notebooks/                               Colab notebooks for feature extraction
├── results/                                 every result file used in the report
└── figures/                                 every figure in the report
```

| Path | What it is |
|---|---|
| `src/protocol.py` | Data loading, duplicate removal, group splits, metrics (see `PROTOCOL.md`) |
| `src/drref.py` | MAP and Laplace softmax regression, evidence selection of τ², uncertainty split, conformal sets |
| `src/models.py` | MLPs, GP on the grade, weighted and label-smoothed Laplace, ordinal model, multi-fidelity GP, Laplace posterior update, CORAL, EM prior |
| `experiments/phase1a.py` | Site transfer matrix, and two sites tested on the third |
| `experiments/phase1cd.py`, `gp_rerun.py` | Capacity ladder and training approaches |
| `experiments/regsweep.py` | Regularization sweeps |
| `experiments/ensemble_check.py` | Deep ensemble of 5 MLP heads: its epistemic uncertainty at each site, next to the Laplace model's |
| `experiments/shortcut_check.py` | The APTOS photo cluster shortcut and the Simpson's paradox check |
| `experiments/phase3.py` | Fixes at the new hospital: label free methods, then 25 to 500 local labels |
| `experiments/phase3_graham.py` | Add-on arm: Graham source model, then Laplace update, on the same draws as `phase3.py` |
| `analysis/fig_data.py`, `detect_data.py` | Per-photo predictions and uncertainty used by the figures |
| `analysis/figures.py`, `make_tables.py` | All report figures (`figures/`) and LaTeX tables (`results/tab_*.tex`) |
| `notebooks/01_extract_features_colab.ipynb` | Colab: RETFound feature extraction for the three datasets |
| `notebooks/02_image_variants_colab.ipynb` | Colab: Graham-harmonized features and 4 degraded copies of each APTOS photo |

## Reproduce

1. Download APTOS 2019, Messidor-2 and DDR (Kaggle mirrors are linked in notebook 01). Get access to the gated RETFound weights on Hugging Face (`YukunZhou/RETFound_mae_natureCFP`).
2. Run notebooks 01 and 02 on Colab (GPU). Put the resulting `X_*.npy` and `meta_*.csv` files in `data/` (not tracked by git).
3. Install the requirements: `pip install jax optax numpy scipy scikit-learn pandas matplotlib`.
4. Run, from anywhere (each script finds `src/` and works relative to the code root):
   ```
   python experiments/phase1a.py && python experiments/phase1cd.py && python experiments/gp_rerun.py
   python experiments/regsweep.py && python experiments/shortcut_check.py && python experiments/ensemble_check.py
   python experiments/phase3.py 0 5 && python experiments/phase3_graham.py
   python analysis/fig_data.py && python analysis/detect_data.py
   python analysis/figures.py && python analysis/make_tables.py
   ```
   On a 2-core CPU, `phase3.py` takes about 25 minutes per seed and everything else takes minutes. Every script saves after each seed, so an interrupted run picks up where it stopped.

   To rebuild only the figures and tables from the saved results (no data needed): `python analysis/figures.py && python analysis/make_tables.py`. Note that `fig2` and the detection figures need `results/fig2_preds.npz` and `results/detect.npz`, which are included.

## Data and licenses

The datasets keep their own licenses and are not included here. The RETFound weights are CC BY-NC 4.0.
