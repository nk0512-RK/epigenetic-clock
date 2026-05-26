# stage1_training.py
# Epigenetic Clock — Stage 1: Train LASSO model on GSE40279 (Hannum dataset)
#
# Pipeline:
#   1. Parse series matrix header  → sample metadata (age, gender)
#   2. Load beta matrix table      → CpG × sample methylation values
#   3. Align samples               → common samples between both
#   4. QC                          → drop CpG sites with any missing values
#   5. Variance filter             → keep top 50,000 most variable CpG sites
#   6. LassoCV                     → learn epigenetic clock via 10-fold CV
#   7. Evaluate                    → cross-validated MAE and correlation
#   8. Report selected CpGs        → their coefficients (biological direction)
#   9. Save outputs                → model, predictions, plot

import gzip
import pickle
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import mean_absolute_error
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

# ─── 1. PARSE METADATA ──────────────────────────────────────────────────────
# The series matrix file has a header block with !Sample_* rows,
# then a data table of CpG beta values starting after !series_matrix_table_begin.
# We first scan the header to collect age and gender per sample ID.

print("=" * 60)
print("STEP 1: Parsing metadata from series matrix header")
print("=" * 60)

sample_ids     = []
ages           = []
genders        = []
data_start_line = None

with gzip.open('GSE40279_series_matrix.txt.gz', 'rt') as f:
    for i, line in enumerate(f):
        line = line.rstrip('\n')

        if line.startswith('!Sample_geo_accession'):
            # Tab-separated: field\t"GSM989827"\t"GSM989828"\t...
            parts = line.split('\t')[1:]
            sample_ids = [p.strip('"') for p in parts]

        elif line.startswith('!Sample_characteristics_ch1'):
            parts = line.split('\t')[1:]
            vals  = [p.strip('"') for p in parts]
            if vals and vals[0].startswith('age (y):'):
                ages = [float(v.split(': ')[1]) for v in vals]
            elif vals and vals[0].startswith('gender:'):
                genders = [v.split(': ')[1].strip() for v in vals]

        elif line.startswith('!series_matrix_table_begin'):
            # The NEXT line (i+1) is the column-header row of the data table.
            # skiprows=i+1 in pd.read_csv will skip lines 0..i, leaving
            # line i+1 as the first line read (which becomes the header row).
            data_start_line = i + 1
            break

# Build metadata DataFrame indexed by GSM accession ID
metadata = pd.DataFrame(
    {'age': ages, 'gender': genders},
    index=sample_ids
)
metadata.index.name = 'sample_id'

print(f"  Samples:    {len(metadata)}")
print(f"  Age range:  {metadata['age'].min():.0f} – {metadata['age'].max():.0f} years")
print(f"  Genders:\n{metadata['gender'].value_counts().to_string()}")
print(f"  Data table starts at file line {data_start_line}")
print(metadata.head())

# ─── 2. LOAD BETA MATRIX ────────────────────────────────────────────────────
# The data table (after the header block) has shape:
#   rows    = CpG site IDs (e.g. cg00000029)
#   columns = GSM sample accession IDs
# Values are beta values ∈ [0, 1] representing methylation level.

print("\n" + "=" * 60)
print("STEP 2: Loading beta matrix (may take 5–10 minutes)")
print("=" * 60)

# Read in chunks so tqdm can display a live progress bar.
# 473,034 is the CpG row count from !Sample_data_row_count in the header.
CHUNK_SIZE = 5_000
chunks = []
with tqdm(total=473_034, desc='  Reading', unit=' rows', ncols=72) as pbar:
    for chunk in pd.read_csv(
        'GSE40279_series_matrix.txt.gz',
        sep='\t',
        index_col=0,
        skiprows=data_start_line,
        compression='gzip',
        low_memory=False,
        chunksize=CHUNK_SIZE
    ):
        chunks.append(chunk)
        pbar.update(len(chunk))

beta = pd.concat(chunks)

# Strip any residual quote characters from index and column names
beta.index   = beta.index.str.strip('"')
beta.columns = beta.columns.str.strip('"')

# The last line of the data table is the GEO sentinel "!series_matrix_table_end"
# which appears as a row with NaN values; drop it if present.
if '!series_matrix_table_end' in beta.index:
    beta = beta.drop(index='!series_matrix_table_end')

print(f"  Shape: {beta.shape[0]:,} CpG sites × {beta.shape[1]:,} samples")
print(f"  Beta value range: {beta.values.min():.3f} – {beta.values.max():.3f}")
print(beta.iloc[:3, :4])

# ─── 3. ALIGN SAMPLES ───────────────────────────────────────────────────────
# Keep only samples that appear in BOTH the beta matrix columns and metadata index.
# Preserve the order from the original sample_ids list for reproducibility.

print("\n" + "=" * 60)
print("STEP 3: Aligning samples")
print("=" * 60)

common = [s for s in sample_ids if s in beta.columns and s in metadata.index]
beta     = beta[common]
metadata = metadata.loc[common]

print(f"  Samples in beta matrix:  {len(beta.columns)}")
print(f"  Samples in metadata:     {len(metadata)}")
print(f"  Aligned (common):        {len(common)}")

# ─── 4. QUALITY CONTROL ─────────────────────────────────────────────────────
# Drop CpG sites with ANY missing values across samples.
# Missing probes on Illumina 450K arrays are common (~1-5% of CpGs).

print("\n" + "=" * 60)
print("STEP 4: Quality control — removing CpG sites with missing values")
print("=" * 60)

n_before = beta.shape[0]
beta     = beta.dropna(axis=0)
n_after  = beta.shape[0]

print(f"  Before: {n_before:,} CpG sites")
print(f"  After:  {n_after:,} CpG sites  (removed {n_before - n_after:,})")

# ─── 5. BUILD X AND y ───────────────────────────────────────────────────────
# sklearn expects:
#   X — shape (n_samples, n_features) = (656, ~473K)
#   y — shape (n_samples,)            = (656,)
# We use float32 to cut memory use roughly in half vs float64.

print("\n" + "=" * 60)
print("STEP 5: Building feature matrix X and target vector y")
print("=" * 60)

X_full  = beta.T.to_numpy(dtype=np.float32)   # (n_samples, n_cpgs)
y       = metadata['age'].to_numpy(dtype=np.float32)
cpg_all = beta.index.tolist()

print(f"  X shape: {X_full.shape}   (rows=samples, cols=CpG sites)")
print(f"  y shape: {y.shape}   (chronological age in years)")

# ─── 6. VARIANCE FILTER ─────────────────────────────────────────────────────
# Running LASSO directly on 473K features is feasible but slow.
# A variance filter first keeps only the most informative CpG sites —
# sites with low variance across samples carry almost no predictive signal.
# Using the top 50K most variable sites is standard in epigenetic clock literature
# and recovers essentially the same clock CpGs as using all sites.

print("\n" + "=" * 60)
print("STEP 6: Variance filter — top 50,000 most variable CpG sites")
print("=" * 60)

var     = np.var(X_full, axis=0)            # variance across samples per CpG
top_idx = np.argsort(var)[::-1][:50_000]   # indices of top 50K highest-variance
X       = X_full[:, top_idx]
cpg_filtered = [cpg_all[i] for i in top_idx]

del X_full   # free ~1.2 GB of RAM
print(f"  Variance range (full):     {var.min():.6f} – {var.max():.6f}")
print(f"  Variance cutoff at 50K:    {var[top_idx[-1]]:.6f}")
print(f"  X filtered shape: {X.shape}")

# ─── 7. LASSO CROSS-VALIDATED TRAINING ──────────────────────────────────────
# LassoCV automatically:
#   - Searches a log-spaced grid of regularization strengths (alpha values)
#   - Uses 10-fold cross-validation to pick the alpha minimizing MSE
#   - Fits the final model on all data with the best alpha
#
# alpha controls how aggressively LASSO zeros out CpG coefficients:
#   larger alpha → fewer CpGs selected (sparser model)
#   smaller alpha → more CpGs selected (richer model)
#
# n_jobs=-1 uses all available CPU cores for parallelism.

print("\n" + "=" * 60)
print("STEP 7: LassoCV — 10-fold cross-validation to select alpha")
print("(This may take 10–30 minutes depending on hardware)")
print("=" * 60)

lasso = LassoCV(cv=10, max_iter=10_000, n_jobs=-1, random_state=42)
lasso.fit(X, y)

print(f"  Optimal alpha (regularization strength): {lasso.alpha_:.6f}")
print(f"  Model intercept: {lasso.intercept_:.4f}")

# ─── 8. EVALUATE — CROSS-VALIDATED PERFORMANCE ──────────────────────────────
# cross_val_predict gives held-out predictions for each sample,
# which gives an unbiased estimate of generalization performance.
# We report MAE (mean absolute error in years) and Pearson correlation.

print("\n" + "=" * 60)
print("STEP 8: Cross-validated evaluation")
print("=" * 60)

y_pred_cv = cross_val_predict(
    LassoCV(cv=10, max_iter=10_000, n_jobs=-1, random_state=42),
    X, y, cv=10
)

mae  = mean_absolute_error(y, y_pred_cv)
corr = np.corrcoef(y, y_pred_cv)[0, 1]

print(f"  Cross-validated MAE:         {mae:.2f} years")
print(f"  Cross-validated correlation: {corr:.4f}")
print(f"  (Hannum et al. 2013 original result: MAE ≈ 3.9 years)")

# Also compute in-sample fit (will be better than CV, shown for reference)
y_pred_train = lasso.predict(X)
mae_train    = mean_absolute_error(y, y_pred_train)
print(f"  In-sample MAE (training set only): {mae_train:.2f} years")

# ─── 9. SELECTED CpG SITES ──────────────────────────────────────────────────
# LASSO sets most coefficients to exactly zero.
# Non-zero coefficients identify the "clock CpGs":
#   positive coefficient → methylation INCREASES with age (hypermethylation)
#   negative coefficient → methylation DECREASES with age (hypomethylation)

print("\n" + "=" * 60)
print("STEP 9: Inspecting LASSO-selected CpG sites")
print("=" * 60)

sel_mask  = lasso.coef_ != 0
sel_cpgs  = [cpg_filtered[i] for i in np.where(sel_mask)[0]]
sel_coefs = lasso.coef_[sel_mask]

results_df = (
    pd.DataFrame({'CpG': sel_cpgs, 'coefficient': sel_coefs})
    .sort_values('coefficient', ascending=False)
    .reset_index(drop=True)
)

print(f"\n  Total CpG sites selected: {len(sel_cpgs)}")
print(f"  Positive coefficients (hypermethylated with age): {(sel_coefs > 0).sum()}")
print(f"  Negative coefficients (hypomethylated with age):  {(sel_coefs < 0).sum()}")

print("\n  Top 10 — strongest positive effect (age-associated gain of methylation):")
print(results_df.head(10).to_string(index=False))

print("\n  Top 10 — strongest negative effect (age-associated loss of methylation):")
print(results_df.tail(10).to_string(index=False))

# ─── 10. SAVE OUTPUTS ───────────────────────────────────────────────────────
# stage1_selected_cpgs.csv  — CpG IDs and coefficients for interpretation
# stage1_predictions.npy    — [chronological_age, predicted_age] per sample
# stage1_model.pkl          — full model + CpG lists for Stage 2 & 3

print("\n" + "=" * 60)
print("STEP 10: Saving outputs")
print("=" * 60)

results_df.to_csv('stage1_selected_cpgs.csv', index=False)

np.save('stage1_predictions.npy', np.column_stack([y, y_pred_cv]))

with open('stage1_model.pkl', 'wb') as f:
    pickle.dump({
        'lasso':          lasso,           # fitted LassoCV object (has .predict())
        'cpg_filtered':   cpg_filtered,    # 50K CpG names used as features
        'top_idx':        top_idx,         # indices into the full CpG list
        'selected_cpgs':  sel_cpgs,        # CpGs with non-zero coefficients
        'alpha':          lasso.alpha_,
        'mae_cv':         mae,
        'corr_cv':        corr,
    }, f)

print("  stage1_selected_cpgs.csv  — LASSO-selected clock CpGs and coefficients")
print("  stage1_predictions.npy    — [true_age, predicted_age] array")
print("  stage1_model.pkl          — model + metadata for Stage 2 & 3")

# ─── 11. PLOT: PREDICTED vs CHRONOLOGICAL AGE ────────────────────────────────

print("\n" + "=" * 60)
print("STEP 11: Plotting predicted vs chronological age")
print("=" * 60)

fig, ax = plt.subplots(figsize=(7, 6))

ax.scatter(y, y_pred_cv, alpha=0.45, s=18, color='steelblue', edgecolors='none')

lo = min(float(y.min()), float(y_pred_cv.min())) - 3
hi = max(float(y.max()), float(y_pred_cv.max())) + 3
ax.plot([lo, hi], [lo, hi], 'r--', linewidth=1.5, label='Perfect prediction')

ax.set_xlim(lo, hi)
ax.set_ylim(lo, hi)
ax.set_xlabel('Chronological Age (years)', fontsize=12)
ax.set_ylabel('Predicted Biological Age (years)', fontsize=12)
ax.set_title(
    f'Epigenetic Clock — GSE40279 (Hannum Training Set)\n'
    f'Cross-validated MAE = {mae:.2f} yr  |  r = {corr:.3f}',
    fontsize=12
)
ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig('stage1_predicted_vs_actual.png', dpi=150)

print("  stage1_predicted_vs_actual.png")

print("\n" + "=" * 60)
print("STAGE 1 COMPLETE")
print("=" * 60)
print(f"  Model trained on {len(common)} samples, {len(sel_cpgs)} clock CpGs selected")
print(f"  CV MAE = {mae:.2f} years  |  CV r = {corr:.3f}")
print("  Ready for Stage 2 (validation on GSE87571)")
