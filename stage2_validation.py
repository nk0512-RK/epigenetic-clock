# stage2_validation.py
# Epigenetic Clock — Stage 2: Validate on GSE87571 (independent healthy cohort)
#
# Goal: apply the trained Stage 1 LASSO clock to a completely new dataset and
# measure how well predicted biological age tracks chronological age.
# A good clock generalises: MAE should be close to ~3.9–6 years; r > 0.85.
#
# Pipeline:
#   1. Load Stage 1 model (trained LASSO + selected CpG list)
#   2. Parse series matrix metadata  → ages, genders for 732 samples
#   3. Load beta matrix (2 files)    → keep beta cols, drop detection p-value cols
#   4. Rename columns X{n} → GSM IDs using series matrix title mapping
#   5. Align samples                 → common samples in beta + metadata
#   6. Extract clock CpGs            → only the 108 selected by LASSO in Stage 1
#   7. Predict biological ages       → dot product with LASSO coefficients
#   8. Evaluate                      → MAE, correlation, plot
#   9. Save outputs

import gzip
import pickle
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

# ─── 1. LOAD STAGE 1 MODEL ──────────────────────────────────────────────────
# stage1_model.pkl contains:
#   lasso          — fitted LassoCV object (intercept + 50K coefficients)
#   selected_cpgs  — list of 108 CpG names with non-zero LASSO coefficients
#   cpg_filtered   — list of 50K CpG names used as features during training

print("=" * 60)
print("STEP 1: Loading Stage 1 trained model")
print("=" * 60)

with open('stage1_model.pkl', 'rb') as f:
    model_data = pickle.load(f)

lasso         = model_data['lasso']
selected_cpgs = model_data['selected_cpgs']   # 108 clock CpGs
cpg_filtered  = model_data['cpg_filtered']    # 50K CpGs used in training

# Extract the non-zero coefficients and intercept
sel_mask    = lasso.coef_ != 0
sel_coefs   = lasso.coef_[sel_mask]           # shape: (108,)
intercept   = float(lasso.intercept_)

print(f"  Clock CpGs (non-zero LASSO coefs): {len(selected_cpgs)}")
print(f"  Intercept: {intercept:.4f}")
print(f"  Training CV MAE:  {model_data['mae_cv']:.2f} years")
print(f"  Training CV corr: {model_data['corr_cv']:.4f}")

# ─── 2. PARSE METADATA ──────────────────────────────────────────────────────
# Series matrix metadata format (different from Stage 1):
#   !Sample_title         → "X1 genomic DNA from whole blood" (col name = "X1")
#   !Sample_geo_accession → GSM IDs
#   !Sample_characteristics_ch1 → "gender: Male" / "age: 72" / "tissue: ..."
# Three samples have age = NA — these are dropped later.

print("\n" + "=" * 60)
print("STEP 2: Parsing metadata from GSE87571 series matrix")
print("=" * 60)

sample_ids = []
titles     = []
ages       = []
genders    = []

with gzip.open('GSE87571_series_matrix.txt.gz', 'rt') as f:
    for line in f:
        line = line.rstrip('\n')

        if line.startswith('!Sample_title'):
            parts  = line.split('\t')[1:]
            titles = [p.strip('"') for p in parts]

        elif line.startswith('!Sample_geo_accession'):
            parts      = line.split('\t')[1:]
            sample_ids = [p.strip('"') for p in parts]

        elif line.startswith('!Sample_characteristics_ch1'):
            parts = line.split('\t')[1:]
            vals  = [p.strip('"') for p in parts]
            if vals and vals[0].startswith('age:'):
                # Handle "age: NA" entries
                ages = [
                    float(v.split(': ')[1]) if v.split(': ')[1] != 'NA' else float('nan')
                    for v in vals
                ]
            elif vals and vals[0].startswith('gender:'):
                genders = [v.split(': ')[1].strip() for v in vals]

        elif line.startswith('!series_matrix_table_begin'):
            break

# Build metadata DataFrame. Index = GSM sample ID.
metadata = pd.DataFrame(
    {'col_name': [t.split()[0] for t in titles],   # "X1", "X2", ...
     'age':      ages,
     'gender':   genders},
    index=sample_ids
)
metadata.index.name = 'sample_id'

# Drop samples with unknown age (3 samples)
n_before = len(metadata)
metadata = metadata.dropna(subset=['age'])
n_dropped = n_before - len(metadata)

# Build col_name → GSM mapping for renaming beta matrix columns
col_to_gsm = {row['col_name']: gsm for gsm, row in metadata.iterrows()}

print(f"  Total samples:   {n_before}")
print(f"  Dropped (NA age): {n_dropped}")
print(f"  Usable samples:  {len(metadata)}")
print(f"  Age range:       {metadata['age'].min():.0f} – {metadata['age'].max():.0f} years")
print(f"  Genders:\n{metadata['gender'].value_counts().to_string()}")

# ─── 3. LOAD BETA MATRIX (2 FILES) ──────────────────────────────────────────
# Each file contains:
#   - Beta value columns: X1, X2, X3 … (one per sample)
#   - Detection p-value columns: X1.1, X2.1, X3.1 … (QC metric, not needed)
# We keep only the beta columns and load with a tqdm progress bar.
# After loading, we rename X{n} → GSM ID using the title mapping above.

print("\n" + "=" * 60)
print("STEP 3: Loading beta matrix files (may take 10–15 min total)")
print("=" * 60)

N_CPGS     = 476_366   # from Illumina 450K array used in GSE87571
CHUNK_SIZE = 5_000

def load_beta_file(filepath, beta_cols_to_keep):
    """Load one beta matrix file, keeping only specified columns."""
    chunks = []
    fname = filepath.split('/')[-1]
    with tqdm(total=N_CPGS, desc=f'  {fname}', unit=' rows', ncols=72) as pbar:
        for chunk in pd.read_csv(
            filepath,
            sep='\t',
            index_col=0,
            compression='gzip',
            usecols=['ID_REF'] + beta_cols_to_keep,
            low_memory=False,
            chunksize=CHUNK_SIZE
        ):
            chunks.append(chunk)
            pbar.update(len(chunk))
    return pd.concat(chunks)

# Determine which beta columns to keep from each file (exclude .1 p-value columns)
with gzip.open('GSE87571_matrix1of2.txt.gz', 'rt') as f:
    h1 = f.readline().rstrip().split('\t')
with gzip.open('GSE87571_matrix2of2.txt.gz', 'rt') as f:
    h2 = f.readline().rstrip().split('\t')

beta_cols_f1 = [c for c in h1[1:] if not c.endswith('.1')]
beta_cols_f2 = [c for c in h2[1:] if not c.endswith('.1')]

beta1 = load_beta_file('GSE87571_matrix1of2.txt.gz', beta_cols_f1)
beta2 = load_beta_file('GSE87571_matrix2of2.txt.gz', beta_cols_f2)

# Combine the two files side-by-side (same CpG rows, different sample columns)
beta = pd.concat([beta1, beta2], axis=1)
del beta1, beta2

print(f"  Combined shape: {beta.shape[0]:,} CpG sites × {beta.shape[1]:,} samples")

# Rename columns from X{n} to GSM IDs; drop any columns not in our metadata
beta.columns = [col_to_gsm.get(c, c) for c in beta.columns]
beta = beta[[c for c in beta.columns if c in metadata.index]]

print(f"  After renaming to GSM IDs: {beta.shape[1]:,} samples retained")

# ─── 4. ALIGN SAMPLES ───────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4: Aligning samples between beta matrix and metadata")
print("=" * 60)

common   = [s for s in metadata.index if s in beta.columns]
beta     = beta[common]
metadata = metadata.loc[common]

print(f"  Aligned samples: {len(common)}")

# ─── 5. EXTRACT CLOCK CpG SITES ─────────────────────────────────────────────
# The 108 clock CpGs (selected by LASSO in Stage 1) are what we need.
# Most of the ~473K CpGs in the beta matrix are irrelevant for prediction.
# We compute: predicted_age = intercept + sum(coef_i × beta_i) over clock CpGs.
#
# A small number of clock CpGs may be absent from this dataset (probe design
# differences between array batches). We report any missing ones.

print("\n" + "=" * 60)
print("STEP 5: Extracting the 108 clock CpG sites from validation data")
print("=" * 60)

available_cpgs   = [cpg for cpg in selected_cpgs if cpg in beta.index]
missing_cpgs     = [cpg for cpg in selected_cpgs if cpg not in beta.index]

print(f"  Clock CpGs present in validation set: {len(available_cpgs)} / {len(selected_cpgs)}")
if missing_cpgs:
    print(f"  Missing clock CpGs: {missing_cpgs}")

# Build prediction matrix: shape (n_samples, n_available_clock_cpgs)
X_val = beta.loc[available_cpgs].T.to_numpy(dtype=np.float64)   # (n_samples, n_cpgs)
y_val = metadata['age'].to_numpy(dtype=np.float64)

# Get matching coefficients in same order as available_cpgs
cpg_to_coef    = dict(zip(selected_cpgs, sel_coefs))
avail_coefs    = np.array([cpg_to_coef[cpg] for cpg in available_cpgs])

print(f"  X_val shape: {X_val.shape}")
print(f"  y_val shape: {y_val.shape}")

# ─── 6. HANDLE MISSING VALUES ───────────────────────────────────────────────
# Some probes may be NA in individual samples. Impute with the column mean
# (mean beta value for that CpG across all validation samples).

print("\n" + "=" * 60)
print("STEP 6: Handling missing values in clock CpG sites")
print("=" * 60)

n_na = np.isnan(X_val).sum()
if n_na > 0:
    col_means = np.nanmean(X_val, axis=0)
    nan_mask  = np.isnan(X_val)
    X_val[nan_mask] = np.take(col_means, np.where(nan_mask)[1])
    print(f"  Imputed {n_na:,} missing values with CpG column means")
else:
    print(f"  No missing values in clock CpG sites")

# ─── 7. PREDICT BIOLOGICAL AGE ──────────────────────────────────────────────
# Predicted age = intercept + dot(beta_values, lasso_coefficients)
# This is equivalent to lasso.predict() but only requires the 108 clock CpGs.

print("\n" + "=" * 60)
print("STEP 7: Predicting biological age")
print("=" * 60)

y_pred = intercept + X_val @ avail_coefs   # shape: (n_samples,)

print(f"  Predicted age range: {y_pred.min():.1f} – {y_pred.max():.1f} years")
print(f"  True age range:      {y_val.min():.1f} – {y_val.max():.1f} years")

# ─── 8. EVALUATE ────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("STEP 8: Evaluating validation performance")
print("=" * 60)

mae  = mean_absolute_error(y_val, y_pred)
corr = np.corrcoef(y_val, y_pred)[0, 1]
bias = np.mean(y_pred - y_val)   # systematic over/under prediction

print(f"  MAE:         {mae:.2f} years")
print(f"  Correlation: {corr:.4f}")
print(f"  Mean bias:   {bias:+.2f} years  ({'over' if bias > 0 else 'under'}-predicting on average)")
print()
print(f"  Stage 1 training CV MAE:  {model_data['mae_cv']:.2f} years")
print(f"  Stage 2 validation MAE:   {mae:.2f} years")
print(f"  Hannum original target:   ~3.9 years")

# ─── 9. SAVE OUTPUTS ────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("STEP 9: Saving outputs")
print("=" * 60)

results_df = pd.DataFrame({
    'sample_id':        common,
    'chronological_age': y_val,
    'predicted_age':     y_pred,
    'age_acceleration':  y_pred - y_val,
    'gender':            metadata['gender'].values
})
results_df.to_csv('stage2_predictions.csv', index=False)

np.save('stage2_predictions.npy', np.column_stack([y_val, y_pred]))

print("  stage2_predictions.csv  — per-sample true age, predicted age, age acceleration")
print("  stage2_predictions.npy  — [true_age, predicted_age] array")

# ─── 10. PLOT ───────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("STEP 10: Plotting validation results")
print("=" * 60)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# — Left: predicted vs chronological age —
ax = axes[0]
ax.scatter(y_val, y_pred, alpha=0.4, s=16, color='darkorange', edgecolors='none')
lo = min(float(y_val.min()), float(y_pred.min())) - 3
hi = max(float(y_val.max()), float(y_pred.max())) + 3
ax.plot([lo, hi], [lo, hi], 'r--', linewidth=1.5, label='Perfect prediction')
ax.set_xlim(lo, hi)
ax.set_ylim(lo, hi)
ax.set_xlabel('Chronological Age (years)', fontsize=11)
ax.set_ylabel('Predicted Biological Age (years)', fontsize=11)
ax.set_title(
    f'Validation — GSE87571\nMAE = {mae:.2f} yr  |  r = {corr:.3f}',
    fontsize=11
)
ax.legend(fontsize=9)

# — Right: residual histogram (predicted − true) —
ax = axes[1]
residuals = y_pred - y_val
ax.hist(residuals, bins=40, color='steelblue', edgecolor='white', linewidth=0.4)
ax.axvline(0,     color='red',    linestyle='--', linewidth=1.5, label='Zero error')
ax.axvline(bias,  color='orange', linestyle='-',  linewidth=1.5, label=f'Mean bias = {bias:+.2f} yr')
ax.set_xlabel('Predicted Age − Chronological Age (years)', fontsize=11)
ax.set_ylabel('Number of samples', fontsize=11)
ax.set_title('Prediction Residuals', fontsize=11)
ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig('stage2_validation_plots.png', dpi=150)
print("  stage2_validation_plots.png")

print("\n" + "=" * 60)
print("STAGE 2 COMPLETE")
print("=" * 60)
print(f"  Validated on {len(common)} samples (GSE87571)")
print(f"  MAE  = {mae:.2f} years  |  r = {corr:.3f}  |  bias = {bias:+.2f} years")
print(f"  Ready for Stage 3 (age acceleration in GSE42861 RA cohort)")
