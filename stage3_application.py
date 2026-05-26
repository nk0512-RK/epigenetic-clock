# stage3_application.py
# Epigenetic Clock — Stage 3: Age Acceleration in Rheumatoid Arthritis (GSE42861)
#
# Scientific question:
#   Do rheumatoid arthritis (RA) patients show significantly higher epigenetic
#   age acceleration than healthy controls, after controlling for sex?
#
#   Age acceleration = predicted biological age − chronological age
#   Positive value → biologically older than expected (accelerated aging)
#   Negative value → biologically younger than expected (decelerated aging)
#
# Pipeline:
#   1. Load Stage 1 model (LASSO clock)
#   2. Parse series matrix metadata  → age, gender, disease status per sample
#   3. Load beta matrix              → from series matrix data table (GSM IDs)
#   4. Align + extract clock CpGs
#   5. Predict biological age
#   6. Compute age acceleration
#   7. t-test                        → RA vs control, unadjusted
#   8. Sex-controlled regression     → OLS: age_acceleration ~ disease + sex
#   9. Plots                         → violin + scatter + group summary

import gzip
import pickle
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from sklearn.metrics import mean_absolute_error
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

# ─── 1. LOAD STAGE 1 MODEL ──────────────────────────────────────────────────

print("=" * 60)
print("STEP 1: Loading Stage 1 trained model")
print("=" * 60)

with open('stage1_model.pkl', 'rb') as f:
    model_data = pickle.load(f)

lasso         = model_data['lasso']
selected_cpgs = model_data['selected_cpgs']   # 108 clock CpGs

sel_mask  = lasso.coef_ != 0
sel_coefs = lasso.coef_[sel_mask]
intercept = float(lasso.intercept_)

print(f"  Clock CpGs: {len(selected_cpgs)}")
print(f"  Intercept:  {intercept:.4f}")

# ─── 2. PARSE METADATA ──────────────────────────────────────────────────────
# Metadata rows of interest:
#   !Sample_characteristics_ch1 → "disease state: rheumatoid arthritis" / "Normal"
#   !Sample_characteristics_ch1 → "age: 67"
#   !Sample_characteristics_ch1 → "gender: f" / "gender: m"
# Data table starts at line 70 (same structure as Stage 1 series matrix).

print("\n" + "=" * 60)
print("STEP 2: Parsing metadata from GSE42861 series matrix")
print("=" * 60)

sample_ids      = []
ages            = []
genders         = []
disease_states  = []
data_start_line = None

with gzip.open('GSE42861_series_matrix.txt.gz', 'rt') as f:
    for i, line in enumerate(f):
        line = line.rstrip('\n')

        if line.startswith('!Sample_geo_accession'):
            parts      = line.split('\t')[1:]
            sample_ids = [p.strip('"') for p in parts]

        elif line.startswith('!Sample_characteristics_ch1'):
            parts = line.split('\t')[1:]
            vals  = [p.strip('"') for p in parts]
            if vals and vals[0].startswith('disease state:'):
                disease_states = [v.split(': ', 1)[1].strip() for v in vals]
            elif vals and vals[0].startswith('age:'):
                ages = [
                    float(v.split(': ')[1]) if v.split(': ')[1] != 'NA' else float('nan')
                    for v in vals
                ]
            elif vals and vals[0].startswith('gender:'):
                genders = [v.split(': ', 1)[1].strip().upper() for v in vals]

        elif line.startswith('!series_matrix_table_begin'):
            data_start_line = i + 1
            break

metadata = pd.DataFrame({
    'age':     ages,
    'gender':  genders,
    'disease': disease_states
}, index=sample_ids)
metadata.index.name = 'sample_id'

# Drop samples with NA age
n_before = len(metadata)
metadata = metadata.dropna(subset=['age'])

# Create binary group label for statistics
metadata['group'] = metadata['disease'].apply(
    lambda d: 'RA' if 'rheumatoid' in d.lower() else 'Control'
)

print(f"  Total samples:    {n_before}")
print(f"  After NA drop:    {len(metadata)}")
print(f"  Disease groups:\n{metadata['group'].value_counts().to_string()}")
print(f"  Genders:\n{metadata['gender'].value_counts().to_string()}")
print(f"  Age range:        {metadata['age'].min():.0f} – {metadata['age'].max():.0f} years")
print(f"  Data table starts at line: {data_start_line}")

# ─── 3. LOAD BETA MATRIX ────────────────────────────────────────────────────
# Series matrix data table: same format as Stage 1.
# Columns are GSM IDs (quoted). 485,577 CpG rows.
# We use chunked reading with tqdm for a live progress bar.

print("\n" + "=" * 60)
print("STEP 3: Loading beta matrix from series matrix (may take 5–10 min)")
print("=" * 60)

N_CPGS     = 485_577
CHUNK_SIZE = 5_000

chunks = []
with tqdm(total=N_CPGS, desc='  Reading', unit=' rows', ncols=72) as pbar:
    for chunk in pd.read_csv(
        'GSE42861_series_matrix.txt.gz',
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

beta.index   = beta.index.str.strip('"')
beta.columns = beta.columns.str.strip('"')

if '!series_matrix_table_end' in beta.index:
    beta = beta.drop(index='!series_matrix_table_end')

print(f"  Shape: {beta.shape[0]:,} CpG sites × {beta.shape[1]:,} samples")

# ─── 4. ALIGN SAMPLES ───────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("STEP 4: Aligning samples")
print("=" * 60)

common   = [s for s in sample_ids if s in beta.columns and s in metadata.index]
beta     = beta[common]
metadata = metadata.loc[common]

print(f"  Aligned: {len(common)} samples")
print(f"  RA:      {(metadata['group']=='RA').sum()}")
print(f"  Control: {(metadata['group']=='Control').sum()}")

# ─── 5. EXTRACT CLOCK CpG SITES ─────────────────────────────────────────────

print("\n" + "=" * 60)
print("STEP 5: Extracting clock CpG sites")
print("=" * 60)

available_cpgs = [cpg for cpg in selected_cpgs if cpg in beta.index]
missing_cpgs   = [cpg for cpg in selected_cpgs if cpg not in beta.index]

print(f"  Clock CpGs found: {len(available_cpgs)} / {len(selected_cpgs)}")
if missing_cpgs:
    print(f"  Missing: {missing_cpgs}")

X_app = beta.loc[available_cpgs].T.to_numpy(dtype=np.float64)
y_chr = metadata['age'].to_numpy(dtype=np.float64)

# ─── 6. IMPUTE MISSING VALUES ───────────────────────────────────────────────

print("\n" + "=" * 60)
print("STEP 6: Imputing missing CpG values")
print("=" * 60)

n_na = np.isnan(X_app).sum()
if n_na > 0:
    col_means = np.nanmean(X_app, axis=0)
    nan_mask  = np.isnan(X_app)
    X_app[nan_mask] = np.take(col_means, np.where(nan_mask)[1])
    print(f"  Imputed {n_na:,} missing values with column means")
else:
    print(f"  No missing values")

# ─── 7. PREDICT BIOLOGICAL AGE + AGE ACCELERATION ───────────────────────────

print("\n" + "=" * 60)
print("STEP 7: Predicting biological age and computing age acceleration")
print("=" * 60)

cpg_to_coef  = dict(zip(selected_cpgs, sel_coefs))
avail_coefs  = np.array([cpg_to_coef[cpg] for cpg in available_cpgs])

y_bio = intercept + X_app @ avail_coefs      # predicted biological age
accel = y_bio - y_chr                         # age acceleration

metadata = metadata.copy()
metadata['predicted_age']    = y_bio
metadata['age_acceleration'] = accel

ra_accel      = accel[metadata['group'].values == 'RA']
ctrl_accel    = accel[metadata['group'].values == 'Control']

print(f"  RA group    — mean age accel: {ra_accel.mean():+.2f} ± {ra_accel.std():.2f} years")
print(f"  Control     — mean age accel: {ctrl_accel.mean():+.2f} ± {ctrl_accel.std():.2f} years")
print(f"  Difference  — RA minus Control: {ra_accel.mean() - ctrl_accel.mean():+.2f} years")

# ─── 8. STATISTICAL TESTS ───────────────────────────────────────────────────
# Test 1: Independent t-test (unadjusted)
#   H0: mean age acceleration is the same in RA and Control groups
# Test 2: OLS regression controlling for sex
#   Model: age_acceleration ~ C(group) + C(gender)
#   This isolates the disease effect after removing the sex contribution.

print("\n" + "=" * 60)
print("STEP 8: Statistical testing")
print("=" * 60)

# — Test 1: Welch t-test (does not assume equal variances) —
t_stat, p_val = stats.ttest_ind(ra_accel, ctrl_accel, equal_var=False)
cohens_d      = (ra_accel.mean() - ctrl_accel.mean()) / np.sqrt(
    (ra_accel.std()**2 + ctrl_accel.std()**2) / 2
)

print("\n  [Test 1] Welch t-test — RA vs Control age acceleration")
print(f"  t-statistic: {t_stat:.4f}")
print(f"  p-value:     {p_val:.4e}")
print(f"  Cohen's d:   {cohens_d:.4f}  ({'small' if abs(cohens_d)<0.5 else 'medium' if abs(cohens_d)<0.8 else 'large'} effect size)")
if p_val < 0.05:
    print(f"  → SIGNIFICANT at α=0.05: RA patients show greater age acceleration")
else:
    print(f"  → Not significant at α=0.05")

# — Test 2: OLS regression controlling for sex —
ols_df  = metadata[['age_acceleration', 'group', 'gender']].copy()
formula = 'age_acceleration ~ C(group, Treatment(reference="Control")) + C(gender)'
model   = smf.ols(formula, data=ols_df).fit()

print("\n  [Test 2] OLS regression: age_acceleration ~ disease_group + sex")
print(model.summary().tables[1])

ra_coef  = model.params.get(
    'C(group, Treatment(reference="Control"))[T.RA]', float('nan')
)
ra_pval  = model.pvalues.get(
    'C(group, Treatment(reference="Control"))[T.RA]', float('nan')
)
print(f"\n  RA coefficient (sex-adjusted age accel difference): {ra_coef:+.4f} years")
print(f"  RA p-value (sex-adjusted):                         {ra_pval:.4e}")
print(f"  Model R²:                                          {model.rsquared:.4f}")

# ─── 9. SAVE RESULTS ────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("STEP 9: Saving results")
print("=" * 60)

metadata.to_csv('stage3_age_acceleration.csv')
print("  stage3_age_acceleration.csv  — per-sample predictions and age acceleration")

# ─── 10. PLOTS ──────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("STEP 10: Plotting")
print("=" * 60)

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

RA_COLOR   = '#e05252'
CTRL_COLOR = '#5285e0'

# — Plot 1: Violin plot of age acceleration by group —
ax = axes[0]
ra_data   = metadata.loc[metadata['group'] == 'RA',      'age_acceleration'].values
ctrl_data = metadata.loc[metadata['group'] == 'Control', 'age_acceleration'].values

parts = ax.violinplot([ctrl_data, ra_data], positions=[0, 1], showmedians=True,
                       showextrema=True)
for i, pc in enumerate(parts['bodies']):
    pc.set_facecolor(CTRL_COLOR if i == 0 else RA_COLOR)
    pc.set_alpha(0.7)
parts['cmedians'].set_color('black')
parts['cmedians'].set_linewidth(2)

ax.axhline(0, color='gray', linestyle='--', linewidth=1, alpha=0.7)
ax.set_xticks([0, 1])
ax.set_xticklabels([f'Control\n(n={len(ctrl_data)})', f'RA\n(n={len(ra_data)})'], fontsize=11)
ax.set_ylabel('Age Acceleration (years)', fontsize=11)
ax.set_title(
    f'Epigenetic Age Acceleration\nt = {t_stat:.2f},  p = {p_val:.3e}',
    fontsize=11
)
ax.text(0.97, 0.97, f"Cohen's d = {cohens_d:.2f}", transform=ax.transAxes,
        ha='right', va='top', fontsize=9, color='dimgray')

# — Plot 2: Scatter predicted vs chronological, colored by group —
ax = axes[1]
for grp, color, label in [('Control', CTRL_COLOR, 'Control'), ('RA', RA_COLOR, 'RA')]:
    mask = metadata['group'].values == grp
    ax.scatter(y_chr[mask], y_bio[mask], alpha=0.35, s=14, color=color,
               edgecolors='none', label=label)
lo = min(float(y_chr.min()), float(y_bio.min())) - 3
hi = max(float(y_chr.max()), float(y_bio.max())) + 3
ax.plot([lo, hi], [lo, hi], 'k--', linewidth=1.2, label='Perfect prediction')
ax.set_xlim(lo, hi)
ax.set_ylim(lo, hi)
ax.set_xlabel('Chronological Age (years)', fontsize=11)
ax.set_ylabel('Predicted Biological Age (years)', fontsize=11)
ax.set_title('Predicted vs Chronological Age\nColoured by Disease Group', fontsize=11)
ax.legend(fontsize=9)

# — Plot 3: Box plot of age acceleration split by group AND sex —
ax = axes[2]
groups  = ['Control', 'RA']
genders = ['F', 'M']
positions = [0, 0.4, 1.0, 1.4]
colors    = [CTRL_COLOR, CTRL_COLOR, RA_COLOR, RA_COLOR]
hatches   = ['', '////', '', '////']
labels    = ['Control F', 'Control M', 'RA F', 'RA M']

box_data = [
    metadata.loc[(metadata['group'] == g) & (metadata['gender'] == s),
                 'age_acceleration'].values
    for g in groups for s in genders
]

bp = ax.boxplot(box_data, positions=positions, widths=0.32, patch_artist=True,
                medianprops=dict(color='black', linewidth=2))
for patch, color, hatch in zip(bp['boxes'], colors, hatches):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
    patch.set_hatch(hatch)

ax.axhline(0, color='gray', linestyle='--', linewidth=1, alpha=0.7)
ax.set_xticks(positions)
ax.set_xticklabels(labels, fontsize=9, rotation=15)
ax.set_ylabel('Age Acceleration (years)', fontsize=11)
ax.set_title('Age Acceleration by Group & Sex\n(sex-adjusted p = {:.3e})'.format(ra_pval),
             fontsize=11)

plt.tight_layout()
plt.savefig('stage3_age_acceleration_plots.png', dpi=150)
print("  stage3_age_acceleration_plots.png")

print("\n" + "=" * 60)
print("STAGE 3 COMPLETE — FULL PIPELINE DONE")
print("=" * 60)
print(f"  RA patients:        {len(ra_data)} samples")
print(f"  Healthy controls:   {len(ctrl_data)} samples")
print(f"  RA mean accel:      {ra_accel.mean():+.2f} years")
print(f"  Control mean accel: {ctrl_accel.mean():+.2f} years")
print(f"  t-test p-value:     {p_val:.4e}")
print(f"  Sex-adjusted p:     {ra_pval:.4e}")
