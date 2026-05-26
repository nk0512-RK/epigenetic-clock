# stage3_heatmap.py
# Heatmap of the 108 clock CpG sites across all RA and Control samples.
#
# Layout (top → bottom):
#   Row 1 — Group colour strip     (blue = Control, red = RA)
#   Row 2 — Age gradient bar       (light → dark by chronological age)
#   Row 3 — Age acceleration bar   (white = 0, orange = older, purple = younger)
#   Main  — 108 CpG × 689 samples  (blue = unmethylated, red = methylated)
#   Right — Coefficient bar        (shows each CpG's LASSO weight)
#
# Columns sorted: Control (youngest → oldest) | RA (youngest → oldest)
# Rows sorted: LASSO coefficient, positive → negative

import gzip
import pickle
import warnings
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm
from matplotlib.gridspec import GridSpec

warnings.filterwarnings('ignore')

# ─── 1. LOAD MODEL AND STAGE 3 RESULTS ──────────────────────────────────────

print("Loading model and Stage 3 results...")

with open('stage1_model.pkl', 'rb') as f:
    model_data = pickle.load(f)

selected_cpgs = model_data['selected_cpgs']
sel_coefs     = model_data['lasso'].coef_[model_data['lasso'].coef_ != 0]
cpg_to_coef   = dict(zip(selected_cpgs, sel_coefs))

meta = pd.read_csv('stage3_age_acceleration.csv', index_col=0)
print(f"  {len(meta)} samples | RA: {(meta['group']=='RA').sum()} | Control: {(meta['group']=='Control').sum()}")

# ─── 2. RE-READ ONLY THE 108 CLOCK CpG ROWS ─────────────────────────────────
# Scan the matrix in chunks; keep only rows whose index is in selected_cpgs.
# This avoids loading the full 485K × 689 matrix into memory.

print("\nScanning beta matrix for 108 clock CpG rows (2–4 min)...")

needed        = set(selected_cpgs)
found_chunks  = []
N_CPGS        = 485_577
CHUNK_SIZE    = 5_000
data_start    = 70        # line where the data table begins (verified in Stage 3)

with tqdm(total=N_CPGS, desc='  Scanning', unit=' rows', ncols=72) as pbar:
    for chunk in pd.read_csv(
        'GSE42861_series_matrix.txt.gz',
        sep='\t',
        index_col=0,
        skiprows=data_start,
        compression='gzip',
        low_memory=False,
        chunksize=CHUNK_SIZE
    ):
        chunk.index = chunk.index.str.strip('"')
        chunk.columns = chunk.columns.str.strip('"')
        hit = chunk[chunk.index.isin(needed)]
        if len(hit):
            found_chunks.append(hit)
        pbar.update(len(chunk))
        if sum(len(c) for c in found_chunks) >= len(needed):
            break   # all clock CpGs found — no need to read further

clock_beta = pd.concat(found_chunks)   # shape: (108, 689)
# Keep only samples that appear in Stage 3 metadata
clock_beta = clock_beta[[c for c in clock_beta.columns if c in meta.index]]

print(f"  Clock beta matrix: {clock_beta.shape[0]} CpGs × {clock_beta.shape[1]} samples")

# ─── 3. SORT SAMPLES AND CpG ROWS ───────────────────────────────────────────

print("\nSorting samples and CpG sites...")

# Sort columns: Control (by age asc) then RA (by age asc)
ctrl_order = meta[meta['group'] == 'Control'].sort_values('age').index.tolist()
ra_order   = meta[meta['group'] == 'RA'].sort_values('age').index.tolist()
col_order  = ctrl_order + ra_order

clock_beta = clock_beta[col_order]
meta_sorted = meta.loc[col_order]

# Sort rows: by LASSO coefficient, positive → negative
cpg_order   = sorted(selected_cpgs, key=lambda c: cpg_to_coef.get(c, 0), reverse=True)
cpg_order   = [c for c in cpg_order if c in clock_beta.index]
clock_beta  = clock_beta.loc[cpg_order]
coef_values = np.array([cpg_to_coef[c] for c in cpg_order])

# Impute any remaining NaN with CpG row mean
row_means = clock_beta.mean(axis=1)
for cpg in clock_beta.index:
    mask = clock_beta.loc[cpg].isna()
    if mask.any():
        clock_beta.loc[cpg, mask] = row_means[cpg]

Z = clock_beta.values.astype(np.float64)   # (n_cpgs, n_samples)

print(f"  Matrix ready: {Z.shape[0]} CpGs × {Z.shape[1]} samples")

# ─── 4. BUILD COLOUR ARRAYS FOR ANNOTATION STRIPS ───────────────────────────

n_samples = len(col_order)
n_cpgs    = len(cpg_order)
n_ctrl    = len(ctrl_order)
n_ra      = len(ra_order)

# Group strip: Control = blue, RA = red
group_colours = np.array(
    [[0.32, 0.52, 0.88]] * n_ctrl +   # blue (Control)
    [[0.88, 0.32, 0.32]] * n_ra        # red  (RA)
)   # shape: (n_samples, 3)

# Age strip: white → dark grey
ages      = meta_sorted['age'].values
age_norm  = (ages - ages.min()) / (ages.max() - ages.min())
age_cmap  = cm.get_cmap('Greys')
age_colours = age_cmap(age_norm)[:, :3]   # drop alpha

# Age acceleration strip: purple (younger) → white → orange (older)
accel     = meta_sorted['age_acceleration'].values
accel_max = np.percentile(np.abs(accel), 95)
accel_norm = np.clip(accel / accel_max, -1, 1)   # −1 to +1
accel_cmap = cm.get_cmap('PuOr_r')
accel_colours = accel_cmap((accel_norm + 1) / 2)[:, :3]

# Coefficient bar (right side): negative = blue, positive = red
coef_max  = np.max(np.abs(coef_values))
coef_norm = coef_values / coef_max   # −1 to +1
coef_cmap = cm.get_cmap('RdBu_r')
coef_colours = coef_cmap((coef_norm + 1) / 2)   # RGBA

# ─── 5. DRAW THE FIGURE ─────────────────────────────────────────────────────

print("\nDrawing heatmap...")

fig = plt.figure(figsize=(18, 11))

# GridSpec: 4 rows (3 strips + main), 2 cols (main + coefficient bar)
# Heights: 3 annotation strips (small) + main heatmap (large)
gs = GridSpec(
    4, 2,
    figure=fig,
    height_ratios=[0.025, 0.025, 0.025, 1],
    width_ratios=[1, 0.025],
    hspace=0.03,
    wspace=0.02
)

ax_group = fig.add_subplot(gs[0, 0])
ax_age   = fig.add_subplot(gs[1, 0])
ax_accel = fig.add_subplot(gs[2, 0])
ax_main  = fig.add_subplot(gs[3, 0])
ax_coef  = fig.add_subplot(gs[3, 1])

# — Group strip —
ax_group.imshow(group_colours[np.newaxis, :, :], aspect='auto', interpolation='none')
ax_group.set_yticks([])
ax_group.set_xticks([])
ax_group.set_ylabel('Group', fontsize=7, rotation=0, labelpad=38, va='center')
# Add text labels
ax_group.text(n_ctrl / 2, 0, 'Control', ha='center', va='center',
              fontsize=8, fontweight='bold', color='white')
ax_group.text(n_ctrl + n_ra / 2, 0, 'RA', ha='center', va='center',
              fontsize=8, fontweight='bold', color='white')
ax_group.axvline(n_ctrl - 0.5, color='white', linewidth=1.5)

# — Age strip —
ax_age.imshow(age_colours[np.newaxis, :, :], aspect='auto', interpolation='none')
ax_age.set_yticks([])
ax_age.set_xticks([])
ax_age.set_ylabel('Age', fontsize=7, rotation=0, labelpad=38, va='center')
ax_age.axvline(n_ctrl - 0.5, color='white', linewidth=1.5)

# — Age acceleration strip —
ax_accel.imshow(accel_colours[np.newaxis, :, :], aspect='auto', interpolation='none')
ax_accel.set_yticks([])
ax_accel.set_xticks([])
ax_accel.set_ylabel('Age accel.', fontsize=7, rotation=0, labelpad=38, va='center')
ax_accel.axvline(n_ctrl - 0.5, color='white', linewidth=1.5)

# — Main heatmap —
im = ax_main.imshow(Z, aspect='auto', cmap='RdBu_r',
                    vmin=0, vmax=1, interpolation='none')
ax_main.axvline(n_ctrl - 0.5, color='white', linewidth=1.5)
ax_main.set_xlabel(
    f'Samples  (n={n_ctrl} Control | n={n_ra} RA,  sorted by age within group)',
    fontsize=9
)
ax_main.set_ylabel('Clock CpG sites  (positive coef → negative)', fontsize=9)
ax_main.set_xticks([])
ax_main.set_yticks(range(n_cpgs))
ax_main.set_yticklabels(cpg_order, fontsize=4.5)

# Colourbar for main heatmap
cbar = fig.colorbar(im, ax=ax_main, orientation='vertical',
                    fraction=0.012, pad=0.08, shrink=0.8)
cbar.set_label('Beta value\n(methylation)', fontsize=8)
cbar.set_ticks([0, 0.25, 0.5, 0.75, 1])

# — Coefficient bar (right side) —
ax_coef.imshow(coef_colours[:, np.newaxis, :], aspect='auto', interpolation='none')
ax_coef.set_xticks([])
ax_coef.set_yticks([])
ax_coef.set_xlabel('Coef.', fontsize=7, labelpad=4)

# — Title —
fig.suptitle(
    'Epigenetic Clock CpG Methylation — GSE42861 (Rheumatoid Arthritis vs Control)\n'
    '108 LASSO-selected clock CpG sites | sorted by coefficient (top = most age-accelerating)',
    fontsize=11, y=0.995
)

plt.savefig('stage3_heatmap.png', dpi=180, bbox_inches='tight')
print("  Saved: stage3_heatmap.png")
print("\nDone.")
