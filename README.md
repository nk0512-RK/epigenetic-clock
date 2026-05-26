# Epigenetic Clock Model

An independent research project that trains a DNA methylation-based epigenetic clock using LASSO regression, validates it on an independent cohort, and applies it to investigate biological aging in rheumatoid arthritis.

## What it does

DNA methylation patterns at specific CpG sites in the genome change predictably with age. This project:

1. **Trains** a LASSO regression model on 656 healthy blood samples (GSE40279) to predict chronological age from ~473,000 CpG methylation beta values — selecting 108 "clock CpGs" as predictors
2. **Validates** the model on 729 independent healthy samples (GSE87571), achieving r = 0.972 between predicted and true age
3. **Applies** the clock to 689 samples from a rheumatoid arthritis cohort (GSE42861) to test whether RA patients show accelerated biological aging

## Results summary

| Stage | Dataset | n | Key result |
|-------|---------|---|------------|
| Training | GSE40279 (Hannum) | 656 | 108 clock CpGs, CV MAE = 5.22 yr, r = 0.893 |
| Validation | GSE87571 | 729 | MAE = 6.08 yr, **r = 0.972** |
| Application | GSE42861 (RA vs Control) | 689 | No significant age acceleration difference (p = 0.80); sex effect significant (p < 0.001) |

See [RESULTS.md](RESULTS.md) for the full written results.

## Key finding

The dominant clock CpG — **cg16867657** in the *ELOVL2* gene - carries the largest positive coefficient (β = +52.6), consistent with it being the single most age-correlated CpG site in the human genome. No significant epigenetic age acceleration was detected in RA patients using the Hannum-style clock, motivating future analysis with mortality-trained clocks (PhenoAge, GrimAge).

## Project structure

```
├── stage1_training.py          # Train LASSO clock on GSE40279
├── stage2_validation.py        # Validate on GSE87571
├── stage3_application.py       # Age acceleration analysis on GSE42861
├── stage3_heatmap.py           # Clock CpG methylation heatmap
│
├── stage1_selected_cpgs.csv    # 108 LASSO-selected clock CpGs + coefficients
├── stage1_predicted_vs_actual.png
├── stage2_validation_plots.png
├── stage3_age_acceleration_plots.png
├── stage3_heatmap.png
│
├── RESULTS.md                  # Full written results
└── README.md
```

## Data

All datasets are from NCBI GEO and must be downloaded separately (files are too large for GitHub):

| File | GEO | Description |
|------|-----|-------------|
| `GSE40279_series_matrix.txt.gz` | [GSE40279](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE40279) | Training: metadata + beta matrix |
| `GSE87571_series_matrix.txt.gz` | [GSE87571](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE87571) | Validation: metadata |
| `GSE87571_matrix1of2.txt.gz` | [GSE87571](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE87571) | Validation: beta matrix (part 1) |
| `GSE87571_matrix2of2.txt.gz` | [GSE87571](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE87571) | Validation: beta matrix (part 2) |
| `GSE42861_series_matrix.txt.gz` | [GSE42861](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE42861) | RA cohort: metadata + beta matrix |

Place all files in the project root directory before running.

## How to run

```bash
# Install dependencies
pip install numpy pandas scikit-learn matplotlib scipy statsmodels tqdm

# Run in order
python3 stage1_training.py       # ~30–45 min
python3 stage2_validation.py     # ~20 min
python3 stage3_application.py    # ~15 min
python3 stage3_heatmap.py        # ~5 min
```

Stage 2 and 3 depend on `stage1_model.pkl` produced by Stage 1.

## Dependencies

- Python 3.9+
- numpy, pandas, scikit-learn, matplotlib
- scipy, statsmodels, tqdm

## References

1. Hannum G, et al. (2013). Genome-wide methylation profiles reveal quantitative views of human aging rates. *Molecular Cell*, 49(2), 359–367.
2. Johansson Å, et al. (2013). Continuous aging of the human DNA methylome throughout the human lifespan. *PLOS ONE*.
3. Liu Y, et al. (2013). Epigenome-wide association data implicate DNA methylation as an intermediary of genetic risk in rheumatoid arthritis. *Nature Biotechnology*, 31(2), 142–147.
