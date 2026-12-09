# FeatureSeg

FeatureSeg segments feature-attribution profiles into contiguous regions with hidden
Markov models (HMMs). It takes an attribution matrix (rows = samples, columns =
ordered positions), fits **one HMM per gene jointly on all samples**, and decodes
each sample separately, so every sample gets its own regions in states that mean
the same thing across samples.

The attributions are Integrated Gradients scores of
gene-specific CNNs that predict expression from binned H3K27ac signal
(10,000 bins of 100 bp around each gene).

## Installation

```bash
git clone https://github.com/Shamimashrafiyan91/FeatureSeg.git
cd FeatureSeg
pip install .
```

Requires Python ≥ 3.9, numpy, pandas, scipy, scikit-learn and hmmlearn ≥ 0.3.
The used versions (Python 3.12.13) are listed in `requirements.txt`;
to install exactly these:

```bash
pip install -r requirements.txt
pip install .
```

## Input

One CSV file per gene, as written by the Integrated Gradients step:

| (index)        | 7-43538978-43539078 | 7-43539078-43539178 | … |
|----------------|--------------------:|--------------------:|---|
| IHECRE00001858 | 0.00012             | -0.00003            | … |

* first column: sample IDs
* other columns: bins named `chrom-start-end` (or `chrom:start-end`)
* values: signed attributions

The default file name is `<gene>_full_explainability_R.csv`; change it with `--pattern`.

## Quick start

Fit all 12 models (2/3/4 states × Gaussian/Laplace × two scalings) for one gene:

```bash
featureseg fit --input ENSG00000167286_full_explainability_R.csv --out results
```

Many genes from a folder, 16 genes in parallel:

```bash
featureseg fit --input-dir /path/to/ig_matrices --gene-list genes.txt --out results --n-workers 16
```

Only some models:

```bash
featureseg fit --input-dir ig/ --gene-list genes.txt --out results \
    --states 4 --emissions gaussian laplace --scalings zscore
```

Existing models are skipped, so an interrupted run can simply be restarted
(`--overwrite` refits them).

Consensus regions for a group of samples (e.g. one cell type) with a fitted model:

```bash
featureseg consensus --input ENSG00000167286_full_explainability_R.csv \
    --model-dir results/ENSG00000167286/laplace_zscore_4state \
    --samples tcell_samples.txt --out CD3D_Tcell_regions.bed
```

Model selection across genes (share of genes per best model, by BIC and AIC):

```bash
featureseg summarize --results results
```

## Example data

`Example_data/` contains a real example: the Integrated Gradients matrix of one gene
(ENSG00000170846, chr4) for 100 IHEC samples (10 from each of the 10 cell types with the
most samples), the binned H3K27ac signal of the same samples, and their cell types.

| File | Content |
|---|---|
| `ENSG00000170846_full_explainability_R.csv.gz` | IG matrix, 100 samples × 10,000 bins |
| `ENSG00000170846_w1MB_100bs_BinnedActivity.txt.gz` | H3K27ac, same samples and bins (+ expression columns) |
| `example_metadata.csv` | `sample_id`, `celltype` |
| `genes.txt` | the gene ID |

Fit all 12 models (about 30 minutes on one CPU core):

```bash
featureseg fit --input-dir Example_data --gene-list Example_data/genes.txt \
    --pattern "{gene}_full_explainability_R.csv.gz" --out example_results
```

Consensus regions of the colon samples with the Laplace 4-state model (per-sample z-score):

```bash
grep ",colon" Example_data/example_metadata.csv | cut -d, -f1 > colon_samples.txt
featureseg consensus --input Example_data/ENSG00000170846_full_explainability_R.csv.gz \
    --model-dir example_results/ENSG00000170846/laplace_zscore_4state \
    --samples colon_samples.txt --out ENSG00000170846_colon_regions.bed
```

Compare the models:

```bash
featureseg summarize --results example_results
```

With these 100 samples, the Laplace 4-state model has the lowest BIC in both scalings.
The example is meant to show how the tool is used; results based on 10 samples per
cell type are not comparable to those of the full data set (965 samples).

## Data

Sample metadata: IHEC EpiATLAS metadata harmonization, release v1.2
(https://github.com/IHEC/epiATLAS-metadata-harmonization/releases/tag/v1.2),
file `IHEC_metadata_harmonization.v1.2.csv`. Sample ID = `epirr_id_without_version`,
cell type = `harmonized_sample_ontology_intermediate`.

`Data/sample_metadata.csv` lists the 965 samples used in the paper with their cell type
(`sample_id`, `celltype`); the scripts read this file (`--metadata`).

## Output

```
results/<gene>/
  model_comparison.csv                 log-likelihood, AIC, BIC of all models, best per scaling
  <emission>_<scaling>_<K>state/
    model.json                         fitted parameters (states ordered by centre)
    fit_info.json                      settings, LL, AIC, BIC, label fractions, run time
    per_sample_labels.csv.gz           samples × bins, cleaned state labels
    mean_posteriors.tsv.gz             bins × states, posterior averaged over all samples
    consensus_regions.bed              consensus regions of all samples (BED6)
```

State names: `background`, `active` (K = 2); `background`, `low_active`,
`high_active` (K = 3); `background_1`, `background_2`, `low_active`, `high_active` (K = 4).
The BED name column is the state, the score column is the mean posterior × 1000.

## Method and defaults

| Step | Setting (default) |
|---|---|
| Scaling `zscore` | per sample: \|(a − mean) / sd\| |
| Scaling `global_robust` | whole matrix: \|(a − median) / (1.4826 · MAD)\| |
| Emissions | Gaussian (`hmmlearn.GaussianHMM`, diagonal) or Laplace (`featureseg.laplace_hmm.LaplaceHMM`) |
| Initialisation | k-means (K clusters, 10 inits): mean/variance (Gaussian), median/mean absolute deviation (Laplace); sticky start and transition probabilities |
| Fitting | Baum–Welch, ≤ 1,000 iterations; tolerance 1e-2 (Gaussian) / 1e-3 (Laplace) |
| Width regularisation | additive prior c = 0.01 for both emissions (`--scale-prior`), no hard floor (`--min-scale 0`) |
| Decoding | Viterbi per sample |
| Cleanup | fill gaps ≤ 5 bins (`--gap`), remove stretches < 3 bins (`--min-len`); hierarchical for K = 3, 4 |
| Consensus | mean posterior of the highest state ≥ 0.7 (`--consensus-threshold`), same cleanup |
| Model selection | AIC = 2p − 2 ln L, BIC = p ln n − 2 ln L, p = 2K + K(K−1) + (K−1), n = samples × bins |

Models fitted with different scalings describe different data and are not compared.

## Python API

```python
from featureseg import FeatureSegHMM, scale_matrix, scale_row, clean
from featureseg.io import read_attribution_matrix

raw = read_attribution_matrix("ENSG00000167286_full_explainability_R.csv")
X, lengths, params = scale_matrix(raw, "zscore")
model = FeatureSegHMM(n_states=4, emission="laplace").fit(X, lengths)
aic, bic = model.aic_bic(X, lengths)

labels, posteriors = model.decode(scale_row(raw.iloc[0].to_numpy(), "zscore", params))
labels = clean(labels, n_states=4)
```

## Analysis scripts

The scripts in `Scripts/` reproduce the analyses of the paper. Extra packages:
`pip install -r requirements-Scripts.txt`; `crispri_validation_05.py` also needs
[bedtools](https://bedtools.readthedocs.io). Run any script with `--help` for its options.

| Script | What it does |
|---|---|
| `train_cnn_01.py` | Trains the gene-specific CNNs (H3K27ac → expression) and computes Integrated Gradients for all samples |
| `categorize_genes_02.py` | Groups genes by CNN test correlation (high ≥ 0.7, intermediate 0.4–0.7, low ≤ 0.4) |
| `model_selection_04.py` | Compares the 12 HMMs across genes by AIC/BIC (best-model bars, pairwise BIC heatmap) |
| `crispri_validation_05.py` | Scores regions in K562 and computes precision–recall / AUPRC against CRISPRi-validated enhancers |
| `atac_validation_06.py` | Log2 enrichment of cell-type consensus regions in ATAC-seq peaks vs. shuffled regions |
| `plot_atac_validation_06b.py` | Box plots of the ATAC enrichment per model |
| `plot_tracks_07.py` | Genome tracks of one gene: H3K27ac, IG and the 2-, 3- and 4-state segmentations |
| `plot_heatmaps_08.py` | Sample × bin state heatmaps (top 10 cell types) and a cell-type test of high-active bins |
| `emission_distribution_plot_09.py` | Gaussian vs. Laplace fit of the HMM input within states (kurtosis, ΔAIC) |

## Tests

```bash
pip install pytest
pytest Tests
```

## Citation

Ashrafiyan S, Murzhak E, Hecker D, Schulz MH. Feature attribution segmentation with
hidden Markov models: application to gene expression prediction models (in preparation).

## License

This project is licensed under the MIT License; see [LICENSE](LICENSE).
