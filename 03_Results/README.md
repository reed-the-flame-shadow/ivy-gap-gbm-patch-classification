# Patch predictions and evaluation results

[简体中文](README_zh.md)

Paths below refer to the restored `03_Result_Index.zip + 03_Development.zip + 03_Holdout.zip` files. See the [project guide](../README.md) for setup and verification.

Open the section index (`Tile_index.xlsx`) and select **Open CSV** for a section. The metadata (`metadata.csv`) lists all 93 sections in the same order. Each CSV contains the predictions of all six main models before and after spatial voting. All paths in `metadata.csv` are relative to this directory.

| Cohort | Patients | Sections | Eligible patches | Main model caches |
|---|---:|---:|---:|---:|
| `Development/` | 16 | 75 | 9,368,698 | 450 |
| Exploratory holdout (`Holdout/`) | 4 | 18 | 2,289,503 | 108 |
| Total | 20 | 93 | 11,658,201 | 558 |

Whole-section development results include patches used for training and internal validation. The four held-out patients are W13, W21, W27 and W48. Both cohorts are from Ivy GAP. The holdout is exploratory because section selection included review of earlier predictions.

## Finding a prediction

- Section CSV example (`Development/W1/W1-1-2-E.1.01_s017_i292324314.csv`). Use the section's `image_id` and the one-based `tile_number` to match a patch to [Data S3](../04_Supplementary_Materials/Data_S3_Tile_IDs/). The role columns identify training, internal validation, unsampled, held-out and excluded positions.
- Model index (`models.csv`). A model prefix such as `R101_20k` identifies the architecture and patch count per class. The suffixes `_raw` and `_pool` identify original and post-voting predictions. The corresponding `_ok` columns indicate exact matches to `reference_12`. Excluded positions have no prediction.
- Mask colors (`mask_palette.csv`) map the original annotation colors to tissue regions. The [data guide](../01_Code_and_Raw_Data/README.md#npz) explains class IDs, grid coordinates and QC masks.

## Cached maps and summaries

Each patient folder contains one CSV per section. Under `predictions/<run>/<image_id>.npz`, each main model has its own cache. Read `labels` for the reference grid, `raw_12` for the initial predictions and `pooled_12` for the six-pass result. Positions with negative reference values are excluded. The evaluation protocol (`protocol.json`) and `source` fields retain the original run hashes. The grid manifest (`../01_Code_and_Raw_Data/data/cohort/final_selection/cache_index.csv`) maps the original hashes to the packaged grids after path updates. The reader verifies both sets locally.

Development statistics (`Development/Statistics/`) and holdout statistics (`Holdout/Statistics/`) contain the cohort-specific numeric results for Tables S5–S11. The `evaluation/` subfolders contain the original model summaries and counts by patient, section and class, plus confusion matrices. In these records, `rawdata` means development and `LOPO` means the fixed holdout. The shared model records are in `models.csv`.

## Training strategy comparison

The `S12/` folder in each holdout patient directory contains two additional maps per section, for classifier-only training at epoch 45 and full fine-tuning from the outset at epoch 40. The two-stage reference is the main `resnet101_20000` checkpoint at epoch 45. See [Data S12](../04_Supplementary_Materials/Data_S12_Training_strategies/) for validation logits and the comparison results.

The main section CSVs and prediction caches are original files. The section index and metadata paths reflect the cohort folders. The summary CSVs were separated by cohort without changing metric values. The [analysis scripts](../01_Code_and_Raw_Data/paper/paperdata/Tile_results/code/) can read this directory as the prediction input.
