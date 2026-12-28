# Glioblastoma patch classification · Code and raw data

[简体中文](README_zh.md)

Paths below refer to the restored `01_Study_Inputs.zip` files. See the [project guide](../README.md) for setup and verification. Retrieve the original images, masks, source tables and initialization weights with [download_data.py](../download_data.py). Images alone require only the script and [image manifest](../image_sources.csv).

Use the 93-section index (`data/Raw_images/index.csv`) to find an image and its mask, and the [model directory](../02_Trained_Models/README.md) to find the six main checkpoints. Paths start at `01_Code_and_Raw_Data/`. Preserve the relative locations of all package folders.

[Source data](#data) · [NPZ files](#npz) · [Main study](#main) · [Strategy comparison](#comparison) · [Statistics](#statistics) · [Checks](#checks)

<a id="data"></a>

## 1. Images and case records

### 1.1 Images and cohorts

The Ivy Glioblastoma Atlas Project (Ivy GAP) supplied paired H&E images and histological annotation masks. The downloader retrieves two JPEGs per section, or 186 files. The 93 sections represent 92 tissue sub-blocks because two W48 sections share a sub-block.

| Image folder | Patients | Sections | Eligible patches |
|---|---:|---:|---:|
| `data/Raw_images/Development/` | 16 | 75 | 9,368,698 |
| Exploratory holdout (`data/Raw_images/Holdout/`) | 4 | 18 | 2,289,503 |
| Total | 20 | 93 | 11,658,201 |

**Finding a section.** In `data/Raw_images/index.csv`, `image_id` uniquely identifies the section. The fields `patient`, `block` and `section` give the patient, sub-block and section number. Follow `he` to the image ending in `_HE.jpg` and `anno` to the mask ending in `_anno.jpg`. Use `he_sha256` and `anno_sha256` to verify the files.

**Cohort definitions.** The six main models used the same development patients for training and internal validation, with disjoint patch coordinates. Whole-section development results include training patches. The original code uses `rawdata` for development and `LOPO` for one fixed holdout of W13, W21, W27 and W48. No leave-one-patient-out cross-validation was performed. Both groups came from Ivy GAP. W21 and W27 had participated in earlier experiments. Review of earlier predictions led to 12 replacements and two additions in the holdout, so this analysis is exploratory.

### 1.2 Source tables and study registers

The Ivy GAP tables (`data/IVG data/`) contain records linked to the included tumors and sub-blocks. Gene expression and RNA sequencing records document the source collection. The study did not use them for patch-level molecular validation.

| File | Description |
|---|---|
| `data/IVG data/tumor_details.csv` | Clinical features and recorded expression subtypes for 20 tumors. |
| `data/IVG data/sub_block_details.csv` | Links 92 sub-blocks to tumors, specimens and datasets. |
| `data/IVG data/gene_expression_details.csv` | 1,838 gene expression records linked to included sub-blocks. |
| `data/IVG data/rna_seq_samples_details.csv` | 18 RNA sequencing sample records with anatomical regions. |
| final_selection/samples.csv (`data/cohort/final_selection/samples.csv`) | Shared final manifest for the main study and S12. It lists source IDs, dimensions, groups and image paths for 75 development and 18 holdout sections. |
| `data/cohort/final_selection/choices.json` · `data/cohort/final_selection/qc.csv` | IDs of 12 replacements and two additions in the holdout cohort, and quality control (QC) for all 93 sections. Use `run_eligible` and `run_excluded` for the reported counts. |
| [plan.json](data/cohort/plan.json) · `data/cohort/split.csv` | Sampling rules, class order and section counts for the 20,000-per-class training set and internal validation set. |

<a id="npz"></a>

## 2. NPZ files and patch numbering

An `.npz` file is a NumPy archive of named arrays. These archives store labels, QC decisions and patch indices. JPEGs hold the original pixels, `.pth` files hold ImageNet initialization weights, and `.pt` files hold trained checkpoints.

| Location | Files | Description |
|---|---:|---|
| `data/tiles/` | 93 | One label grid and QC mask per section. |
| `data/cohort/indices.npz` | 1 | Shared class-wise sampling index for all six main models. |
| Comparison grids (`experiments/m5_5_r101_20k/data/tiles/`) | 75 | Copies of the 75 development grids. |
| frozen/indices.npz (`experiments/m5_5_r101_20k/frozen/indices.npz`) | 1 | Copy of the same sampling index for the strategy comparison. |

**The 170 NPZ files represent 93 sections.** The comparison reuses the development data. Count each section once.

### 2.1 Section grids

Each grid cell spans 45 × 45 pixels. Partial cells along the right and bottom edges have no patch number. The mask color at the patch center defines the region. Cellular tumor (CT) patches inherit the recorded tumor expression subtype. Of 12,475,267 positions, two had unmatched mask colors and 817,064 failed five-point image QC, giving 817,066 exclusions.

| Array | Description |
|---|---|
| `key` | JSON string containing the grid schema and section record for consistency checks. |
| `reference[y, x]` | Reference class before QC, from 0 to 11. Unmatched colors are coded −1. |
| `rejected[y, x]` | Boolean QC mask. `True` marks a rejected patch, which `read_labels()` returns as −2. |

| ID | Code | Class |
|---:|---|---|
| 0 | `PNZ` | Perinecrotic zone |
| 1 | `HBV` | Hyperplastic blood vessels |
| 2 | `IT` | Infiltrating tumor |
| 3 | `LE` | Leading edge |
| 4 | `MVP` | Microvascular proliferation |
| 5 | `NE` | Necrosis |
| 6 | `BG` | Background |
| 7 | `PAN_PNN` | Pseudopalisading cells, two mask colors combined |
| 8 | `CT_Classical` | Classical CT |
| 9 | `CT_Mesenchymal` | Mesenchymal CT |
| 10 | `CT_Neural` | Neural CT |
| 11 | `CT_Proneural` | Proneural CT |

### 2.2 Sampling index

`image_ids` lists the 75 development section IDs. Both `slides` and `numbers` have shape `(12, 21000)`, with one row per class. Each value in `slides` is a zero-based index into `image_ids`. The corresponding value in `numbers` is a one-based patch number within that section. The pair `image_id` and `tile_number` identifies a patch.

Sampling used seed 42 without replacement within each class. Validation patches were drawn first and stored in the last 1,000 columns. The three nested training sets share one validation set.

| Use | Column slice | Per class | Total |
|---|---|---:|---:|
| Small training set | `[:, :5000]` | 5,000 | 60,000 |
| Medium training set | `[:, :10000]` | 10,000 | 120,000 |
| Large training set | `[:, :20000]` | 20,000 | 240,000 |
| Internal validation | `[:, 20000:]` | 1,000 | 12,000 |

**Worked example**

This read-only example traces the first training patch in class 0. Patch numbers advance down each column before moving right. Pixel coordinates refer to the top-left corner and start at zero.

```python
from pathlib import Path
import csv
import numpy as np

with np.load("data/cohort/indices.npz", allow_pickle=False) as index:
    image_id = str(index["image_ids"][index["slides"][0, 0]])
    number = int(index["numbers"][0, 0])

with open("data/Raw_images/index.csv", encoding="utf-8-sig", newline="") as f:
    row = next(r for r in csv.DictReader(f) if r["image_id"] == image_id)

grid = Path("data/tiles") / row["group"] / row["patient"] / image_id
with np.load(grid / (row["block"] + ".npz"), allow_pickle=False) as data:
    labels = data["reference"]
    x, y = divmod(number - 1, labels.shape[0])
    assert labels[y, x] == 0 and not data["rejected"][y, x]
    print(row["patient"], image_id, number, (45 * x, 45 * y))
```

Expected output `W32 310788000 109453 (12240, 17100)`.

H&E image (`data/Raw_images/Development/W32/W32-1-1-A.04_s017_i310788000_HE.jpg`) · Annotation mask (`data/Raw_images/Development/W32/W32-1-1-A.04_s017_i310788000_anno.jpg`)

<a id="main"></a>

## 3. Main study scripts (15)

[Main scripts](script/) · ImageNet initialization (`data/weights/`) · [Six main models and their configurations](../02_Trained_Models/README.md)

The main study paired two architectures with three training set sizes, yielding six models. Each run trained the classifier with the backbone parameters frozen, then fine-tuned the full network. The two stages lasted 2 and 20 epochs for ResNet-18 and 5 and 40 epochs for ResNet-101. The files below are grouped by function. Some are imported as modules.

### 3.1 Image processing, labeling and sampling

| Script | Description |
|---|---|
| [`paths.py`](script/paths.py) | Locates folders 01–04 and the separate output directory for new runs. |
| [`archive.py`](script/archive.py) | Checks the eight checkpoints and the image and prediction paths. `data/cohort/final_selection/cache_index.csv` pairs original grid hashes with the hashes after path updates. |
| [`tiles.py`](script/tiles.py) | Verifies images, assigns labels from mask centers and tumor subtypes, checks five H&E positions and extracts numbered JPEG patches. |
| [`sampling.py`](script/sampling.py) | Samples within classes and verifies patch numbers, labels, uniqueness and QC eligibility. |
| [`train_inputs.py`](script/train_inputs.py) | Loads sampled patches, resizes them to 32 × 32 pixels and normalizes RGB channels. Applies random horizontal and vertical flips during training. |
| [`extra_qc.py`](script/extra_qc.py) | Reads and writes CSV files and computes additional QC flags for the submitted sections. |

### 3.2 Model training

| Script | Description |
|---|---|
| [`cohort.py`](script/cohort.py) | Verifies the 93-section split, replacements, additions and development sampling index. The standalone ResNet-101 run with 20,000 patches per class checks its parameters against the [archived model configuration](../02_Trained_Models/resnet101_20000/config.json). |
| [`train.py`](script/train.py) | Builds the 12-class model, trains and validates both stages, and saves epoch-level accuracy, cross-entropy and checkpoints. |
| [`train_remaining.py`](script/train_remaining.py) | Trains the six main models using the shared sampling index. Skips runs already complete in the new output folder. |

### 3.3 Whole-section prediction, spatial voting and export

| Script | Description |
|---|---|
| [`evaluate_holdout.py`](script/evaluate_holdout.py) | Prepares whole-section inputs and runs inference. The `smooth()` function alternates 3 × 3 and 5 × 5 neighborhoods for three cycles, giving six voting passes. |
| [`review_evaluate.py`](script/review_evaluate.py) | Loads checkpoints, saves predictions at their original grid positions before and after voting, and summarizes results by section, patient and class. |
| [`eval_remaining.py`](script/eval_remaining.py) | Scores the caches in 03 and validates section and group counts. Supports fresh inference on request. |
| [`holdout_report.py`](script/holdout_report.py) | Provides confusion matrices, accuracy and class metrics. Its standalone entry point aggregates the archived holdout predictions. |
| [`export_holdout.py`](script/export_holdout.py) | Exports cached maps and counts for the ResNet-101 5,000-per-class holdout run to the new output folder. |
| [`export_tile_predictions.py`](script/export_tile_predictions.py) | Exports coordinates, labels, sampling roles and pre- and post-voting predictions per section, plus metadata, mask colors and model IDs. |

<a id="comparison"></a>

## 4. Training strategy comparison (Table S12)

The [comparison experiment](experiments/m5_5_r101_20k/) used ResNet-101 with the same ImageNet initialization, 20,000 training patches and 1,000 internal validation patches per class. Each strategy ran once with seed 42. The main study supplied the two-stage baseline, so the comparison trained two additional models.

| Strategy | Training procedure | Epoch |
|---|---|---:|
| `head_only` | Train the classifier only. Backbone parameters stay frozen while batch normalization running statistics update. | 45 |
| `full_from_start` | Fine-tune all network parameters from the first epoch. | 40 |
| `two_stage` | Train the classifier for 5 epochs, then fine-tune the full network for 40 epochs. | 45 |

**Why epoch 40 was used.** Both control runs were scheduled for 45 epochs. We selected epoch 40 post hoc for the full-from-start run to match the 40 unfrozen epochs in two-stage training. The other two strategies retained their validation-selected epoch-45 checkpoints. These three individual runs do not estimate run-to-run variability.

### 4.1 Input copies and training records

| Location | Description |
|---|---|
| data/tiles/ (`experiments/m5_5_r101_20k/data/tiles/`) · data/weights/ (`experiments/m5_5_r101_20k/data/weights/`) | Copies of the 75 development grids and ResNet-101 initialization file. The comparison verifies these files in its own directory. |
| frozen/ (`experiments/m5_5_r101_20k/frozen/`) | `development.json` lists the 75 development sections. `plan.json` and `indices.npz` preserve the sampling design and patch positions. S12 verifies the checksum of the shared 93-section manifest (`data/cohort/final_selection/samples.csv`). |
| frozen/checksums.json (`experiments/m5_5_r101_20k/frozen/checksums.json`) | Records hashes of comparison inputs and core code. The adjacent `config.json`, `history.csv` and `complete.json` document the two-stage baseline. |

### 4.2 Seven comparison scripts

| Script | Description |
|---|---|
| [`run.py`](experiments/m5_5_r101_20k/run.py) | Verifies the shared inputs, trains the two controls and combines training and validation histories for all three strategies. |
| [`audit_validation.py`](experiments/m5_5_r101_20k/audit_validation.py) | Replays 12,000 validation patches and checks accuracy, cross-entropy and the largest single-patch share of total loss. |
| [`compare_holdout.py`](experiments/m5_5_r101_20k/compare_holdout.py) | Compares all three strategies on the same four held-out patients before and after identical spatial voting. |
| [`audit_epoch40.py`](experiments/m5_5_r101_20k/audit_epoch40.py) | Recomputes internal validation metrics for full fine-tuning at epoch 40 and combines them with the two epoch-45 results. |
| [`compare_epoch40.py`](experiments/m5_5_r101_20k/compare_epoch40.py) | Verifies the three endpoints against the cached results on 18 holdout sections. Use `--infer` for new predictions. |
| [`report_epoch40.py`](experiments/m5_5_r101_20k/report_epoch40.py) | Checks checkpoint and evaluation records, writes `comparison.csv` and plots validation accuracy and loss. |
| [`export_validation_logits.py`](experiments/m5_5_r101_20k/export_validation_logits.py) | Exports 12 logits, the predicted class and cross-entropy for every validation patch and checkpoint to CSV 11 of Data S12. |

### 4.3 Six comparison modules

The comparison uses its own [frozen modules](experiments/m5_5_r101_20k/core/). The parent entry points configure image and output directories through `run.py`.

| Script | Description |
|---|---|
| [`__init__.py`](experiments/m5_5_r101_20k/core/__init__.py) | Empty file marking the directory as a Python package. |
| [`paths.py`](experiments/m5_5_r101_20k/core/paths.py) | Resolves local paths to the comparison grids and initialization weights. |
| [`tiles.py`](experiments/m5_5_r101_20k/core/tiles.py) | Reads labels, QC masks and image patches using the main study’s numbering convention. |
| [`sampling.py`](experiments/m5_5_r101_20k/core/sampling.py) | Validates fixed patch IDs, class labels and QC status so the three strategies use the same positions. |
| [`train_inputs.py`](experiments/m5_5_r101_20k/core/train_inputs.py) | Builds 32 × 32 inputs with the same normalization and training augmentation. |
| [`train.py`](experiments/m5_5_r101_20k/core/train.py) | Sets trainable parameters for each control and records checkpoints, parameter lists and training logs. |

<a id="statistics"></a>

## 5. Two analysis scripts

The [analysis scripts](paper/paperdata/Tile_results/code/) process patch predictions by model, cohort and voting stage. Run `extract.py` to aggregate counts before `summarize.py` computes the numeric results for Tables S5–S11.

| Script | Description |
|---|---|
| [`extract.py`](paper/paperdata/Tile_results/code/extract.py) | Checks section CSVs and file hashes, then caches counts by reference class, prediction, sampling role and processing stage. |
| [`summarize.py`](paper/paperdata/Tile_results/code/summarize.py) | Computes accuracy, class metrics, macro averages and patient-level intervals. Exports confusion matrices, CT detection, patient votes and paired changes after voting. |

**Two uses of voting.** Spatial voting updates patch labels within a section. Patient-level subtype voting counts all patches predicted as CT across that patient's sections, including false positives. The unique highest count determines the call. Ties and cases with no predicted CT are flagged separately. Subtype precision is an evaluation metric and does not weight the votes.

<a id="checks"></a>

## 6. Reading and verification

The downloader checks original files against the study digests. The data archives supply the labels, exclusion masks and sampling positions. Cache headers retain the original grid hashes. The reader checks both grid hashes, the model hash and the label arrays.

Run the following read-only example from `01_Code_and_Raw_Data/` to read the final cohort, verify the six checkpoints against the shared sampling index and load the first label grid. It uses Python, NumPy, OpenCV and Pillow without starting training.

```python
from script import eval_remaining as er, review_evaluate as rv, tiles

rows, roles = er.cohort()
models = {name: rv.configuration(name, er.v.INDEX) for name in er.RUNS}
assert len(rows) == 93 and len(models) == 6
first_label_grid = tiles.read_labels(rows[0])
```

See the [root guide](../README.md) for commands and input and output locations. Use [03_Results](../03_Results/README.md) for predictions and [02_Trained_Models/S12](../02_Trained_Models/S12/models.csv) for the control checkpoints.
