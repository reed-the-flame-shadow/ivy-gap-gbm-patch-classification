# Glioblastoma patch classification on Ivy GAP sections

[简体中文](README_zh.md)

This repository provides the code and source manifest for a 12-class analysis of 11,658,201 eligible patches from 93 H&E sections. It includes six main ResNet configurations and a comparison of three training strategies. The code, data archives and original images can be obtained separately.

## Get the 93 images and their masks

Run the following commands from the repository root using Python 3.11 or later. The downloader uses only the standard library. It works without the Zenodo files, PyTorch or a GPU.

```sh
python download_data.py --group images
python download_data.py --group images --verify-only
```

[image_sources.csv](image_sources.csv) lists each section once with its image ID, sub-block, cohort, two official URLs, destinations, byte counts and SHA-256 digests. The downloader writes 93 H&E JPEGs and 93 annotation masks (about 5.03 GiB) under `01_Code_and_Raw_Data/data/Raw_images/{Development,Holdout}/`. It uses the original full-resolution JPEG requests and never re-encodes the files. For a single pair, run `python download_data.py --image-id 268006174`.

For all original study inputs, including the four source tables and ImageNet initialization weights, use the following commands instead. Running them after the image download is safe.

```sh
python download_data.py
python download_data.py --verify-only
```

- `--group tables` retrieves the four [Ivy GAP tables](https://glioblastoma.alleninstitute.org/static/download), selects the 20 study tumors or 92 sub-blocks and checks the exact CSVs used in the study. The complete source tables are not saved.
- `--group weights` retrieves the two [TorchVision](https://docs.pytorch.org/vision/stable/models.html) initialization files and places a verified copy of the ResNet-101 weights in the S12 directory. These are separate from the eight trained checkpoints.
- The full check covers 193 files. Rerun a download to resume at file level. An interrupted file restarts from the beginning. Progress is printed every 8 MiB. A correct file is skipped. A mismatched existing file is left unchanged. Check the source or move the conflicting file aside before retrying. `--verify-only` never accesses the network. An error returns a nonzero exit code. On slow connections, try `--timeout 450 --attempts 5`.

## Restore the study data from Zenodo

Start with this repository or extract `00_Code.zip` into an empty directory. Save the following 12 ZIP files from the same study release in one folder. Keep the file names unchanged. For example, use a folder named `archives` under the repository root.

| Archive | Contents |
|---|---|
| `01_Study_Inputs.zip` | Final roster, selection history, QC, grids, sampling indices and fixed S12 inputs |
| `02_Trained_Models_01_R18_5k_10k.zip` | ResNet-18, 5,000 and 10,000 patches per class |
| `02_Trained_Models_02_R18_20k.zip` | ResNet-18, 20,000 patches per class |
| `02_Trained_Models_03_R101_5k.zip` | ResNet-101, 5,000 patches per class |
| `02_Trained_Models_04_R101_10k.zip` | ResNet-101, 10,000 patches per class |
| `02_Trained_Models_05_R101_20k.zip` | ResNet-101, 20,000 patches per class |
| `02_Trained_Models_06_S12_head_only.zip` | S12 classifier-only training, epoch 45 |
| `02_Trained_Models_07_S12_full_from_start.zip` | S12 full fine-tuning from the outset, epoch 40 |
| `03_Development.zip` | Development section CSVs, 450 prediction caches and statistics |
| `03_Holdout.zip` | Holdout section CSVs, 108 main caches, 36 control caches and statistics |
| `03_Result_Index.zip` | Section index, file paths, model identifiers, palette and evaluation protocol |
| `04_Supplement.zip` | Tables S1–S12, Data S3 and Data S12 |

**Models only.** Each of the seven model ZIPs contains complete checkpoints and training histories. Select all seven and extract them together into the project root. They share one `02_Trained_Models/` directory. Disable any option that creates a separate folder for each ZIP. Keep the configurations and model indexes provided in the repository or `00_Code.zip`.

```sh
python restore_archives.py archives --verify-only
python restore_archives.py archives
```

[restore_archives.py](restore_archives.py) checks all 12 [SHA-256 digests](data_checksums.sha256) before extracting anything. It reuses identical files and stops at conflicts. The project is restored beside the script, even when the ZIPs are elsewhere. File paths in the guides below refer to the restored layout. Readers who only need the supplementary tables can open `04_Supplement.zip` directly.

[Inputs and scripts](01_Code_and_Raw_Data/README.md) · [Models](02_Trained_Models/README.md) · [Results](03_Results/README.md) · [Supplementary materials](04_Supplementary_Materials/README.md)

## Cohort and interpretation

The 16 development patients contributed 75 sections. Whole-section evaluation includes training and internal validation patches. The exploratory holdout consists of 18 sections from W13, W21, W27 and W48. Both groups come from Ivy GAP. W21 and W27 participated in earlier experiments. Preliminary predictions informed 12 replacements and two additions in the holdout. The holdout was fixed and is not an external cohort or rotating leave-one-patient-out evaluation.

The final roster and selection history are under `01_Code_and_Raw_Data/data/cohort/final_selection/`. Only development sections contribute to the sampling index. Cellular tumor patches inherit the expression subtype recorded for the tumor. The reference labels do not represent spatial molecular measurements of each patch.

## Data sources

The original images, masks and tables are obtained from the [Ivy Glioblastoma Atlas Project](https://glioblastoma.alleninstitute.org/) at the Allen Institute for Brain Science. Follow the [Allen Institute terms](https://alleninstitute.org/legal/terms-of-use) and [citation policy](https://alleninstitute.org/legal/citation-policy). See also [Puchalski et al., Science (2018)](https://doi.org/10.1126/science.aaf2666). Third-party inputs retain their respective terms. The download manifest fixes the study versions. If a source changes, the new file cannot be treated as a verified match.

## Experiment environment

Run the commands below from this directory. Scripts locate the data relative to their own files. Preserve the directory structure when moving the package. Use a separate Python 3.13 environment. [requirements.txt](requirements.txt) targets the study builds of PyTorch 2.8.0 and TorchVision 0.23.0 with CUDA 12.8. Training and fresh whole-section inference use an NVIDIA GPU with CUDA support.

```sh
python -m pip install -r requirements.txt
```

## Read-only checks

The full archive check needs all 12 data ZIPs restored plus the original images and masks. The standalone S3 and S12 checks only need the corresponding supplementary data, scripts and Python dependencies.

These commands check paths and model hashes, verify the S3 sampling split and validate S12 predictions and cross-entropy. None starts training.

```sh
python 01_Code_and_Raw_Data/script/archive.py
python 04_Supplementary_Materials/Data_S3_Tile_IDs/verify.py
python 04_Supplementary_Materials/Data_S12_Training_strategies/verify_validation.py
```

## Use archived predictions

These commands use existing predictions without GPU inference. New files go to `reproduced/` by default. Set the environment variable `IVY_OUTPUT` to choose a separate directory. The main and S12 evaluations write to `main/` and `S12/holdout/` under that directory. Archived models and results remain intact.

```sh
python 01_Code_and_Raw_Data/script/eval_remaining.py
python 01_Code_and_Raw_Data/experiments/m5_5_r101_20k/compare_epoch40.py
```

To rebuild the numerical results for S5–S11 from all 93 section CSVs, run these two scripts in order. They write `counts.npz` and CSV files under `Statistics/`.

```sh
python 01_Code_and_Raw_Data/paper/paperdata/Tile_results/code/extract.py
python 01_Code_and_Raw_Data/paper/paperdata/Tile_results/code/summarize.py
```

## Optional reruns

Run only the steps needed. Grid reconstruction and resampling compare new outputs with the archived inputs. Training uses the verified sampling index. New main and control runs go to `training/` and `S12/training_runs/`, respectively.

| Task | Command |
|---|---|
| Rebuild and verify labels from the original H&E images and masks | `python 01_Code_and_Raw_Data/script/tiles.py --rebuild` |
| Repeat sampling with seed 42 and verify the patch order | `python 01_Code_and_Raw_Data/script/sampling.py` |
| Run fresh inference with the six archived models | `python 01_Code_and_Raw_Data/script/eval_remaining.py --infer` |
| Train the six main models | `python 01_Code_and_Raw_Data/script/train_remaining.py` |
| Run inference with the six newly trained models | `python 01_Code_and_Raw_Data/script/eval_remaining.py --trained` |
| Export patch CSVs from archived predictions by default | `python 01_Code_and_Raw_Data/script/export_tile_predictions.py` |
| Train both additional controls | `python 01_Code_and_Raw_Data/experiments/m5_5_r101_20k/run.py` |

For CSV export, `--source inference` selects the outputs of `--infer` and `--source retrained` selects the outputs of `--trained`. Exports go to the corresponding `Tile_predictions/` directory. The statistics scripts also accept explicit paths in the order `extract.py input_dir counts.npz` and `summarize.py input_dir counts.npz output_dir`.

The S12 comparison uses classifier-only training at epoch 45, full fine-tuning from the outset at epoch 40 and two-stage training at epoch 45. The baseline reuses the main ResNet-101 model with 20,000 patches per class. The two fine-tuning strategies each had 40 epochs of full-network updates. The audit scripts read the archived endpoints. See the [script guide](01_Code_and_Raw_Data/README.md#comparison).
