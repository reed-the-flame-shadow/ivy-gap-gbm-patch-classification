# Glioblastoma patch classification · Six main models and two controls

[简体中文](README_zh.md)

Extract all seven model ZIPs into the same project root to restore the paths below. See the [project guide](../README.md) for setup and verification. Run `python download_data.py --group weights` for initialization weights.

Image index (`../01_Code_and_Raw_Data/data/Raw_images/index.csv`) · [Patch numbering and script guide](../01_Code_and_Raw_Data/README.md) · [Model checksums](models.csv)

## 1. Finding a model

Folder names combine the architecture and **training patches per class**. For example, `resnet101_20000` used 20,000 patches per class, or 240,000 across 12 classes. Follow a folder link to see its records or a `best.pt` link to locate the checkpoint used for prediction.

| Run | Per class | Training total | Selected epoch | Checkpoint |
|---|---:|---:|---:|---|
| [resnet18_5000](resnet18_5000/) | 5,000 | 60,000 | 22 | `resnet18_5000/best.pt` |
| [resnet18_10000](resnet18_10000/) | 10,000 | 120,000 | 21 | `resnet18_10000/best.pt` |
| [resnet18_20000](resnet18_20000/) | 20,000 | 240,000 | 19 | `resnet18_20000/best.pt` |
| [resnet101_5000](resnet101_5000/) | 5,000 | 60,000 | 44 | `resnet101_5000/best.pt` |
| [resnet101_10000](resnet101_10000/) | 10,000 | 120,000 | 43 | `resnet101_10000/best.pt` |
| [resnet101_20000](resnet101_20000/) | 20,000 | 240,000 | 45 | `resnet101_20000/best.pt` |

All six runs shared 12,000 internal validation patches, with 1,000 per class. The selected checkpoint is the earliest epoch with the highest internal validation accuracy during full-network fine-tuning. Epoch numbers count from the start of the first stage. ResNet-18 ran for 22 epochs and ResNet-101 for 45.

## 2. Four files per main run

| File | Description |
|---|---|
| `best.pt` | Selected PyTorch checkpoint. `state_dict` holds the 12-class model weights and `epoch` records the selected epoch. |
| `config.json` | Architecture, patches per class, random seed, normalization parameters, learning rate and stage lengths. |
| `history.csv` | Per-epoch stage, learning rate, training and internal validation accuracy and cross-entropy. |
| `complete.json` | Selected epoch, best and reloaded validation accuracy, and the sampling index hash. |

## 3. Verifying the files

[models.csv](models.csv) comes from the patch prediction export. The `prefix` identifies each model in the prediction tables and `run` gives its folder. Check `best.pt` against `weights_sha256` and the shared `../01_Code_and_Raw_Data/data/cohort/indices.npz` against `indices_sha256`. ImageNet weights (`../01_Code_and_Raw_Data/data/weights/`) provided the training initialization.

## 4. Three endpoints for Table S12

[S12/models.csv](S12/models.csv) lists paths relative to this directory. The SHA-256 values match Data S12 file 09 (`../04_Supplementary_Materials/Data_S12_Training_strategies/09_validation_checkpoints.csv`).

| Strategy | Epoch | Checkpoint |
|---|---:|---|
| Classifier only | 45 | `S12/head_only/best.pt` |
| Full fine-tuning from the outset | 40 | `S12/full_from_start/epoch_40.pt` |
| Two-stage fine-tuning | 45 | `resnet101_20000/best.pt` |

The two control directories retain the original configurations and all 45 logged epochs. The full-from-start analysis uses epoch 40 to match the 40 epochs of full-network training in the two-stage schedule. The file is a byte-identical copy of the corresponding `resume.pt`. The two-stage baseline reuses the main checkpoint.
