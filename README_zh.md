# 基于 Ivy GAP 切片的胶质母细胞瘤图块分类

[English](README.md)

本项目使用 93 张 H&E 切片中的 11,658,201 个合格图块完成 12 类分类，包含六组主实验和三种训练策略的对照分析。代码、研究数据和原始图像可分别获取。

## 获取全部 93 张图像及配对蒙版

在项目根目录用 Python 3.11 或更高版本运行以下命令。下载脚本只依赖 Python 标准库，单独获取图像无需下载 Zenodo 压缩包，也无需安装 PyTorch 或使用 GPU。

```sh
python download_data.py --group images
python download_data.py --group images --verify-only
```

[image_sources.csv](image_sources.csv) 每张切片占一行，列出图像编号、组织子块、分组、两条官方链接、目标路径、字节数和 SHA-256。脚本将 93 张 H&E 原图和 93 张注释蒙版按开发组和留出组写入 `01_Code_and_Raw_Data/data/Raw_images/{Development,Holdout}/`，约 5.03 GiB。下载沿用实验时的全分辨率 JPEG 请求，保留源文件字节。可用 `python download_data.py --image-id 268006174` 只获取一对图像。

如需同时获取四张来源表和 ImageNet 初始化权重，可直接运行以下命令。已下载的图像会被核验并跳过。

```sh
python download_data.py
python download_data.py --verify-only
```

- `--group tables` 从 [Ivy GAP 下载页](https://glioblastoma.alleninstitute.org/static/download)获取四张表，按 20 个肿瘤或 92 个组织子块筛选，逐份核对实验使用的 CSV。完整平台表不落盘。
- `--group weights` 从 [TorchVision](https://docs.pytorch.org/vision/stable/models.html) 获取两份初始化权重，并为 S12 复制一份已核验的 ResNet-101 权重。训练后的八份模型检查点另存于 Zenodo 数据包。
- 全量校验覆盖 193 个文件。每接收 8 MiB 显示一次进度。中断后重新运行可按文件继续，未完成的单个文件会从头下载。脚本跳过校验通过的文件，保留已有的冲突文件并报错。请核对来源，或将冲突文件移至其他位置后重试。`--verify-only` 全程离线。任一文件失败时退出码非零。连接较慢时可加 `--timeout 450 --attempts 5`。

## 从 Zenodo 恢复研究数据

可直接使用本仓库，或将 `00_Code.zip` 解压到空目录。将同一版本的以下 12 个 ZIP 原样存入同一文件夹，例如项目根目录下的 `archives`。请保留文件名。

| 压缩包 | 内容 |
|---|---|
| `01_Study_Inputs.zip` | 最终切片清单、选片记录、质控结果、标签网格、抽样索引和 S12 固定输入 |
| `02_Trained_Models_01_R18_5k_10k.zip` | ResNet-18，每类 5,000 和 10,000 个图块 |
| `02_Trained_Models_02_R18_20k.zip` | ResNet-18，每类 20,000 个图块 |
| `02_Trained_Models_03_R101_5k.zip` | ResNet-101，每类 5,000 个图块 |
| `02_Trained_Models_04_R101_10k.zip` | ResNet-101，每类 10,000 个图块 |
| `02_Trained_Models_05_R101_20k.zip` | ResNet-101，每类 20,000 个图块 |
| `02_Trained_Models_06_S12_head_only.zip` | S12 仅训练分类层，第 45 轮 |
| `02_Trained_Models_07_S12_full_from_start.zip` | S12 从第一轮开始全量微调，第 40 轮 |
| `03_Development.zip` | 开发组逐片 CSV、450 份预测缓存及统计结果 |
| `03_Holdout.zip` | 留出组逐片 CSV、108 份主实验缓存、36 份对照缓存及统计结果 |
| `03_Result_Index.zip` | 切片索引、文件路径、模型标识、配色及评价记录 |
| `04_Supplement.zip` | 表 S1–S12、Data S3 和 Data S12 |

**只恢复模型**　七个模型 ZIP 各自包含完整的权重文件和训练记录。选中全部七包，选择“解压到当前文件夹”，或将它们统一解压到项目根目录。所有文件会合并到同一个 `02_Trained_Models/` 目录。不要按压缩包名称分别创建文件夹。使用代码中的模型配置和索引时，请同时保留代码仓库或 `00_Code.zip` 中的文件。

```sh
python restore_archives.py archives --verify-only
python restore_archives.py archives
```

[restore_archives.py](restore_archives.py) 在解压前核对全部 12 份 [SHA-256](data_checksums.sha256)，跳过相同文件，遇到冲突停止。可将命令中的 `archives` 换成压缩包实际所在目录。解压目标始终是脚本所在的项目根目录。下列分目录说明中的数据路径均以恢复后的结构为准。只查看补充表可直接打开 `04_Supplement.zip`。

[输入和脚本](01_Code_and_Raw_Data/README_zh.md) · [模型](02_Trained_Models/README_zh.md) · [结果](03_Results/README_zh.md) · [补充材料](04_Supplementary_Materials/README_zh.md)

## 队列与结果解读

开发组含 16 人、75 张切片，整片评价包含训练与内部验证图块。探索性留出组含 W13、W21、W27、W48 四人共 18 张切片。两组均来自 Ivy GAP。W21 和 W27 曾参与早期实验。留出组的 12 张换片及 2 张追加片参考过早期预测。本研究采用固定患者留出设计，未进行逐一轮换的留一患者验证，也未引入外部数据集。

最终清单和选片记录位于 `01_Code_and_Raw_Data/data/cohort/final_selection/`。抽样索引只包含开发组切片。细胞性肿瘤图块沿用对应肿瘤的表达亚型，未对每个图块开展空间分子学测量。

## 数据来源

原始图像、注释蒙版和信息表来自 Allen Institute for Brain Science 的 [Ivy Glioblastoma Atlas Project](https://glioblastoma.alleninstitute.org/)。使用时请遵循 [Allen Institute 使用条款](https://alleninstitute.org/legal/terms-of-use)及[引用规范](https://alleninstitute.org/legal/citation-policy)，项目论文见 [Puchalski 等，Science，2018](https://doi.org/10.1126/science.aaf2666)。第三方输入沿用各自的许可条件。如果平台更新文件，须核实差异，校验失败的文件不能视为原实验输入。

## 实验环境

在本目录运行下列命令。脚本根据自身位置查找数据。移动资料时保留上述目录结构。建议使用独立的 Python 3.13 环境。[requirements.txt](requirements.txt) 针对研究使用的 PyTorch 2.8.0、TorchVision 0.23.0 和 CUDA 12.8 构建。训练和整片重新推理使用支持 CUDA 的 NVIDIA GPU。

```sh
python -m pip install -r requirements.txt
```

## 只读检查

完整归档检查需要先恢复 12 个数据包并获取原图与蒙版。单独复核 S3 和 S12 时，只需对应的补充数据、代码及 Python 依赖。

下面三条命令分别检查归档路径及模型校验值、S3 抽样划分、S12 验证预测与交叉熵。均不启动训练。

```sh
python 01_Code_and_Raw_Data/script/archive.py
python 04_Supplementary_Materials/Data_S3_Tile_IDs/verify.py
python 04_Supplementary_Materials/Data_S12_Training_strategies/verify_validation.py
```

## 使用已导出的预测

下列命令复用现有预测，无需 GPU。新输出默认写入 `reproduced/`，也可以将环境变量 `IVY_OUTPUT` 设为单独的输出目录。已有模型与归档结果保持不变。主实验和 S12 的分组评价分别位于 `main/` 和 `S12/holdout/`。

```sh
python 01_Code_and_Raw_Data/script/eval_remaining.py
python 01_Code_and_Raw_Data/experiments/m5_5_r101_20k/compare_epoch40.py
```

如需从 93 份逐图块 CSV 重建 S5–S11 的统计数据，按顺序执行下列两步。输出为 `counts.npz` 和 `Statistics/` 下的 CSV。

```sh
python 01_Code_and_Raw_Data/paper/paperdata/Tile_results/code/extract.py
python 01_Code_and_Raw_Data/paper/paperdata/Tile_results/code/summarize.py
```

## 可选的重新运行

以下各项按需单独运行。网格重建和重新抽样会与归档内容比对。训练沿用已核验的固定抽样索引。新训练结果保存在 `training/`，S12 对照训练使用 `S12/training_runs/`。

| 目的 | 命令 |
|---|---|
| 从原始 H&E 和蒙版重建并核对标签 | `python 01_Code_and_Raw_Data/script/tiles.py --rebuild` |
| 按种子 42 重抽并核对图块序列 | `python 01_Code_and_Raw_Data/script/sampling.py` |
| 使用归档的六个模型重新推理 | `python 01_Code_and_Raw_Data/script/eval_remaining.py --infer` |
| 重新训练六个主模型 | `python 01_Code_and_Raw_Data/script/train_remaining.py` |
| 使用新训练的六个模型推理 | `python 01_Code_and_Raw_Data/script/eval_remaining.py --trained` |
| 导出逐图块 CSV，默认读取归档预测 | `python 01_Code_and_Raw_Data/script/export_tile_predictions.py` |
| 重新训练两组策略对照 | `python 01_Code_and_Raw_Data/experiments/m5_5_r101_20k/run.py` |

导出 CSV 时，`--source inference` 读取 `--infer` 生成的结果，`--source retrained` 读取 `--trained` 生成的结果。导出文件写入对应目录的 `Tile_predictions/`。统计脚本也接受自定义路径，参数依次为 `extract.py 输入目录 计数文件` 和 `summarize.py 输入目录 计数文件 输出目录`。

S12 归档比较使用仅分类层第 45 轮、直接全量微调第 40 轮、两阶段第 45 轮。两阶段复用主实验 ResNet-101 每类 20,000 个图块的权重。直接全量微调的 40 轮与两阶段的全网络更新轮数对齐。复核脚本固定读取归档检查点。详见[各脚本说明](01_Code_and_Raw_Data/README_zh.md#comparison)。
