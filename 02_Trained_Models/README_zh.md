# 胶质母细胞瘤图块分类 · 六个主模型及两个补充实验模型

[English](README.md)

以下数据路径在恢复 `02_Trained_Models.zip` 后使用。安装与校验命令见[项目说明](../README_zh.md)。 预训练初始化权重请通过 `python download_data.py --group weights` 获取。

原始图像索引 (`../01_Code_and_Raw_Data/data/Raw_images/index.csv`) · [图块编号与脚本说明](../01_Code_and_Raw_Data/README_zh.md) · [模型校验表](models.csv)

## 1. 如何找到模型

目录名由网络结构和**每类训练图块数**组成。例如，`resnet101_20000` 表示 ResNet-101 每类使用 20,000 个图块，12 类合计 240,000 个。下表中的文件夹名可直接打开对应目录，`best.pt` 指向实际用于预测的检查点。

| 目录 | 每类图块 | 训练总量 | 选用轮次 | 检查点 |
|---|---:|---:|---:|---|
| [resnet18_5000](resnet18_5000/) | 5,000 | 60,000 | 22 | `resnet18_5000/best.pt` |
| [resnet18_10000](resnet18_10000/) | 10,000 | 120,000 | 21 | `resnet18_10000/best.pt` |
| [resnet18_20000](resnet18_20000/) | 20,000 | 240,000 | 19 | `resnet18_20000/best.pt` |
| [resnet101_5000](resnet101_5000/) | 5,000 | 60,000 | 44 | `resnet101_5000/best.pt` |
| [resnet101_10000](resnet101_10000/) | 10,000 | 120,000 | 43 | `resnet101_10000/best.pt` |
| [resnet101_20000](resnet101_20000/) | 20,000 | 240,000 | 45 | `resnet101_20000/best.pt` |

六组共用 12,000 个内部验证图块，每类 1,000 个。模型选择依据为全网络微调阶段的内部验证准确率。若多轮并列最高，选最早的一轮。选用轮次从第一阶段开始累计。ResNet-18 共训练 22 轮，ResNet-101 共训练 45 轮。

## 2. 每个主模型的四个文件

| 文件 | 说明 |
|---|---|
| `best.pt` | 选中的 PyTorch 检查点。`state_dict` 保存 12 分类模型权重，`epoch` 记录选用轮次。 |
| `config.json` | 网络结构、每类样本数、随机种子、输入标准化参数、学习率及两阶段训练轮数。 |
| `history.csv` | 每轮的训练阶段、学习率、训练和内部验证的准确率与交叉熵。 |
| `complete.json` | 选用轮次、最佳验证准确率、重新加载检查点后的验证准确率及抽样索引校验值。 |

## 3. 如何核对文件

[models.csv](models.csv) 随逐图块预测结果导出。`prefix` 对应预测表中的模型前缀，`run` 对应上表目录。可用 `weights_sha256` 核对各组 `best.pt`，用 `indices_sha256` 核对共用的 `../01_Code_and_Raw_Data/data/cohort/indices.npz`。ImageNet 预训练权重 (`../01_Code_and_Raw_Data/data/weights/`) 用于训练初始化。

## 4. 表 S12 的三个检查点

[S12 模型索引](S12/models.csv) 中的路径相对于本目录。权重的 SHA-256 与 Data S12 第 09 表 (`../04_Supplementary_Materials/Data_S12_Training_strategies/09_validation_checkpoints.csv`) 一致。

| 策略 | 使用轮次 | 权重 |
|---|---:|---|
| 仅训练分类层 | 45 | `S12/head_only/best.pt` |
| 从第一轮全量微调 | 40 | `S12/full_from_start/epoch_40.pt` |
| 两阶段微调 | 45 | `resnet101_20000/best.pt` |

前两组的目录还保留原始配置和 45 轮训练日志。直接全量微调取第 40 轮，与两阶段训练中更新整个网络的 40 轮对齐。此文件由该轮的 `resume.pt` 原样复制并更名。两阶段基准复用主实验权重。
