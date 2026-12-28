# 胶质母细胞瘤图块分类 · 代码与原始数据

[English](README.md)

以下数据路径在恢复 `01_Study_Inputs.zip` 后使用。安装与校验命令见[项目说明](../README_zh.md)。 原图、蒙版、来源表和初始化权重通过[下载脚本](../download_data.py)直接获取。单独获取图像只需[切片清单](../image_sources.csv)和该脚本。

从 93 张切片索引 (`data/Raw_images/index.csv`) 查找原图及配对蒙版，从 [模型目录](../02_Trained_Models/README_zh.md) 查找六个主实验模型。本文路径以 `01_Code_and_Raw_Data/` 为起点。请保留包内各级目录的相对位置。

[原始数据](#data) · [NPZ 文件](#npz) · [主实验](#main) · [补充实验](#comparison) · [统计](#statistics) · [读取与复核](#checks)

<a id="data"></a>

## 1. 原始图像与病例资料

### 1.1 图像与分组

Ivy Glioblastoma Atlas Project（Ivy GAP，常春藤胶质母细胞瘤图谱项目）提供了配对的 H&E 染色图像和组织学注释蒙版。每张切片对应两个 JPEG 文件，共 186 个文件。93 张切片来自 92 个组织子块，其中 W48 的两张切片来自同一个子块。

| 图像目录 | 患者 | 切片 | 合格图块 |
|---|---:|---:|---:|
| 开发组 (`data/Raw_images/Development/`) | 16 | 75 | 9,368,698 |
| 探索性留出组 (`data/Raw_images/Holdout/`) | 4 | 18 | 2,289,503 |
| 合计 | 20 | 93 | 11,658,201 |

**如何定位切片**　在 `data/Raw_images/index.csv` 中用 `image_id` 唯一定位切片。`patient`、`block` 和 `section` 分别表示患者、组织子块和切片号。`he` 指向原图，`anno` 指向蒙版，文件名分别以 `_HE.jpg` 和 `_anno.jpg` 结尾。可用 `he_sha256` 和 `anno_sha256` 校验文件。

**分组口径**　本次六个主模型的训练与内部验证共用开发组患者，训练图块和验证图块的坐标互不重叠。整片开发组评价包含训练用过的图块。原脚本的 `rawdata` 对应开发组，`LOPO` 对应一次固定留出的 W13、W21、W27、W48，未逐一轮换留出患者。两组均来自 Ivy GAP。W21、W27 曾参与早期实验。查看早期预测后，留出组更换了 12 张切片并增加了 2 张，因此结果按探索性分析解读。

### 1.2 来源表与研究清单

平台资料 (`data/IVG data/`) 只保留与入组肿瘤及组织子块相关的记录。基因表达及 RNA 测序资料提供来源信息，未用于逐图块分子学验证。

| 文件 | 说明 |
|---|---|
| `data/IVG data/tumor_details.csv` | 20 个肿瘤的临床特征和平台记录的表达亚型。 |
| `data/IVG data/sub_block_details.csv` | 92 个组织子块与肿瘤、标本和数据集的对应关系。 |
| `data/IVG data/gene_expression_details.csv` | 入组子块关联的 1,838 条基因表达记录。 |
| `data/IVG data/rna_seq_samples_details.csv` | 18 条 RNA 测序样本及其解剖区域记录。 |
| final_selection/samples.csv (`data/cohort/final_selection/samples.csv`) | 主实验与 S12 共用的最终清单。共 93 张切片，开发组 75 张，留出组 18 张。包含平台标识、像素尺寸、分组及图像路径。 |
| `data/cohort/final_selection/choices.json` · `data/cohort/final_selection/qc.csv` | 分别记录留出组的 12 张换片及 2 张追加片，以及全部 93 张切片的逐片质控。论文统计使用 `run_eligible` 和 `run_excluded`。 |
| [plan.json](data/cohort/plan.json) · `data/cohort/split.csv` | 记录抽样规则、类别顺序及各开发片在每类 20,000 训练图块方案和内部验证集中的贡献。 |

<a id="npz"></a>

## 2. NPZ 文件与图块编号

`.npz` 是 NumPy 将多个命名数组存放在同一个文件中的格式。本包的 NPZ 保存标签、质控结果和坐标索引。原始像素保存在 JPEG 中，ImageNet 初始化权重保存在 `.pth` 中，训练得到的模型保存在 `.pt` 中。

| 位置 | 数量 | 说明 |
|---|---:|---|
| `data/tiles/` | 93 | 每张切片一份标签网格和质控掩码。 |
| `data/cohort/indices.npz` | 1 | 六个主模型共用的分层抽样索引。 |
| 补充实验网格 (`experiments/m5_5_r101_20k/data/tiles/`) | 75 | 开发组 75 份网格的副本。 |
| frozen/indices.npz (`experiments/m5_5_r101_20k/frozen/indices.npz`) | 1 | 同一份抽样索引的副本，供训练策略对照实验核验。 |

**170 个 NPZ 文件对应 93 张切片。** 补充实验复用了开发组数据，统计时只计一次。

### 2.1 切片网格

每张切片按 45 × 45 像素划分网格，右侧和下侧不足一个图块的边缘不编号。程序从蒙版中心点颜色读取组织学区域。标注为细胞性肿瘤（CT）的图块继承该肿瘤在平台记录的表达亚型。共 12,475,267 个网格位置，其中 2 个位置未匹配到颜色，817,064 个未通过原图五点质控，共排除 817,066 个。

| 数组 | 说明 |
|---|---|
| `key` | 保存网格版本和切片记录的 JSON 字符串，用于核验索引与图像是否匹配。 |
| `reference[y, x]` | 质控前的类别编号为 0–11。未匹配的颜色记为 −1。 |
| `rejected[y, x]` | 布尔值。五点质控排除的位置为 `True`，读取函数 `read_labels()` 将其标为 −2。 |

| 编号 | 代码 | 类别 |
|---:|---|---|
| 0 | `PNZ` | 坏死周围区 |
| 1 | `HBV` | 增生性血管 |
| 2 | `IT` | 浸润性肿瘤 |
| 3 | `LE` | 浸润前缘 |
| 4 | `MVP` | 微血管增生 |
| 5 | `NE` | 坏死 |
| 6 | `BG` | 背景 |
| 7 | `PAN_PNN` | 假栅栏状排列细胞，合并两种蒙版颜色 |
| 8 | `CT_Classical` | 经典型 CT |
| 9 | `CT_Mesenchymal` | 间质型 CT |
| 10 | `CT_Neural` | 神经型 CT |
| 11 | `CT_Proneural` | 前神经型 CT |

### 2.2 抽样索引

`image_ids` 依次列出 75 张开发切片的编号。`slides` 和 `numbers` 的形状均为 `(12, 21000)`。每一行对应一个类别。`slides` 存放从 0 开始的切片下标，`numbers` 存放从 1 开始的片内图块编号。因此，定位图块需要同时知道 `image_id` 和 `tile_number`。

随机数生成器使用种子 42，按类别依次进行无放回抽样。抽样时先留出验证图块，保存时将其放在最后 1,000 列。三档训练集按顺序嵌套，均使用同一组验证图块。

| 用途 | Python 列切片 | 每类 | 12 类总计 |
|---|---|---:|---:|
| 小训练集 | `[:, :5000]` | 5,000 | 60,000 |
| 中训练集 | `[:, :10000]` | 10,000 | 120,000 |
| 大训练集 | `[:, :20000]` | 20,000 | 240,000 |
| 内部验证 | `[:, 20000:]` | 1,000 | 12,000 |

**实例**

用下面的只读示例追溯第 0 类的第一个训练图块。程序按列编号，先沿 y 方向递增。图块左上角的像素坐标从 0 开始。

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

预期输出 `W32 310788000 109453 (12240, 17100)`。

对应原图 (`data/Raw_images/Development/W32/W32-1-1-A.04_s017_i310788000_HE.jpg`) · 对应蒙版 (`data/Raw_images/Development/W32/W32-1-1-A.04_s017_i310788000_anno.jpg`)

<a id="main"></a>

## 3. 主实验的 15 个脚本

[主实验目录](script/) · 预训练权重 (`data/weights/`) · [六个主模型及各自的配置](../02_Trained_Models/README_zh.md)

主实验将 ResNet-18 和 ResNet-101 分别用于三档训练集，共得到六个模型。每次先冻结主干参数，只更新分类层，再解冻全部参数进行微调。ResNet-18 两阶段分别训练 2 和 20 轮，ResNet-101 分别训练 5 和 40 轮。下列脚本按用途排列，部分文件供其他脚本调用。

### 3.1 图像处理、打标和抽样

| 脚本 | 说明 |
|---|---|
| [`paths.py`](script/paths.py) | 定位 01–04 目录及独立的复跑输出目录。 |
| [`archive.py`](script/archive.py) | 检查八个检查点、图像和预测路径，用 `data/cohort/final_selection/cache_index.csv` 对应路径变更前后的网格校验值。 |
| [`tiles.py`](script/tiles.py) | 校验图像、读取蒙版中心点颜色，结合病例亚型生成标签。在每个 H&E 图块的中心及四个四分点质控，按编号提取 JPEG 图块。 |
| [`sampling.py`](script/sampling.py) | 按类别随机抽样，生成切片下标和图块编号，核对编号、标签、重复项及质控状态。 |
| [`train_inputs.py`](script/train_inputs.py) | 按抽样索引加载图块，缩放至 32 × 32 像素并按通道标准化。训练时随机水平、垂直翻转。 |
| [`extra_qc.py`](script/extra_qc.py) | 读写 CSV，按最终切片清单核对额外质控标记。 |

### 3.2 模型训练

| 脚本 | 说明 |
|---|---|
| [`cohort.py`](script/cohort.py) | 核验 93 张切片的分组、换片及追加记录和开发组抽样索引。单独训练每类 20,000 个图块的 ResNet-101 时，使用[最终模型配置](../02_Trained_Models/resnet101_20000/config.json)核对参数。 |
| [`train.py`](script/train.py) | 建立 12 分类网络，执行两阶段训练与内部验证，保存逐轮准确率、交叉熵和模型检查点。 |
| [`train_remaining.py`](script/train_remaining.py) | 按共享抽样索引训练六个主模型。已在复跑目录完成的组会跳过。 |

### 3.3 整片预测、空间投票与导出

| 脚本 | 说明 |
|---|---|
| [`evaluate_holdout.py`](script/evaluate_holdout.py) | 准备整片图块并执行推理。函数 `smooth()` 交替使用 3 × 3、5 × 5 邻域，循环三次，共六轮空间投票。 |
| [`review_evaluate.py`](script/review_evaluate.py) | 加载检查点，按原坐标保存投票前后预测，并按切片、患者和类别汇总指标。 |
| [`eval_remaining.py`](script/eval_remaining.py) | 默认使用 03 中的六模型预测缓存，核对逐片、患者及分组结果。可明确选择重新推理。 |
| [`holdout_report.py`](script/holdout_report.py) | 计算混淆矩阵、准确率及逐类指标。独立运行时汇总留出组缓存。 |
| [`export_holdout.py`](script/export_holdout.py) | 从留出组归档缓存导出 ResNet-101 每类 5,000 组的预测图与计数，保存在新的输出目录。 |
| [`export_tile_predictions.py`](script/export_tile_predictions.py) | 逐片导出图块坐标、类别、抽样用途及各模型投票前后预测，生成元数据、颜色表和模型索引。 |

<a id="comparison"></a>

## 4. 补充实验 · 训练策略比较（表 S12）

[experiments/m5_5_r101_20k/](experiments/m5_5_r101_20k/) 用于比较训练策略。三组使用相同的 ResNet-101 架构、ImageNet 初始化权重、每类 20,000 个训练图块和 1,000 个内部验证图块。每种策略以种子 42 训练一次。三个检查点均可从 [S12 索引](../02_Trained_Models/S12/models.csv) 定位。

| 策略 | 训练方式 | S12 比较轮次 |
|---|---|---:|
| `head_only` | 冻结主干参数，只训练分类层。批归一化运行统计量仍会更新。 | 45 |
| `full_from_start` | 从第 1 轮开始更新全部网络参数。 | 40 |
| `two_stage` | 先训练分类层 5 轮，再全量微调 40 轮。 | 45 |

**第 40 轮的选择依据**　对照训练原计划均为 45 轮。为使直接全量微调与两阶段模型都经历 40 轮全网络更新，事后选取直接全量微调的第 40 轮检查点。另两组保留内部验证选出的第 45 轮检查点。比较的是这三次训练的指定轮次，不能据此判断重复训练的稳定性。

### 4.1 输入副本及训练记录

| 位置 | 说明 |
|---|---|
| data/tiles/ (`experiments/m5_5_r101_20k/data/tiles/`) · data/weights/ (`experiments/m5_5_r101_20k/data/weights/`) | 75 张开发片的索引及 ResNet-101 初始化权重。对照程序按独立路径读取并校验这些副本。 |
| frozen/ (`experiments/m5_5_r101_20k/frozen/`) | `development.json` 固定 75 张开发片，`plan.json` 和 `indices.npz` 保存抽样方案及位置。S12 通过校验值核对主实验的最终 93 张切片清单 (`data/cohort/final_selection/samples.csv`)。 |
| frozen/checksums.json (`experiments/m5_5_r101_20k/frozen/checksums.json`) | 记录对照实验输入和核心代码的校验值。同目录的 `config.json`、`history.csv`、`complete.json` 来自两阶段基准模型。 |

### 4.2 补充实验的 7 个脚本

| 脚本 | 说明 |
|---|---|
| [`run.py`](experiments/m5_5_r101_20k/run.py) | 核验固定输入，训练仅分类层和直接全量微调两组，合并三组训练与验证曲线数据。 |
| [`audit_validation.py`](experiments/m5_5_r101_20k/audit_validation.py) | 用已保存的权重重新推理 12,000 个验证图块，核对准确率、交叉熵及最大单块损失占比。 |
| [`compare_holdout.py`](experiments/m5_5_r101_20k/compare_holdout.py) | 对相同的 4 名留出患者应用一致的空间投票规则，比较三组投票前后结果。 |
| [`audit_epoch40.py`](experiments/m5_5_r101_20k/audit_epoch40.py) | 复算直接全量微调第 40 轮的内部验证指标，并和另两组第 45 轮的记录汇总。 |
| [`compare_epoch40.py`](experiments/m5_5_r101_20k/compare_epoch40.py) | 默认从归档缓存核对三个指定轮次在 18 张留出片上的指标，添加 `--infer` 可用模型重新推理。 |
| [`report_epoch40.py`](experiments/m5_5_r101_20k/report_epoch40.py) | 核对三组检查点和评价记录，汇总 `comparison.csv` 并绘制验证准确率与损失曲线。 |
| [`export_validation_logits.py`](experiments/m5_5_r101_20k/export_validation_logits.py) | 对每个检查点导出每图块的 12 个原始输出值、预测类别和交叉熵，生成 Data S12 的第 11 份 CSV。 |

### 4.3 补充实验的 6 个核心文件

[core/](experiments/m5_5_r101_20k/core/) 保存策略对照的固定模块，由 `run.py` 设置图像及输出目录。请通过本节列出的上层脚本运行。

| 脚本 | 说明 |
|---|---|
| [`__init__.py`](experiments/m5_5_r101_20k/core/__init__.py) | 空文件，标识可导入的 Python 包。 |
| [`paths.py`](experiments/m5_5_r101_20k/core/paths.py) | 定义补充实验内部的图块索引及预训练权重路径。 |
| [`tiles.py`](experiments/m5_5_r101_20k/core/tiles.py) | 读取切片标签、质控掩码和原始图块，沿用主实验的编号规则。 |
| [`sampling.py`](experiments/m5_5_r101_20k/core/sampling.py) | 校验固定抽样清单中的编号、类别与质控结果，保证三组使用相同位置。 |
| [`train_inputs.py`](experiments/m5_5_r101_20k/core/train_inputs.py) | 按共享索引构建 32 × 32 输入，复用相同的标准化和训练增强步骤。 |
| [`train.py`](experiments/m5_5_r101_20k/core/train.py) | 针对两个对照组设置可训练参数，保存模型权重、参数清单和训练日志。 |

<a id="statistics"></a>

## 5. 结果统计的 2 个脚本

[paper/paperdata/Tile_results/code/](paper/paperdata/Tile_results/code/) 读取逐图块预测数据，按模型、队列和投票阶段分开统计。先用 `extract.py` 汇总计数，再用 `summarize.py` 生成表 S5–S11 的数值结果。

| 脚本 | 说明 |
|---|---|
| [`extract.py`](paper/paperdata/Tile_results/code/extract.py) | 校验逐片 CSV 和文件摘要，按参考类别、预测类别、抽样用途及处理阶段累计计数，生成统计缓存。 |
| [`summarize.py`](paper/paperdata/Tile_results/code/summarize.py) | 计算准确率、逐类指标、宏平均及患者级区间估计，输出混淆矩阵、CT 检测、患者投票和池化前后差异。 |

**两种投票**　空间投票在单张切片的邻域中更新图块标签。患者级亚型投票汇总同一患者所有预测为 CT 的图块，包含误报，按四个亚型的预测数量判定。并列最高或未检出 CT 时单独标记。各亚型的精确率只用于评价。

<a id="checks"></a>

## 6. 读取与复核

下载脚本按归档校验值核对原始文件。数据包提供标签、排除掩码和抽样位置。缓存头仍保留原网格的校验值。读取预测时同时核对模型、网格校验值和实际标签。

在 `01_Code_and_Raw_Data/` 下运行以下只读示例，可读取最终队列、核验六个模型与共享抽样索引的关联，并取得第一张切片的标签。此示例使用 Python、NumPy、OpenCV 和 Pillow，无需启动训练。

```python
from script import eval_remaining as er, review_evaluate as rv, tiles

rows, roles = er.cohort()
models = {name: rv.configuration(name, er.v.INDEX) for name in er.RUNS}
assert len(rows) == 93 and len(models) == 6
first_label_grid = tiles.read_labels(rows[0])
```

完整命令和输入输出路径见[根目录说明](../README_zh.md)。原始预测在 [03_Results](../03_Results/README_zh.md)，策略对照权重在 [02_Trained_Models/S12](../02_Trained_Models/S12/models.csv)。
