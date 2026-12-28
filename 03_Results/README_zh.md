# 图块预测与评价结果

[English](README.md)

以下数据路径在恢复 `03_Result_Index.zip + 03_Development.zip + 03_Holdout.zip` 后使用。安装与校验命令见[项目说明](../README_zh.md)。

打开切片索引 (`Tile_index.xlsx`)，点击 **Open CSV** 查看单张切片。每份 CSV 同时包含六个主模型池化前后的预测结果。`metadata.csv` 中的路径均从当前目录开始，切片顺序与索引一致。

| 分组 | 患者 | 切片 | 合格图块 | 主模型预测缓存 |
|---|---:|---:|---:|---:|
| 开发组 (`Development/`) | 16 | 75 | 9,368,698 | 450 |
| 探索性留出组 (`Holdout/`) | 4 | 18 | 2,289,503 | 108 |
| 合计 | 20 | 93 | 11,658,201 | 558 |

开发组整片评价包含训练和内部验证所用图块。留出组包括 W13、W21、W27、W48。两组都来自 Ivy GAP。留出组的选片过程参考了早期预测结果，因此按探索性分析解读。

## 查找逐图块预测

- 切片 CSV 示例 (`Development/W1/W1-1-2-E.1.01_s017_i292324314.csv`)。用切片的 `image_id` 和从 1 开始的 `tile_number` 可关联 [Data S3](../04_Supplementary_Materials/Data_S3_Tile_IDs/)。各档抽样用途列区分训练、内部验证、未抽样、留出和排除位置。
- 模型索引 (`models.csv`)。前缀如 `R101_20k` 表示网络结构和每类训练图块数。`_raw` 为原始预测，`_pool` 为池化后预测，`_ok` 表示预测是否与 `reference_12` 完全一致。排除位置的预测留空。
- 蒙版颜色表 (`mask_palette.csv`) 给出原始颜色与组织区域的对应关系。类别编号、网格坐标和质控掩码见[原始数据说明](../01_Code_and_Raw_Data/README_zh.md#npz)。

## 预测缓存与统计结果

每位患者目录中，每张切片有一份 CSV。六个主模型的缓存按 `predictions/<训练组>/<图像ID>.npz` 保存。`labels` 为参考标签，`raw_12` 为原始预测，`pooled_12` 为六轮空间投票后的预测。参考标签为负数的位置不参与统计。评价记录 (`protocol.json`) 和缓存中的 `source` 保留原实验的校验值。网格校验对照表 (`../01_Code_and_Raw_Data/data/cohort/final_selection/cache_index.csv`) 对应原网格和提交版网格。脚本在包内校验路径变化前后的两组记录。

开发组统计 (`Development/Statistics/`)与留出组统计 (`Holdout/Statistics/`)分别保存表 S5–S11 对应的数值结果。各自的 `evaluation/` 子目录包含六个模型的汇总、逐患者、逐切片、逐类别结果和混淆矩阵。其中 `rawdata` 表示开发组，`LOPO` 表示固定留出组。两组共用根目录的 `models.csv`。

## 训练策略补充实验

每位留出患者目录下的 `S12/` 保存两组额外预测，分别为仅训练分类层第 45 轮、直接全量微调第 40 轮。两阶段基准复用主实验 `resnet101_20000` 第 45 轮的预测。验证图块的原始 logits 和三组对比统计见 [Data S12](../04_Supplementary_Materials/Data_S12_Training_strategies/)。

逐片 CSV 和预测缓存按原文件复制。切片索引和元数据路径已适配分组目录。统计表按组拆分，指标数值不变。[统计脚本](../01_Code_and_Raw_Data/paper/paperdata/Tile_results/code/) 可将本目录作为预测数据输入。
