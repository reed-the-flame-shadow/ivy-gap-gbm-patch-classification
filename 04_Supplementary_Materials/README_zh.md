# 补充材料

[English](README.md)

以下数据路径在恢复 `04_Supplement.zip` 后使用。安装与校验命令见[项目说明](../README_zh.md)。

解压 `04_Supplement.zip` 后，可在本目录查看 12 份补充表和两套配套数据。

| 表号 | 内容 |
|---|---|
| S1 (`Table_S1_Patient_characteristics.xlsx`)、S2 (`Table_S2_Annotation_and_label_rules.xlsx`) | 患者基线特征、注释和标签规则 |
| S3 (`Table_S3_Tile_sampling.xlsx`)、S4 (`Table_S4_Training_parameters.xlsx`) | 图块抽样、训练参数 |
| S5 (`Table_S5_Model_performance.xlsx`)、S6 (`Table_S6_Patient_estimates.xlsx`) | 模型性能、患者级统计 |
| S7 (`Table_S7_Class_metrics.xlsx`)、S8 (`Table_S8_Confusion_matrices.xlsx`) | 各类别指标、混淆矩阵 |
| S9 (`Table_S9_CT_and_case_votes.xlsx`)、S10 (`Table_S10_Paired_changes.xlsx`) | CT 检出、患者亚型投票、配对变化 |
| S11 (`Table_S11_Section_results.xlsx`)、S12 (`Table_S12_Training_strategies.xlsx`) | 逐切片结果、训练策略比较 |

Data S3 (`Data_S3_Tile_IDs/README.txt`) 包含 252,000 个不同图块的编号、抽样索引、六组训练记录和核验脚本。Data S12 (`Data_S12_Training_strategies/README.md`) 包含 11 份 CSV 和核验脚本，其中 36,000 条验证预测来自三种策略对同一组 12,000 个验证图块的识别。

[逐图块预测与预测图缓存](../03_Results/README_zh.md) 按分组和患者归档。
