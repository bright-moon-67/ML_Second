# GTSRB 实验一与实验二

结果见 [实验记录](../02_docs/实验一与实验二结果.md)。原有二分类示例保留。这次的正式数据由下列四个脚本产生，训练不需要另行安装 LAMDA-SSL。

## 在项目根目录复现

本机使用 Conda 的 SSL 环境，Python 3.7.9、PyTorch 1.10.1+cu113、NumPy 1.19.2、Pillow 8.4.0、scikit-learn 1.0.2、Matplotlib 3.5.0。图中使用 Windows 微软雅黑。使用其他设备或库版本可能出现浮点差异。

```powershell
conda activate SSL
python 01_code/prepare_gtsrb.py
python 01_code/run_gtsrb.py --smoke
python 01_code/run_gtsrb.py
python 01_code/verify_gtsrb.py
python 01_code/summarize_gtsrb.py
```

- 数据准备读取两个 GTSRB 文件夹，按 SHA-256 排除与 Test 重叠的整条训练轨迹。不会修改原始图片。
- `--smoke` 每种组合在第一档跑 30 步，只检查训练，不评估测试集。正式训练可用 `--task 2` 或 `--task 43` 选择任务，用 `--method CNN`、`--method FlexMatch` 或 `--method PseudoLabel` 选择方法。原主实验中 PseudoLabel 用于二分类，43 分类的 PseudoLabel 由拓展脚本运行。
- 正式训练按 `metrics.json` 是否存在续跑。现有 99 组都已完成，再运行会跳过。若需从头重训，先备份或改名现有 `03_results` 文件夹，再从准备数据开始，避免混用两批结果。仅复核时直接执行最后两行。
- 训练脚本只向训练函数传入已标注的图和标签以及无标签图。CNN 无法访问无标签池。弱增强、标签批次和初始化按种子固定。FlexMatch 阈值预热参照本地 [FlexMatch.py](../LAMDA-SSL/LAMDA_SSL/Algorithm/Classification/FlexMatch.py)，单视图基线参照 [PseudoLabel.py](../LAMDA-SSL/LAMDA_SSL/Algorithm/Classification/PseudoLabel.py)。

## 查找结果

`03_results/2` 与 `03_results/43` 各含以下文件。

| 文件 | 用途 |
|---|---|
| audit.json、manifest.csv | 数据集统计、类别顺序、训练图与测试图的索引、路径和哈希。excluded 为从 Train 排除的图 |
| images.npz | 按清单索引排列的缩放图像与标签，可重新生成 |
| labels.csv | 每个种子下每类前 60 张标注候选。按 seed 筛选且 rank_in_class ≤ k 就是该档有标注集 |
| runs/k60_s2_FlexMatch/ | 示例目录，每类标注 60 张、种子 2、方法 FlexMatch |

运行目录内 `model.pt` 保存最终 EMA 权重，`metrics.json` 保存指标、时间及划分指纹，`predictions.csv` 中的 test_index 对应 manifest.csv 中 test 行的 index。混淆矩阵为真实行、预测列，二分类顺序为 0、23，43 分类顺序为 0 到 42。

`history.csv` 每行记录一步。unsupervised 为应用掩码后、乘外部权重前的批平均损失，acceptance 是实际接纳比例，后续各列按预测类别计数。CNN 中的无监督日志位用零填充，汇总表将不适用的接纳率留空。汇总表指标用 0 至 1 的比例，paired_gains.csv 中以 pp 结尾的列为百分点。train_seconds 仅计训练函数耗时，含模型初始化，首次运行还可能包含 CUDA 启动开销。

## 四项拓展实验

拓展实验按主实验的划分与初始化指纹检查配对关系，需先有主实验的缓存和结果。已保存权重时可跳过第一行训练命令。

```powershell
python 01_code/run_extensions.py
python 01_code/verify_extensions.py
python 01_code/analyze_extensions.py
python 01_code/plot_extensions.py
```

新结果保存在 `03_results/extensions`。训练和复核可加 `--task 2` 或 `--task 43`。训练还可用 `--group` 选择下列组别，默认完成全部组。每个目录中 `labeled.csv` 记录实际标注图片。原主实验的单次结果不覆盖。

| 组别 | 实验设计 | 新增训练次数 |
|---|---|---:|
| single、spread | 二分类每类 5 帧，1 块与 5 块标志，分别训练 CNN 和 FlexMatch | 20 |
| random 的 Fixed95、AcceptAll | 两种任务所有主实验档位。在 FlexMatch 中只替换无监督损失的接纳掩码，固定阈值 0.95 或全部接纳 | 74 |
| random 的 PseudoLabel | 完整 43 分类四档标注量，各 3 个种子 | 12 |
| full | 全训练池标注，按随机排列逐轮遍历，匹配主实验更新次数 | 8 |
| full20 | 43 分类全训练池标注，20 轮共 16,650 步。与 full 使用相同的前 1,600 步 | 3 |

`extensions/trials.csv` 和 `extensions/summary.csv` 包含原实验与拓展实验，source 字段区分来源。full 和 full20 的 k 留空，因为按实际类别频数使用所有训练图。`paired_by_seed.csv` 和 `paired_gains.csv` 包含逐种子差值与汇总，单位为百分点。对多样性的联合比较先分别计算两种标注策略下 FlexMatch 减 CNN 的分差，再用分散组分差减去集中组分差。`mask_agreement.csv` 逐次核对动态阈值和全部接纳的日志、测试分类及置信度。

复核脚本使用项目自行训练并保存的权重，检查清单、覆盖率、分类、置信度和独立指标。两套数据的验证记录分别是 `extensions/2/verification.json` 和 `extensions/43/verification.json`。与主实验相同，修改代码后重训建议先改名保存已有的拓展目录，避免沿用已完成标记。
