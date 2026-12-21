# CellDFR · 发现、证伪与修正

[English](README.md) · [项目主页](https://limengran98.github.io/CellDFR/) · [快速开始](#快速开始) · [数据准备](docs/DATA.md) · [实验流程](docs/WORKFLOW.md) · [已有分数](revision/README.md)

**当模型更准确地预测细胞响应时，智能体认为起作用的生物学信息，究竟贡献了多少？**

CellDFR 将模型开发和设计解释的检验放在同一套流程中。**[CellScientist](cellscientist/)** 根据执行错误和验证结果搜索预测模型。**[CellAudit](cellaudit/)** 追踪指定输入在代码中的传递路径，固定训练好的模型与实测响应，替换该输入。模型修正后，CellDFR 在相同样本上执行相同替换，比较修正前后的预测表现。

![CellDFR 的模型开发、输入检验与修正前后配对比较](docs/overview.svg)

## 快速开始

使用 Python 3.10 或更高版本。检查[仓库中已有的分数汇总](revision/README.md)只需 Python 标准库。

```bash
git clone https://github.com/limengran98/CellDFR.git
cd CellDFR
python -m celldfr scores
```

### 运行 CPU 示例

在新建的虚拟环境中，进入克隆得到的目录后安装并运行。

```bash
python -m pip install -e .
python -m celldfr demo --output outputs/demo
```

示例使用合成数据，在 CPU 上运行，无需实验文件、GPU 或模型服务密钥。初始模型只使用未处理细胞的特征。CellScientist 根据训练集上的预测误差拟合修正方案，在验证集上选择方案。CellAudit 再用另外 64 个样本检验两个版本。

打开 `outputs/demo/summary.json`，查看 `paired_audit` 下的结果。也可以直接读取保存的两个模型，重新执行比较，无需再次训练。

```bash
python -m celldfr compare --source outputs/demo/predictor.py \
  --before outputs/demo/before.pt --after outputs/demo/model.pt \
  --normalizer outputs/demo/normalizer.npz --data outputs/demo/query.npz \
  --maps 32 --seed 41 --output outputs/demo/paired.json
```

### 怎么读结果

| 想知道什么 | 输出字段 | 怎么解读 |
|---|---|---|
| 有多少样本可以比较？ | `matched_samples`、`coverage` | 替换前后，未处理细胞特征和剂量相同，化合物指纹不同。 |
| 换掉化合物后，预测变了吗？ | `prediction_rms_change` | 为零表示本次替换没有改变预测。 |
| 正确的化合物信息有帮助吗？ | `compound_mse_increase` | 在可匹配样本中，用替换后的均方误差减去正确输入下的均方误差。正值表示正确输入让预测更准。 |
| 修正后，正确化合物的贡献增加了吗？ | `change_in_compound_contribution` | 用修正后模型的上述误差增量减去原始模型的误差增量。 |
| 整体预测误差降低了吗？ | `change_in_full_sample_mse` | 使用全部样本和正确输入，用修正后的均方误差减去修正前的均方误差。负值表示误差下降。 |

整个比较过程中，实测响应保持不变。两份结果的 `replacement_sha256` 可用于核对替换对象是否一致。没有可匹配样本时，贡献记为 `null`。32 组替换是对同一个模型的重复测量。示例只演示计算方法，数值来自合成数据。

## 实验与数据

| 数据 | 科学问题 | 仓库提供的内容 |
|---|---|---|
| **BBBC047** · 大规模化合物筛选 | 预测细胞形态与基因表达时，注意力模型是否使用了化合物结构？ | [模型源代码](programs/bbbc047/predictor.py)。提供测量数据后，可训练、修正和配对审计。 |
| **BBBC036** · BBBC047 中具有已知生物活性的化合物子集 | 换一个模型，在活性化合物子集上修正后会怎样？ | [模型源代码](programs/bbbc036/predictor.py)和相同的[训练与评估流程](docs/WORKFLOW.md)。 |
| **LINCS–Pilot1 和 LKCP** · 化学扰动 | 化合物结构和剂量各贡献了多少？ | 从[已有结果](revision/README.md)重新统计超过阈值的模型数，核对各项贡献之和。 |
| **Norman CRISPRa** · 成对激活基因 | 一起替换基因组合和对应的单基因响应，预测怎样变化？ | 比较[已记录的分数](revision/norman_reported.csv)，也可以核查自行提供的替换结果。 |

两个化合物筛选数据集存在重叠。LINCS、LKCP 和 Norman 分析只使用模型搜索阶段的结果，未应用化合物修正。仓库提供两项 BBBC 筛选的模型代码，以及其余任务的分数汇总。训练或回放筛选实验需要另行提供测量文件或配套权重。仓库未包含原始训练记录。

## 按用途选择入口

```bash
python -m celldfr validate
python -m celldfr cellscientist --help
python -m celldfr cellaudit --help
python -m unittest discover -s tests -v
```

- **运行真实数据实验**。先按[数据说明](docs/DATA.md)准备文件，再按[工作流程](docs/WORKFLOW.md)训练和修正。未放入数据时，相应检查会显示 `false`。只有智能体自主搜索模型时才需要连接模型服务。
- **检查模型设计**。对照 [BBBC047 注意力层](programs/bbbc047/predictor.py)和[代码检查器](cellaudit/deterministic_claim_checker.py)。只有一个键时，注意力权重恒为 1，改变查询向量无法改变权重。[测试用例](tests/test_cellscientist.py)进一步固定细胞特征和剂量，检查整个模型的输出。
- **只核查已有分数**。在源码目录中执行 `python -m celldfr scores`，仅需 Python 标准库。输入格式与计算方法见[分析说明](revision/README.md)。
- **比较不同模型搜索方式**。参见[搜索设置](docs/DISCOVERY.md)、[审计规则](docs/METHOD_CONTRACT.md)和[复现说明](docs/REPRODUCIBILITY.md)。

`python -m celldfr cellscientist` 与 `python -m celldfr cellaudit` 共用[任务定义](configs/tasks.json)。请将模型源代码、修正前后的权重和对应的标准化参数一起保存。只加载可信来源的程序和权重。

## 许可

代码采用 [MIT 许可证](LICENSE)。各数据集的权利归相应提供方所有。
