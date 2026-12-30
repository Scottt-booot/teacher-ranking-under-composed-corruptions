# 组合图像退化条件下，教师模型的性能排名能否在知识蒸馏后得以保持？

[English](README.md) · **简体中文**

Yunfan Cui · Shangwen Pei · Hengyi Xiang · Hengrui Zhang

[![Reproduction](https://github.com/Scottt-booot/teacher-ranking-under-composed-corruptions/actions/workflows/verify.yml/badge.svg?branch=main)](https://github.com/Scottt-booot/teacher-ranking-under-composed-corruptions/actions/workflows/verify.yml)
[![Python](https://img.shields.io/badge/Python-3.12%2B-35648a)](requirements-analysis.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-training-b74222)](src/experiment)
[![Code](https://img.shields.io/badge/Code-MIT-006f63)](LICENSE)
[![Research](https://img.shields.io/badge/Research-CC%20BY%204.0-365ca1)](LICENSE-CC-BY-4.0)

[研究报告（PDF）](paper/report.pdf) · [补充分析](supplementary/README.md) · [实验结果](results/tables/a2.md) · [快速开始](#快速开始) · [作者贡献](#作者贡献)

**在干净图像上，两个蒸馏学生模型的准确率均高于仅使用真实标签训练的学生模型。在有序组合退化条件下，仅使用真实标签训练的学生模型在两个数据集上均取得了最高的平均准确率。**

在每个随机种子下，我们使用完全相同的图像视图训练三个 ResNet-20 学生模型。**CE** 仅使用真实类别标签。**A** 和 **AR** 还分别接受两个 PreActResNet-18 教师模型的监督。这两个教师分别采用 AugMix 和 AugMix + RLAT 训练，在蒸馏期间参数保持冻结。

## 主要发现

- **蒸馏带来的准确率增益由正转负。** 在 CIFAR-10.1 上，AR 在干净图像上领先 CE 2.35 个百分点（pp），在有序组合退化下则落后 2.42 个百分点。从干净图像到有序组合退化，AR 相对 CE 的准确率增益在 CIFAR-10.1 上变化了 **−4.77 pp**，在 CIFAR-10 测试集上变化了 **−3.97 pp**。
- **AR 保留了更多 CE 原本正确的分类决策。** 在有序组合退化下，AR 相比 A 引入的新错误更少。在 CIFAR-10.1 和 CIFAR-10 测试集上，新增错误的减少分别占 AR 相对 A 净准确率优势的 **82.4%** 和 **88.2%**。

![上图展示两个数据集上 AR 与 CE 的准确率差如何由正转负。下图将 AR 相对 A 的净优势分解为减少的新增错误与额外纠正的错误。](supplementary/findings.png)

报告完成后的[补充分析](supplementary/README.md)增加了对上述增益变化的配对估计，并将决策分解扩展至 CIFAR-10 测试集。区间估计基于固定模型权重下的 2,000 次图像级 Bootstrap 重采样。原[技术报告](paper/report.pdf)保持不变。

## 实验设计

![每个随机种子对应三个训练条件匹配的学生模型。选定检查点后，使用固定权重在两个图像数据集上评估。](supplementary/design.png)

每个学生模型在训练时都接触干净图像视图和单一退化视图。我们在验证集上使用同样两类条件选择模型检查点，随后测试两组退化操作的正反两种执行顺序。一组为高斯噪声与 JPEG 压缩，另一组为运动模糊与像素化。共评估 25 种条件，包括 1 种干净条件、12 种单一退化条件和 12 种有序组合退化条件。

[训练方案](docs/experimental_design.md) · [检查点选择记录](results/training/runs.csv)

## 跨数据集实验结果

| 数据集 | 输入条件 | CE | A | AR | AR − CE |
|---|---|---:|---:|---:|---:|
| CIFAR-10.1 | 干净图像 | 82.45% | **85.53%** | 84.80% | +2.35 pp |
| CIFAR-10.1 | 有序组合退化 | **69.61%** | 63.70% | 67.19% | −2.42 pp |
| CIFAR-10 测试集 | 干净图像 | 91.61% | **92.92%** | 92.66% | +1.05 pp |
| CIFAR-10 测试集 | 有序组合退化 | **82.07%** | 75.87% | 79.16% | −2.92 pp |

两个数据集均使用相同的九个模型检查点。所有差值均由未经四舍五入的准确率计算得到。[各类条件的完整结果及不同训练运行之间的标准差](results/tables/a2.md)

### 哪些分类决策构成了性能差距？

在 CIFAR-10.1 的有序组合退化条件下，AR 比 A **多做出 2,515 次正确分类**。其中，AR 多纠正了 443 次 CE 的分类错误，并在 CE 原本分类正确的样本上少引入了 2,072 次错误。在 CIFAR-10 测试集上，对应的两项差值分别为 1,396 次和 10,450 次。[决策计数与区间估计](supplementary/estimates.csv)

### 性能排名与退化顺序

在 CIFAR-10.1 上，满足纳入条件的 **12 种有序组合退化中有 11 种**保持了教师模型的性能排名。所有满足纳入条件的教师性能差距均有利于 AR 教师。在 24 种退化条件下，教师模型间的准确率差与学生模型间的准确率差呈正相关（Spearman ρ = 0.860）。

在高斯噪声和 JPEG 压缩均取最高测试强度时，先加噪声再压缩，AR 领先 A **3.22 pp**。先压缩再加噪声，AR 领先 A **8.48 pp**。按未经四舍五入的数值计算，领先幅度变化了 **5.27 pp**。这项探索性比较衡量的是模型间相对差距随操作顺序的变化。

![教师和学生各自的正向与反向顺序下准确率差距之差，误差线表示基于原始图像配对的区间。](figures/2_order.png)

<details>
<summary>更多研究图表与数据</summary>

[教师与学生的性能差距](figures/1_gaps.png) · [分类决策计数](figures/3_events.png) · [CE 基线](figures/4_baseline.png) · [置信度校准](figures/5_calibration.png) · [匹配检查点评估](figures/6_cross_dataset.png) · [数据字典](docs/results_guide.md)

</details>

## 快速开始

在已安装 Python 3.12 或更高版本及 NumPy 的环境中，从仓库根目录运行以下命令，即可在 CPU 上核验主要结果、文件来源记录和补充分析估计值。两条命令均可离线执行，无需下载模型权重或数据集。

~~~sh
python scripts/verify_results.py
python scripts/verify_provenance.py
~~~

如需在新环境中重新生成表格和图形，并运行统计模块的测试，请执行以下命令。

~~~sh
python -m pip install -r requirements-analysis.txt
python scripts/rebuild.py
python scripts/verify_provenance.py
python scripts/supplement_figures.py
python -m unittest discover -s src/statistics
~~~

生成的文件保存在 `build/`。核验脚本会检查发布文件的字节完整性、九次模型检查点选择、450 个学生模型评估单元的正确分类计数，以及 12 个配对区间。请使用未经本地修改的仓库副本。

[训练与推理说明](docs/reproduction.md) · [持续集成工作流](.github/workflows/verify.yml)

## 仓库目录

| 路径 | 内容 |
|---|---|
| [src/experiment](src/experiment) · [src/statistics](src/statistics) | PyTorch 训练与评估、配对统计推断及测试 |
| [scripts](scripts) · [supplementary](supplementary) | 结果复算工具及报告完成后的补充分析 |
| [results](results) · [figures](figures) | 压缩存储的决策数组、归档表格、曲线和统计图 |
| [checkpoints](checkpoints) · [docs](docs) | 模型权重哈希值、研究方法、文件来源及结果解读 |

## 研究开发与团队协作

四位成员在私有课程仓库的八个分支上开展协作。团队从 **94 个与课题相关的非合并提交**和 **5 个拉取请求（PR）**中选取 32 个里程碑，整理成研究开发档案。公开仓库的 Git 历史始于研究成果的整合发布。

[研究时间线](docs/collaboration/research_timeline.md) · [开发记录](docs/collaboration/development_records.csv) · [PR 处理与成果采用情况](docs/collaboration/pull_requests.md) · [独立核验](docs/collaboration/verification_history.md)

在 38 份研究 CSV 文件中，35 份与团队原始文件逐字节一致，2 份经过发布整理，另有 1 份来自补充分析。[协作档案](docs/collaboration/README.md)说明了哪些核验可由读者独立重复，哪些依赖私有记录。

## 作者贡献

| 成员 | 工作职责及相关证据 |
|---|---|
| [Yunfan Cui](https://github.com/fan-1-cui) | 使用两个随机种子训练六个学生模型，核查训练连续性，并交付[匹配的测试预测及检查点映射记录](results/cross_dataset/inputs.csv)。 |
| [Shangwen Pei](https://github.com/Scottt-booot) | 协调研究工作，整合[共享训练流程](src/experiment)，开发[跨随机种子统计分析工具](src/statistics)，分解分类错误并整合两个数据集的结果。负责维护公开发布的研究成果及[补充分析](supplementary/README.md)。 |
| [Hengyi Xiang](https://github.com/hengyixiang1506-star) | 独立核查训练和评估记录，复算有序组合退化下的分类决策计数，并[抽查一项测试集对比结果](results/verification/spotcheck.json)。 |
| [Hengrui Zhang](https://github.com/Hengrui-bot) | 参与学生模型架构实现和早期分析，完成随机种子 42 的训练，实现[评估流程](src/experiment/dda_eval.py)，并核查[九次训练记录](results/training)。 |

[各成员贡献及对应证据](docs/collaboration/contribution_evidence.md) · [文件来源清单](docs/collaboration/artifact_provenance.csv)

## 研究范围与局限性

本研究在一种学生模型架构和固定训练预算下比较了两个教师模型。两个数据集均使用相同的合成退化生成器。错误分解属于描述性分析，现有比较无法单独识别 RLAT 的因果效应。基于图像重采样的区间未计入重新训练带来的变异。

[实验依据及其局限](docs/limitations.md) · [作者贡献与资料来源](docs/contributions.md)

## 许可协议

版权所有 © 2026 Yunfan Cui、Shangwen Pei、Hengyi Xiang 和 Hengrui Zhang。各项原创材料分别适用下列许可协议。

| 项目原创材料 | 许可协议 |
|---|---|
| `src/`、`scripts/` 和 `.github/workflows/` 中的软件，包括测试、代码注释、依赖说明及配置文件 | [MIT](LICENSE) |
| 研究报告、图表、`supplementary/` 中的材料、README、`docs/`、引用元数据及检查点说明文档 | [CC BY 4.0](LICENSE-CC-BY-4.0) |
| 团队在 `results/` 和 `checkpoints/` 中生成的全部实验数据及汇编，包括逐图像衍生测量值、训练记录、表格及清单 | [CC BY 4.0](LICENSE-CC-BY-4.0) |

上述授权仅涵盖作者拥有的权利。第三方软件、数据集、预训练权重、字体及其他外部材料沿用各自的许可条款，详见[第三方声明](THIRD_PARTY_NOTICES.md)。本仓库不包含数据集图像或模型权重。

## 署名与引用

再分发软件时，请保留 [LICENSE](LICENSE) 中的版权声明及许可声明。使用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 授权的材料时，请注明作者，提供来源和许可协议链接，保留适用的声明，并说明所做的修改。建议采用以下署名格式。

> Yunfan Cui, Shangwen Pei, Hengyi Xiang and Hengrui Zhang (2026). [Does Teacher Ranking Survive Distillation under Composed Image Corruptions?](https://github.com/Scottt-booot/teacher-ranking-under-composed-corruptions) [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

学术引用请参阅 [CITATION.cff](CITATION.cff)。
