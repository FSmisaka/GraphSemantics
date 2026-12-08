# 图结构、节点特征与文本语义的预测价值

> 本文件是交给 Codex 的完整实施规范。任务包括工程实现、实验运行、结果分析、中文 LaTeX 报告撰写及 PDF 编译。以 `docs/PJ2.pdf` 为课程要求的最终依据，优先复用课程提供的数据下载与读取流程；报告版式与绘图风格参考 PJ1。不得复制参考 GIN 或原样复现本地 Zero-shot 作为提交方案。

## 1. 研究目标与总体设计

报告拟题：**图结构何时能够改善节点分类？基于节点特征、结构信息与文本语义的实证研究**。

核心问题：给定节点自身特征，图结构何时提供增量预测信息？更换语义表征后，图结构的边际收益如何变化？围绕以下三个 RQ 组织实验和报告，而非按模型逐个堆砌复现结果。

| RQ | 实验 | 待验证的认识与预期（均非既定结论） |
|---|---|---|
| RQ1：图结构是否有价值？ | E1.1 MLP / LP / GraphSAGE；E1.2 自身与邻居消融 | 节点自身特征、标签连接规律、邻居特征的独立预测能力不同；邻居单独有效不代表其增量价值大。 |
| RQ2：图结构何时有价值？ | E2.1 同配性、LI、类别连接矩阵；E2.2 随机重连 | 低同配不等于无结构信息。Roman-empire 可能 LP 较弱，但原图 GraphSAGE 优于随机图；破坏有意义的边可能降低预测性能。 |
| RQ3：语义与结构是替代还是互补？ | E3.1 Qwen3 分类；E3.2 RoBERTa / Qwen3-Embedding × MLP / GraphSAGE；E3.3 特征噪声 | 更有效的语义表征可能减少，也可能增加结构边际收益。适度特征噪声下，邻居聚合可能起到去噪作用；完全随机化后可能失去这种优势。 |
| 跨 RQ：哪些节点真正受益？ | E4 置信度分组、纠错/致错统计、文本案例 | 图结构对不同节点的影响具有异质性，整体净增益可能掩盖大量纠错与致错。 |

定义经验图增益 `Graph Gain = Perf(GraphSAGE) - Perf(MLP)`，分别对 Accuracy 和 Macro-F1 计算，以百分点（pp）报告。它是特定模型与实验协议下的性能差，并非条件互信息的估计，也不是图结构的普适因果效应。信息论解释可用 $I(Y;Z\mid X)$，其中 $X$ 是自身特征，$Z$ 是邻居聚合特征。

E1.1 与至少一个符合要求的 LLM 方案为课程必做；本项目将 E1.2、E2.1、E2.2、E3.1、E3.2、E4 设为核心研究任务，E3.3 为进阶任务。优先完成核心任务，资源允许再完成进阶实验；不得以未运行的实验充当实测结果。E4 不需要重新训练，应尽量完成。所有计划均先固定，再运行测试；不依据测试结果选择超参数、图扰动强度、LLM 模型或提示词。

## 2. 工程规范

### 2.1 目录结构

先检查当前仓库、课程附件及 PJ1；已有同功能文件可直接复用或整理到以下结构，避免平行实现。`docs/PJ2.pdf` 若尚未归档，将课程项目二原始 PDF 放到该路径。保留原始课程附件不变。

```text
.
├── SPEC.md
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── common.py              # 数据路径、随机种子、设备、统一评估协议
│   ├── mlp.py
│   ├── lp.py
│   ├── graphsage.py
│   ├── qwen3_classifier.py
│   ├── qwen3_embedding.py
│   └── experiments.py         # 诊断实验的扰动范围、运行矩阵
├── src/
│   ├── data/
│   │   ├── dataset.py         # 下载、读取、对齐、划分、缓存
│   │   └── perturb.py         # 图重连、节点特征噪声
│   ├── models/
│   │   ├── mlp.py
│   │   ├── lp.py
│   │   ├── graphsage.py
│   │   ├── qwen3_classifier.py
│   │   └── qwen3_embedding.py
│   ├── train/
│   │   ├── trainer.py         # 公用训练、验证、早停、随机种子
│   │   ├── tune.py            # 统一验证集调参入口
│   │   └── run.py             # 经典模型与受控实验运行入口
│   └── eval/
│       ├── metrics.py
│       ├── evaluate.py        # checkpoint / LP 预测及测试评估
│       ├── llm.py             # LLM 提示词评估、生成、embedding 缓存入口
│       ├── graph_analysis.py  # 同配性、LI、类别连接矩阵
│       ├── node_analysis.py   # 置信度、纠错/致错、案例
│       ├── summarize.py       # 多 seed 汇总、Graph Gain、交互效应
│       └── plot.py            # 统一画图
├── data/                     # 原始数据与基础处理缓存（不提交大文件）
├── Qwen3/                    # 本地下载的预训练权重（不提交）
├── checkpoint/               # 训练所得最佳模型（不提交）
├── results/                  # 全部实验输出、LLM embedding、图表及汇总
└── docs/
    ├── PJ2.pdf                # 原始作业要求
    └── report/
        ├── main.tex
        ├── references.bib
        └── main.pdf
```

可添加必要的空 `__init__.py`。不为每个实验复制模型、训练器或评估器。受控实验复用上述模块，通过参数区分。不得把训练、测试、绘图、报告生成全部堆入单个脚本。

### 2.2 代码风格与环境

- Python 环境必须用 `python -m venv .venv`，不使用 conda。建议 Python 3.11 或当前兼容版本；在实际环境中确认 CUDA、PyTorch、PyG 与 Transformers 兼容，记录真实版本，不预填未经验证的版本号。
- 依赖以 `torch`、`torch-geometric`、`numpy`、`scipy`、`scikit-learn`、`pandas`、`matplotlib`、`transformers`、`accelerate`、`sentence-transformers`、`huggingface-hub` 为主；只引入实际使用的包。GPU torch 安装命令按实际 CUDA 环境确定，CPU 可用于 smoke test。
- 默认单卡 GPU 全图训练，不需要邻居采样。优先使用稀疏矩阵/稀疏聚合算子，不得构造 $N\times N$ 稠密邻接矩阵。LLM 按批次推理，先做小批量显存与吞吐测试。
- 代码尽可能短、清晰、可读。不要撰写冗余注释、无意义 docstring、防御性分支、宽泛 try/except、重复参数检查、复杂注册器、基类体系或抽象工厂。不为压缩行数而牺牲正确性。
- 保留必要的断言：数据尺寸、节点 ID 对齐、划分互斥、边去重、自环、LLM 输出合法性、实验结果覆盖范围、重连度数不变。这些是实验正确性检查，不能删掉。运行失败直接抛出明确错误，不静默跳过或伪造默认值。
- 模型类只负责前向传播或冻结模型推理；训练、评估、缓存、画图与报告分别处理。核心 MLP、LP、GraphSAGE 自行实现，允许用 PyTorch/PyG 基础算子。不得调用完整现成训练方案充当实现。
- 所有模型超参数集中在 `config/<model>.py`，通用参数放 `config/common.py`，实验轴放 `config/experiments.py`。配置只声明数据，不执行训练或加载模型。格式如下：

```python
from typing import Any, Dict, List

CONFIG: Dict[str, Any] = {
    "defaults": {"hidden_dim": 128, "num_layers": 2, "lr": 0.005,
                 "dropout": 0.3, "weight_decay": 5e-4},
    "search": {"hidden_dim": [128, 256], "num_layers": [1, 2, 3],
               "lr": [0.001, 0.005, 0.01], "dropout": [0.0, 0.3, 0.5],
               "weight_decay": [0.0, 5e-4]},
}
```

所有运行保存完整 resolved config；允许命令行指定实验、数据集、设备、种子、模型规模等，覆盖项必须记录。不要在代码各处散落默认超参数。

## 3. 数据与统一实验协议

### 3.1 数据读取与对齐

实现 `src/data/dataset.py`：

- `download(dataset)`：复用 `docs/PJ2.pdf` 下载数据路径、校验及源文件；支持 `all`。
- `load_dataset(name)`：返回 PyG `Data` 或同等轻量数据对象，包含 `x, edge_index, y, train_mask, val_mask, test_mask, num_classes`，另保留 canonical `node_id`。History 保留对齐的 `title, description, label_names` 等元数据。
- `load_history_text()`：依据作者的原始节点编号/明确的映射对齐 CSV、RoBERTa 特征、标签与边；不能假设 CSV 行顺序天然正确。没有描述时使用标题及空描述，不能删节点。
- `prepare_dataset(name)`：执行统一无向化、合并重复边、保存基础数据缓存与统计；单独记录原始是否有自环。课程规定边数在 `to_undirected` 后核验；如模型需要移除自环，应在核验后记录实际使用的边数。
- `history_subset(split, size, seed)`：按固定种子无放回抽样，保存 canonical 节点编号，不随模型/提示词变化。

| 数据集 | 节点数 | 课程处理后边数（双向计数） | 特征维数 | 类别数 | 划分 |
|---|---:|---:|---:|---:|---|
| WikiCS (`wikics`) | 11,701 | 431,726 | 300 | 10 | 官方第 0 组 train_masks / val_masks、固定 test_mask；不将 stopping_masks 加入训练 |
| Roman-empire (`roman_empire`) | 22,662 | 65,854 | 300 | 18 | 官方第 0 组 |
| Books-History (`history`) | 41,551 | 503,180 | 768 | 12 | `np.random.RandomState(42).permutation(N)`，前 24,930 / 接着 8,310 / 剩余 8,311 |

History 基础特征必须为作者发布的 768 维 RoBERTa 特征，不能替换或重新计算后混入主结果。主结果默认使用原特征，不额外标准化。若有必要更改预处理，所有可比较方法必须一致，且保留原特征主结果。保存 History 类别映射及各划分的类别数量。

允许 transductive setting：完整图结构及所有节点特征可参与前向传播；监督 loss 只使用训练标签，LP 只初始化训练标签。验证标签只用于调参、选模型及早停；测试标签只能用于最终评估和已冻结方案的事后描述统计。E2.1 的全图标签统计不能用于构造边、调模型或选择实验条件。不要把标签、类别字段、邻居 ID 等混入 LLM 输入文本。

### 3.2 训练与评估

`src/train/trainer.py`：`seed_everything(seed)`、`train_epoch(...)`、`validate(...)`、`fit(...)`。MLP/GraphSAGE 输出 logits，采用 Adam + cross entropy，仅训练 mask 计算梯度；每 epoch 记录训练与验证 loss、Accuracy、Macro-F1。验证 Accuracy 最高时保存最佳 checkpoint（并列选更早 epoch）；默认最多 300 epochs，patience=50。训练指标用 eval mode 统一计算。训练结束不自动用测试集选最佳 epoch。

`src/train/tune.py`：先使用默认设置，随后单因素搜索（或少量预先定义组合），不做完整笛卡尔积；全部候选与验证成绩必须落盘。先用 seed=42 调参，再锁定每个数据集与方法的配置，用 42、43、44 三个训练 seed 正式训练。固定官方划分，训练 seed 不改变划分。LP 确定性结果可只运行一次，并标为 deterministic，不伪造随机种子方差。若资源限制只能跑单 seed，明确标注。

`src/eval/metrics.py`：`classification_metrics(y_true, y_pred, num_classes)`，统一 Accuracy 与 `f1_score(..., average="macro", labels=range(num_classes), zero_division=0)`；LLM 无效输出用 `-1` 表示，在 Accuracy 中计错、Macro-F1 中作为真实类别的漏判，不删除无效样本。返回样本数、正确数及 invalid_rate（如适用）。

`src/eval/evaluate.py`：`predict(...)`、`evaluate_split(...)`、`evaluate_run(...)`，从最佳 checkpoint 或已锁定 LP 参数产生预测，保存节点级真实标签、预测标签、置信度（如有）及指标。测试仅在验证选定后执行。至少在 History 上保存 MLP、GraphSAGE 完整训练/验证曲线和 LP 传播迭代曲线；其他数据集同样记录历史供分析。

## 4. E1 — 节点特征与图结构的价值

### 4.1 E1.1 基础模型

实现下列 3 个模型，并在所有 3 个数据集上运行。核心数学形式、配置、模型接口如下。

**MLP：`src/models/mlp.py` / `config/mlp.py`**

- `class MLP(nn.Module)`，`__init__(in_dim, hidden_dim, num_classes, num_layers, dropout)`、`forward(x)`。
- 隐藏层 Linear → ReLU → Dropout；末层 Linear 输出 logits。`num_layers` 指线性变换总层数，1 层为线性分类器。
- 不接受图输入，不使用节点 ID、邻居特征或结构统计。
- 默认和搜索范围见 §2.2；不同数据集可经验证集选择不同参数。

**LP：`src/models/lp.py` / `config/lp.py`**

- `class LabelPropagation`，`__init__(alpha, num_iters)`、`forward(edge_index, y, train_mask, num_classes)`（可设计 `__call__` 直接转发）。
- 构造无自环行归一化邻接 $P=D^{-1}A$；初始 $F^{(0)}=Y_{train}$，仅训练节点为 one-hot，其余全零。
- 采用软重启传播 $F^{(t+1)}=\alpha PF^{(t)}+(1-\alpha)Y_{train}$，不另做 hard clamping；使用 sparse matmul。
- 默认 `alpha=0.8, num_iters=50`；验证搜索 alpha ∈ {0.5,0.8,0.95,0.99}，T ∈ {10,20,50,100}。每个 alpha 只需迭代一次到最大 T，复用中间结果；按验证 Accuracy 选择。
- 迭代 T 次后 argmax；无传播信息的全零行回退训练集多数类（平局固定最小类别 ID），报告回退比例。不能以测试标签初始化或 clamp。
- 记录每次迭代的 train/val Accuracy、Macro-F1；训练标签参与传播，训练集分数不能当泛化指标。LP 无常规梯度 loss，不造 loss 曲线。

**GraphSAGE：`src/models/graphsage.py` / `config/graphsage.py`**

- `class MeanSAGELayer(nn.Module)`：`forward(x, edge_index)`，邻居均值通过 PyG 基础 `scatter(..., reduce="mean")` 或稀疏矩阵乘法实现；零度节点的聚合为零。
- `class GraphSAGE(nn.Module)`：`__init__(in_dim, hidden_dim, num_classes, num_layers, dropout)`，`forward(x, edge_index)`。每层计算 $m_i=\operatorname{mean}_{j\in N(i)}h_j$、$h'_i=W_s h_i+W_n m_i+b$；仅一份 bias。隐藏层 ReLU、Dropout，末层 logits。不额外添加自环，不做额外 L2 层归一化；如实际实现不同须在报告说明。
- 使用同一无向去重图，移除自环以免自身分支重复计入自身特征。全图训练，无需邻居采样。默认、搜索范围与 MLP 一致。
- 验证调参后的独立模型主结果与同超参数控制实验分别命名。前者比较可达到的性能，后者用于信息来源分析。

`src/train/run.py` 支持 `--experiment e11 --dataset all --model all`；LP 不创建神经网络 checkpoint，保存其最佳参数、迭代曲线和预测所需配置即可。

输出：主结果表（每数据集每模型的 Accuracy、Macro-F1、均值±标准差、训练/推理时间）、学习曲线、验证调参表、Graph Gain。

### 4.2 E1.2 自身与邻居特征消融

在所有三个数据集上构造 $Z=PX$（无自环、单跳邻居均值），使用共享的 MLP 类，固定相同的训练策略、隐藏维数、层数、随机种子。实现于 `src/train/run.py`，无需新增模型文件。

| variant | MLP 输入 |
|---|---|
| self | `[X, zeros_like(Z)]` |
| neighbor | `[zeros_like(X), Z]` |
| both | `[X, Z]` |

三种输入均为 2d 维，网络形状与名义参数量相同，便于共享初始化及控制容量；零分支无有效输入，不能声称有效容量完全相等。另保留 E1.1 d 维 MLP 作为真实 baseline。可用验证集锁定一套共同配置（默认取 E1.1 MLP 的配置），不要为每个 variant 在测试上重新挑选超参。`--experiment e12`。

只聚合一次原始特征，后续使用普通 MLP，避免多跳把中心节点自身特征传回来。计算 `both - self`、`both - neighbor`；讨论独立价值与增量价值的差异。不能用本实验直接度量互信息。输出分组柱状图及对应表格。

## 5. E2 — 图结构何时有效

### 5.1 E2.1 结构统计

`src/eval/graph_analysis.py`：

- `label_joint(edge_index, y, num_classes)`：基于有向边端点计数构造联合分布 $p_{ab}$（无向图的双向边均计入；排除自环）。
- `edge_homophily(...)`：$h=\sum_a p_{aa}$。
- `adjusted_homophily(...)`：$h_{adj}=(h-\sum_a q_a^2)/(1-\sum_a q_a^2)$，$q_a=\sum_b p_{ab}$；分母为零则记录 NA。
- `label_informativeness(...)`：$LI=I(Y_i;Y_j)/H(Y_i)$，边端点分布由上式给出；只对非零概率项求 log，熵为零时记录 NA。
- `compatibility_matrix(...)`：$C_{ab}=p_{ab}/q_a$，无该类别端点的行记为 NA。
- 同时输出节点度分布、孤立节点数、类别分布、平均度、边数。所有全图标签统计在锁定实验方案后计算，作为描述性诊断。

输出三数据集结构统计表、类别条件连接概率热力图（Roman-empire 为重点，可将三图并排）。对角线反映同类连接，非对角线反映异类连接规律。低同配性并不排除 LI 较高；三个数据集不足以支持普适相关性结论。LI 也不是邻居特征可学习信息的直接度量。

### 5.2 E2.2 保持度数的随机重连

`src/data/perturb.py` 实现 `rewire_edges(edge_index, num_nodes, strength, seed)`：

1. 将双向边转成唯一无向边 `(u,v), u<v`，无自环，维护 edge list + set。
2. 随机选择两条边 `(u,v),(a,b)`，随机端点方向后尝试替换为 `(u,b),(a,v)`；拒绝端点冲突、自环、重复边及无实际变化的交换。单次成功交换严格保持每个节点的度数。
3. 设 M 为唯一无向边数，目标成功交换次数为 `round(strength*M)`，强度 `r ∈ {0,0.25,0.5,0.75,1.0}`。按每个扰动 seed 连续运行交换并在相应成功次数保存图，形成嵌套的扰动过程；设置有限尝试上限，达不到目标时记录实际成功次数而非伪称完成。
4. 恢复双向边，断言节点度向量、边数一致且无重复、自环；记录原始边保留比例、实际尝试与成功交换次数。`r=1` 表示 M 次成功交换，不表示所有边均被替换。
5. 重连完全不读取标签或特征。缓存图，不能每 epoch 动态重新采样。

`src/train/run.py --experiment e22`：三个数据集、五个强度，使用 E1.1 原图锁定的 GraphSAGE 超参数和训练策略重新训练；MLP 不依赖图，复用相同训练 seed 的 E1.1 结果。`r=0` 直接复用 E1.1 GraphSAGE。训练 seed 42/43/44 默认与固定对应的扰动 seed 配对（如 1042/1043/1044），明确误差条综合了两类随机性，不分离估计。可追加固定训练 seed 的扰动重复作为可选稳健性实验。

输出 Accuracy、Macro-F1、Graph Gain 随 r 变化的曲线（含均值及标准差）；在最终方案确定后对每个扰动图计算 Homophily、Adjusted Homophily、LI 与原始边保留率。优先比较真实图与高度扰动图，结合 LP 结果解释 Roman-empire。

解释边界：重连改变了邻接关系，同时可能改变聚类系数、连通分量、路径等高阶属性；结果只支持原始连接关系在当前模型中的贡献，不能把全部变化归因于同配性。若性能不降或反升，分析信息冗余、邻居聚合能力或原图噪声，不强行验证预期。

## 6. E3 — 文本语义与图结构的关系（仅 History）

### 6.1 E3.1 Qwen3 作为冻结分类器

`src/models/qwen3_classifier.py` 实现 `class Qwen3Classifier`，提供 `__init__(model_path, ...)`、`generate(prompts)`；使用 Hugging Face Transformers 加载冻结模型，`eval()` + `inference_mode()`。不做 SFT，不引入额外图信息。`config/qwen3_classifier.py` 管理模型、prompt、类别说明、示例数量、长度、精度、batch size、seed 等参数。

模型默认 `Qwen/Qwen3-8B`，权重下载至 `Qwen3/Qwen3-8B/`。若单卡 80GB A800 可用，优先 BF16；预算有限时在同一固定验证子集上尝试 Qwen3-4B 或 Qwen3-1.7B，按验证 Accuracy 与实测耗时/显存选择。必要时采用 4-bit 量化并记录。只选定一个主模型完成测试，不能依据测试成绩挑选模型。生成与 embedding 模型不同时常驻显存。

`src/eval/llm.py` 实现 `build_prompt(...)`、`select_examples(...)`、`parse_label(...)`、`run_classification(...)`：

- 输入为书籍标题、简介、全部 12 个类别编号/名称。类别映射必须来自实际数据；类别定义根据类别名称及训练集样本凝练写出，不编造类别，不参考测试文本或标签写定义。
- 提示词用英文，书籍文本明确包在数据区中，不执行其中的指令。输出要求为一个类别编号（0–11，与映射一致），不要求解释或 CoT。使用 `apply_chat_template(..., enable_thinking=False)`，只解码新生成 token；若模板留下空 thinking block，仅去掉该固定模板内容，再严格匹配独立整数或唯一合法编号。无法无歧义解析则记 `-1`，不得按真实标签纠正。
- 默认 `do_sample=False`，`max_new_tokens=16`，左 padding；标题、类别列表和输出指令保留完整，简介按 tokenizer 截断（初始 384 tokens），上下文预算（含示例）默认 4096 tokens。`batch_size=8` 起步，依据实测吞吐和显存调整并记录。若使用 greedy 与官方通用建议存在区别，应说明分类任务需要固定输出、可复现。
- 三种策略：`zero`（类别名称）、`definition`（加入类别定义）、`fewshot`（定义+训练集示例）。Few-shot 优先验证固定的每类一个代表样本，也可验证 4-shot / 12-shot；代表性例子可通过训练集 RoBERTa 类内中心近邻选取，编号、标签及顺序全部保存；示例简介可缩短以满足 token 预算。全部示例仅来自 train。
- 使用固定验证子集（默认 1000 个节点，seed=42，可完整验证）比较 prompt，保存每种 prompt 全文、示例节点 ID、验证成绩、无效输出率、平均 token 数、耗时。为了控制工作量，先用较小模型/少量样本做流程检查，再在固定验证集上正式比较；验证 Accuracy 最高者进入正式测试，并列选更简单、成本更低者。提交的主 LLM 方法至少包含非原样的 Few-shot 或定义增强等自设计策略；为避免与课程参考方案冲突，正式测试至少评估经验证选定的最佳非原样方案（若原样 zero 最优，只报告其为诊断基线，不将其作为唯一提交方法）。
- 默认完整 History 测试集 8,311 节点。如果事先确认受时间/显存/费用限制，在测试开始前以固定 seed=42 从官方测试集无放回抽取 1,000 个或更多节点，保存 `results/e31/test_node_ids.json`，所有对比模型须同时报告完全相同子集的结果。完整测试和子集结果分表标注，不能混用。不得依据测试表现改变子集或切换模型。

缓存每个节点的 `node_id, raw_output, pred, valid, input_tokens, output_tokens`，保存已执行 prompt、模型 revision、precision、设备、耗时与配置；另存评估指标，便于复查解析。不要为了追求无效输出率为零事后修改测试解析规则。输出 prompt 验证对比表、测试指标、无效输出率与推理成本。若与 MLP/GNN 比较，明确 Qwen3 分类依赖预训练知识，而 MLP/GNN 使用任务训练标签；不能把全部差异归因于语义质量。

### 6.2 E3.2 Qwen3 作为特征提取器：2×2 析因实验

`src/models/qwen3_embedding.py` 实现 `class Qwen3Embedder`，`__init__(model_path, ...)`、`encode(texts)`。`config/qwen3_embedding.py` 集中配置模型规模、pooling、输出维数、max_length、batch_size、dtype、是否使用 instruction 等。模型权重分别保存在 `Qwen3/Qwen3-Embedding-0.6B/`、`Qwen3/Qwen3-Embedding-4B/` 或 `Qwen3/Qwen3-Embedding-8B/`。

- 默认 `Qwen/Qwen3-Embedding-0.6B`，其可定制维数支持 768；如 80GB GPU 可用且验证表现/资源支持，可尝试 4B 或 8B，固定最终模型后再测试。优先使用专用 embedding 模型，不将生成模型的任意 hidden state 冒充正式 embedding。模型规模选择必须依据验证集而非测试成绩。
- 输入 `Title: {title}\nDescription: {description}`；不包含标签、类别定义或图关系。默认无 instruction（若尝试统一任务 instruction，仅依据验证集选择）。冻结权重，使用模型卡推荐的 last-token pooling（兼容 padding 的实现），或 SentenceTransformer 的官方编码流程。截取前 768 维后做 L2 normalize（若官方接口支持 truncate_dim，则使用该参数并在截取后归一化），禁止随意将向量 reshape 到 768 维。
- 初始 max_length=512，batch_size=32（依据硬件调整），BF16 GPU 推理。按 canonical node_id 顺序批量编码全部 41,551 节点，保存 `results/features/history/qwen3-embedding-<size>-768.pt`（float32 CPU tensor）及 ID、模型 revision、pooling、归一化、截断、耗时等元数据。缓存可复用，不在每个训练 epoch 在线调用 LLM。若使用较大模型重复特征提取，作为不同配置单独保存。
- 原始 RoBERTa 主结果保持不变，且原始发布特征与新 embedding 的归一化差异必须说明。若发现特征尺度可能显著影响优化，补充同样 L2 normalize 两套特征的敏感性比较，单独列为控制实验，不能替换主结果。

`src/eval/llm.py` 提供 `extract_embeddings(...)`；`src/train/run.py --experiment e32` 重用 MLP/GraphSAGE，不新增训练模型。

| 特征 | MLP（无图） | GraphSAGE（有图） |
|---|---|---|
| 原始 RoBERTa | $P_{00}$ | $P_{01}$ |
| Qwen3-Embedding | $P_{10}$ | $P_{11}$ |

四组使用相同官方划分、768 维输入、训练 seed、训练策略；主析因实验对每种架构锁定其 E1.1 的配置，在两类 embedding 上保持相同超参数，RoBERTa 组直接复用 E1.1。若新特征确需独立调参，作为额外性能上限对照单独报告，不能混入固定配置交互效应。

分别对 Accuracy / Macro-F1 计算：

$$\Delta_R=P_{01}-P_{00},\quad \Delta_Q=P_{11}-P_{10},\quad \delta=\Delta_Q-\Delta_R.$$

先确认 $P_{10}$ 是否高于 $P_{00}$，才能将换特征称为当前任务的语义增强。$\delta<0$ 表示该评价尺度下结构增益减弱，可能存在替代/冗余；$\delta>0$ 表示增益增强，可能存在互补；接近零表示未观察到明显交互。按 seed 计算配对差值再汇总均值和标准差。不得因差值为负就直接认定信息论意义上的冗余；注意 Accuracy 天花板效应，结合 Macro-F1、纠错/致错及（可选）相对错误率下降解释。输出 2×2 结果表和交互折线图。

官方实现参考：
- https://huggingface.co/Qwen/Qwen3-8B
- https://huggingface.co/Qwen/Qwen3-Embedding-0.6B
- https://huggingface.co/Qwen/Qwen3-Embedding-4B
- https://huggingface.co/Qwen/Qwen3-Embedding-8B

### 6.3 E3.3 节点特征噪声实验（进阶）

`src/data/perturb.py` 实现 `corrupt_features(x, train_mask, strength, seed)`：用训练节点估计每维均值和标准差，标准化全部特征（零方差维分母设为 1）；从固定 seed 产生独立标准正态噪声矩阵 $\epsilon$，在同一 seed 下不同强度共享该噪声。生成：

$$X_\lambda=\sqrt{1-\lambda}X_{std}+\sqrt{\lambda}\epsilon,$$

其中 $\lambda\in\{0,0.25,0.5,0.75,1\}$。λ=0 是标准化基础特征，不是 E1.1 原始特征；必须重新运行相应基准，不混用。λ=1 完全移除原节点特征信号，但在传导学习中随机特征仍可能通过邻接聚合编码部分拓扑或节点身份，因此不能把 GraphSAGE 残余性能称为纯语义预测。

`src/train/run.py --experiment e33`：至少 History，资源允许可扩展 WikiCS / Roman-empire（配置中明确列出实际范围）。固定原始图、划分、训练策略及各架构超参数；每个强度分别重新训练 MLP、GraphSAGE，且二者共享完全相同的噪声矩阵。使用配对训练/扰动 seed，报告 Accuracy、Macro-F1 和 Graph Gain 的曲线。噪声仅用于受控实验，原始数据不覆盖。解释适度噪声下邻居聚合可能降低独立噪声方差，但需要邻居携带与任务相关的信号；预期趋势不一定单调。

## 7. E4 — 节点级异质性与错误分析

`src/eval/node_analysis.py`：

- `confidence_groups(predictions, n_groups=5)`：按 MLP 最大 softmax 概率对测试节点排序，按等频五组划分，固定 node_id 处理并列值。需要时在验证集拟合温度校准；未校准则明确为模型置信度而非真实正确概率。默认按每 seed 单独分组，再汇总对应组；同时报告每组样本量。
- `paired_errors(mlp_preds, sage_preds)`：按 node_id 对齐测试预测，统计 both_correct、helped（MLP 错、GraphSAGE 对）、hurt（MLP 对、GraphSAGE 错）、both_wrong。核验 $(N_{help}-N_{hurt})/N=\Delta_{graph}^{Acc}$。输出每个数据集计数、比例及分组 Graph Gain；分组主要用 Accuracy，避免小组缺类时 Macro-F1 难解释。
- `classwise_metrics(...)`：输出 History 各类别训练/测试样本量、Precision、Recall、F1，分析 Accuracy 与 Macro-F1 差异；不能仅由两者差值断言类别不均衡。
- `select_cases(...)`：History 中按固定 seed 各抽取 helped/hurt 类型 3 个左右真实样本，展示自身标题/简介（简短摘录）、真实类别、预测类别、置信度、邻居类别分布与若干代表邻居标题。邻居真实标签仅事后分析，不回流模型；用训练 seed=42 或明确的固定 seed 展示案例，不能挑选最漂亮的随机种子。LLM 与 GNN 在同一节点上有预测时可补充其预测。

分析要区分模型预测变化与图结构的严格因果作用；MLP 置信度分组存在基线正确率上限差异，不将低置信度组增益较大直接解释为语义质量的因果效应。结合每组 helped/hurt 和基线准确率讨论。输出置信度分组曲线、纠错/致错表、类别表现表及文本案例 JSON。

## 8. 结果、绘图与运行接口

### 8.1 输出约定

统一使用 `results/<experiment>/<dataset>/<variant>/seed_<seed>/`，其中 `<variant>` 包含模型、特征类型及扰动强度等必要标识；确定性 LP 可用 `deterministic/`。每个 run 最少包含：

```text
config.json             # 完整配置、数据划分/特征/图版本、seed、设备及依赖版本
history.csv             # epoch 或 iteration、train/val loss（适用时）、acc、macro_f1
metrics.json            # 最佳验证轮次/指标、测试指标（标注 split/范围）、耗时
predictions.csv         # node_id, y_true, y_pred, confidence（若适用）
```

单独保存 `results/tuning/`、`results/features/`、`results/graphs/`（重连缓存及元数据）、`results/summary/`（主表、配对差值、交互效应、诊断统计）、`results/figures/`（图表）。所有正式模型权重放 `checkpoint/<experiment>/<dataset>/<variant>/seed_<seed>/best.pt`，不放 results；冻结 LLM 权重仅放 Qwen3。缓存不覆盖不同配置；基于唯一配置路径复用已完成的结果，不静默复用不匹配的结果。

`src/eval/summarize.py` 提供 `aggregate_runs(...)`、`graph_gain(...)`、`interaction_effect(...)`，统一计算均值与样本标准差（n=1 标为 NA，确定性模型注明确定性）；配对差值按相同 seed/节点集合计算。输出可直接用于 LaTeX 的 CSV 或表格片段，报告中的每个数值均可追溯到结果文件。不把未完成实验默认成 0。

### 8.2 绘图

`src/eval/plot.py`：使用 Matplotlib，先读取 PJ1 的绘图脚本与报告，复用其字体、配色及排版风格。若无 PJ1 可访问，则采用简洁的中文学术图风格：Times 系列西文、宋体或可用的 CJK 衬线字体、STIX 数学、蓝/红主色，图例下置且不重叠；不硬编码不存在的字体路径。不要装饰性标题、过度网格或冗长图例。保存矢量 PDF 和 300 DPI PNG；图内只保留必要文字，坐标轴含义及单位明确。

至少生成以下图表，正文按空间取舍，完整结果保留在 results：

| 文件名（示例） | 内容 |
|---|---|
| `learning_curves_history.pdf` | MLP、GraphSAGE 的 train/val loss/Accuracy；LP 迭代性能另设子图 |
| `feature_ablation.pdf` | 三数据集 Self/Neighbor/Both 的性能 |
| `label_compatibility.pdf` | 类别条件连接概率热力图 |
| `rewire.pdf` | 原图至高度随机图的性能及 Graph Gain，含误差条 |
| `semantic_interaction.pdf` | RoBERTa/Qwen3-Embedding 两条交互曲线 |
| `feature_noise.pdf` | 特征噪声与性能/Graph Gain（如完成 E3.3） |
| `node_gain.pdf` | 五个置信度组的基线性能及净增益 |

图、表均须读取真实结果，禁止手填假想数据。未完成的进阶实验不生成假曲线。

### 8.3 README.md 与执行顺序

README 只需依赖/版本及执行命令，附最简洁的必要说明。下列命令是约定接口，Codex 应实现并实际检查它们，若调整入口或参数则同步更新 README/SPEC，使复制命令即可运行。默认从仓库根目录执行；Python 模块入口以 `python -m` 统一。模型下载根据最终验证选择增加必要命令。

```bash
python -m venv .venv
source .venv/bin/activate
# 若 CUDA 环境需要特定 torch wheel，先按实际环境安装；在 README 写出真实命令
python -m pip install -r requirements.txt
python -m src.data.dataset --download-only --dataset all
python -m src.data.dataset --prepare --dataset all

# 一次小规模流程检查，不计入正式结果
python -m src.train.run --experiment e11 --dataset wikics --model all --smoke --device cpu

# 验证集调参、锁定配置
python -m src.train.tune --dataset all --model all
python -m src.train.run --experiment e11 --dataset all --model all
python -m src.eval.evaluate --experiment e11 --dataset all

# RQ1/RQ2 受控实验
python -m src.train.run --experiment e12 --dataset all
python -m src.eval.evaluate --experiment e12 --dataset all
python -m src.train.run --experiment e22 --dataset all
python -m src.eval.evaluate --experiment e22 --dataset all

# History：LLM 分类（可先下载 4B 等较小模型做验证）
hf download Qwen/Qwen3-8B --local-dir Qwen3/Qwen3-8B
python -m src.eval.llm --task classify --split val
python -m src.eval.llm --task classify --split test
# 只有预先决定使用子集时，正式测试命令增加 --subset-size 1000

# History：语义特征
hf download Qwen/Qwen3-Embedding-0.6B --local-dir Qwen3/Qwen3-Embedding-0.6B
python -m src.eval.llm --task embed
python -m src.train.run --experiment e32 --dataset history
python -m src.eval.evaluate --experiment e32 --dataset history

# 进阶：特征噪声（资源允许时）
python -m src.train.run --experiment e33 --dataset history
python -m src.eval.evaluate --experiment e33 --dataset history

# 冻结实验方案后，开展含真实标签的描述性分析与汇总
python -m src.eval.graph_analysis --dataset all
python -m src.eval.node_analysis --dataset all
python -m src.eval.summarize
python -m src.eval.plot

# 报告编译（以 PJ1 的实际编译方式为准）
cd docs/report
latexmk -xelatex -interaction=nonstopmode -halt-on-error main.tex
```

补充要求：
- `run.py` 负责训练/保存验证选定配置，`evaluate.py` 负责测试；如需联合执行，仍须分离调参阶段和测试阶段。E3.1 若使用子集，`evaluate.py` / `summarize.py` 须用该已保存的节点 ID 对经典模型和 E3.2 相关模型做匹配子集评估，README 增加对应实际执行命令。
- 默认 `--device cuda`（无 GPU 的 smoke test 明确指定 cpu），训练 seed 和所有实验范围来自配置。`--smoke` 必须写入独立路径或不落盘，不能污染正式结果。
- `requirements.txt` 记录实际验证可运行的版本，README 写清 Python 版本、CUDA 版本、LaTeX 依赖、字体与数据下载方式。`.gitignore` 排除 `.venv/`、数据大文件、`Qwen3/`、`checkpoint/`、缓存与 API 密钥；保留必要实验汇总、曲线、LLM 子集 ID、报告 tex/PDF。提交不需要数据集和权重，删除生成的大体积中间文件副本不影响实际复现。

## 9. 课程报告：组织、写作与编译

### 9.1 研究叙事

正文不是流水线式的模型介绍及跑分报告。主线始终围绕三类信息的作用、各自的独立价值、增量价值及适用条件。每一节先交代研究问题与实验控制，再呈现实测结果，最后解释现象及其局限。重点阐释为什么效果不同，而非仅复述数字。特别注意 Roman-empire 的异配性、History 的类别分布、LLM 的性能和成本，以及相互矛盾的结果。

报告使用中文，拟题见 §1。摘要（若 PJ1 有）用很短一段概括研究问题、方法、已观察到的发现，不添加正文外的结论。关键词可选择图神经网络、节点分类、同配性、文本语义、信息融合。

### 9.2 正文章节与篇幅预算

必须满足 `docs/PJ2.pdf` 要求的五个部分，正文不含参考文献不得超过 8 页。为防止分页和浮动体溢出，目标 7.5–8 页，标题/摘要按正文计入。不要额外设置占整页的封面，除非 PJ1 或课程明确要求并能满足页数限制。建议分配如下（合计 7.75 页）：

| 章节 | 内容 | 页数 |
|---|---|---:|
| 1 引言（含标题/摘要） | 节点分类任务、三个图的形成机制、RQ1–RQ3；说明自身特征已有文本语义，LLM 改变的是提取方式 | 0.75 |
| 2 方法 | MLP/LP/GraphSAGE 公式、GraphSAGE 自身与邻居分支；Qwen3 分类及 embedding 输入/输出、冻结方式 | 1.0 |
| 3 实验设置 | 三数据集统计及划分；History 标签映射/分布；训练环境、seed、指标、调参过程与验证选择 | 1.0 |
| 4.1 RQ1 | 三类经典模型主表、至少一个数据集的学习曲线、E1.2 消融、Graph Gain | 1.25 |
| 4.2 RQ2 | 同配性/Adjusted Homophily/LI，热力图或重点类别连接，E2.2 重连曲线 | 1.25 |
| 4.3 RQ3 | LLM 分类与 prompt 验证、成本/无效率、2×2 表与交互效应；若 E3.3 完成，简要展示 | 1.5 |
| 4.4 节点级分析 | helped/hurt、置信度分组、1–2 个短案例；结合 History 类别 F1 | 0.5 |
| 5 总结 | 回答 RQ1–RQ3，主要发现、局限、可启发的自适应融合方向 | 0.5 |

正文必须包含完整基础模型结果（Accuracy/Macro-F1）、LLM 结果、验证调参依据、至少一个数据集学习曲线、必要的数据划分/环境/成本、History 类别映射与类别分布。验证调参可以使用精简表格（给候选范围、最优配置与验证成绩），完整搜索日志留在 results。LLM 若使用子集，正文须补充同一子集的可比结果。所有未完成实验仅在局限中说明，不能作为证据。

如果篇幅不足，优先删除重复公式、一般性背景、进阶噪声图或次要案例，合并图表，不能省去课程硬性要求或用不合理缩小字号/页边距规避 8 页。参考文献另起页可便于核验正文页数；仅引用真正阅读和使用的文献，不杜撰 BibTeX、DOI、作者和 venue。

### 9.3 写作风格

**必须先阅读并严格参考 [Humanizer-zh](https://github.com/op7418/Humanizer-zh) 的 `SKILL.md`，完成初稿后按照该规范逐段审阅。** 可通过以下命令获取（无需将外部仓库加入本项目）：

```bash
curl -L https://raw.githubusercontent.com/op7418/Humanizer-zh/main/SKILL.md -o /tmp/PJ2-humanizer-zh.md
```

保持正式、自然、凝练的中文课程报告口吻。保留数据、条件、结论的不确定程度和作者语气；删除空泛背景、模板化排比、重复结论及过度拔高。避免“不是……而是……”等不必要的假对比，尽量减少冒号、破折号、括号、分号堆叠，但不机械删除数学表达及必要标点。优先用有信息量的短句和具体证据，不堆砌“深刻”“重要”“显著”等形容词。除非实际完成统计检验，否则不把“显著”写成统计意义上的结论。预期不等于实测，相关不等于因果。Humanizer 仅用于改善表达，不能改变研究事实或补造实验结果。

### 9.4 LaTeX 与最终验收

先定位 PJ1 的 `.tex`、模板、BibTeX、PDF、绘图脚本，参考已有版式（字体、页边距、标题、数学、表格、图例与参考文献样式）。PJ1 若不在可访问范围，明确告知并采用简洁的 `ctexart` 中文模板，不假装已经参考。不要把 PJ1 的正文、实验数值等无关内容复制到 PJ2。

在 `docs/report/main.tex` 撰写完整报告，引用 `results/figures/` 的真实矢量图，必要时从汇总 CSV 生成 LaTeX 表格片段；文献存 `docs/report/references.bib`。至少引用所用模型、三个数据集、LI/Adjusted Homophily 与 Qwen3 模型文献或官方资料。优先核对以下原文，按实际引用生成 BibTeX：

- Wiki-CS: A Wikipedia-Based Benchmark for Graph Neural Networks, https://arxiv.org/abs/2007.02901
- A Critical Look at the Evaluation of GNNs under Heterophily, https://arxiv.org/abs/2302.11640
- History 数据集来源：课程 PDF §5.3 中的 A Comprehensive Study on Text-attributed Graphs: Benchmarking and Rethinking（核对作者/版本及作者发布数据的仓库）。
- Learning from Labeled and Unlabeled Data with Label Propagation（课程参考文献；另核对本文采用的软重启传播公式的对应来源）。
- Inductive Representation Learning on Large Graphs, https://arxiv.org/abs/1706.02216
- Characterizing Graph Datasets for Node Classification: Homophily-Heterophily Dichotomy and Beyond, https://arxiv.org/abs/2209.06177
- Qwen3 Technical Report, https://arxiv.org/abs/2505.09388；Qwen3 Embedding, https://arxiv.org/abs/2506.05176

使用 PJ1 的编译工具链，默认 XeLaTeX + latexmk。必须实际编译得到 `docs/report/main.pdf`，检查编译日志、交叉引用、缺失字体、溢出、表格边界、图例、分页，逐页检查 PDF，核对正文不超过 8 页（参考文献不计）。如果环境确实缺少 TeX 引擎或字体，明确报告真实阻塞及可执行安装/编译命令，不伪造已编译状态。

## 10. 最终交付清单与实施顺序

1. 阅读 `docs/PJ2.pdf`、参考代码与 PJ1；建立目录、venv、依赖和统一配置。
2. 完成数据读取及 ID 对齐，核对三个数据集的课程统计、划分与标签映射。
3. 实现模型及公用 train/eval，跑通 CPU/GPU smoke test；正式验证调参并训练 E1.1。
4. 完成 E1.2、E2.2，锁定 LLM 策略及 embedding 模型，完成 E3.1、E3.2；资源允许再运行 E3.3。
5. 执行冻结方案的测试与 E2.1、E4 事后分析；汇总全量结果、生成图表，核查所有配对与数据泄漏风险。若发现执行错误，修复后重跑受影响实验并记录原因，不以测试表现重新调参。
6. 写好 README，按命令从头验证主要流程。撰写、润色及编译 LaTeX 报告，根据实际结果调整叙事，不强行迎合研究假设。
7. 交付课程要求的 ZIP：报告 PDF、TeX/Bib、源代码、配置、README、必要图表与实验结果、固定测试子集节点 ID（若采用）。排除原始数据集、预训练权重、checkpoint、.venv、密钥及无关大缓存。保留本地实验结果与权重供复核，不需要为打包而删除本地文件。

最终自查：课程规定的模型/数据/指标是否全部覆盖；验证集是否是唯一选择依据；所有结果是否来自真实运行；LLM 子集是否可比；核心实验是否真正回答三个 RQ；报告是否在 8 页以内且编译成功。若资源或环境导致任何未完成项，逐条标注实际状态、已完成产物及缺失内容，不虚构结果或交付状态。
