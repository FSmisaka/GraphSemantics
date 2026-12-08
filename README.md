# 图结构对节点分类的作用

所有命令从项目根目录执行。

## 环境和数据

实测环境为 Apple M4 Pro 24 GB，Python 3.11.16，PyTorch 2.15.0，PyG 2.8.1。 

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.data.dataset --download-only --dataset all
python -m src.data.dataset --prepare --dataset all
```

复用作业要求中提供的下载地址。WikiCS 使用官方第 0 组训练、验证掩码及固定测试掩码。Roman-empire 取官方第 0 组。History 以 NumPy RandomState(42) 排列后划为 24,930 / 8,310 / 8,311，保留作者发布的 768 维 RoBERTa 特征。

## 经典模型及控制实验

```bash
python -m src.train.run --experiment e11 --dataset wikics --model all --smoke --device cpu
python -m src.eval.evaluate --experiment e11 --dataset wikics --smoke

python -m src.train.tune --dataset all --model all --device mps --lp-device cpu --compact
python -m src.train.run --experiment e11 --dataset all --model all --device mps --lp-device cpu
python -m src.train.run --experiment e12 --dataset all --device mps
python -m src.train.run --experiment e22 --dataset all --device mps
python -m src.train.run --experiment e33 --dataset history --device mps

python -m src.eval.evaluate --experiment e11 --dataset all
python -m src.eval.evaluate --experiment e12 --dataset all
python -m src.eval.evaluate --experiment e22 --dataset all
python -m src.eval.evaluate --experiment e33 --dataset history
```

种子 42 用于验证调参，正式训练使用 42、43、44。Adam 最多训 300 轮，验证集 Accuracy 早停。GNN 模型基础设置为两层、隐藏维 128、Dropout 0.3、学习率 0.005、权重衰减 0.0005。`--compact` 依次单独试一层、学习率 0.001、零权重衰减。LP 在 4 个传播系数和 4 个迭代次数中选择，锁定后确定性运行。选定设置及完整验证记录在 results/tuning。重连种子为训练种子加 1000，噪声种子为训练种子加 2000。

## History 文本实验

本机使用冻结的 Qwen3-1.7B 与 Qwen3-Embedding-0.6B，推理精度为 FP16。下载器只取指定提交的模型文件与分词器。传入本地目录时，程序核对 Hugging Face 下载元数据中的版本。

```bash
hf download Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --local-dir Qwen3/Qwen3-1.7B
hf download Qwen/Qwen3-Embedding-0.6B --revision 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3 --local-dir Qwen3/Qwen3-Embedding-0.6B

python -m src.eval.llm --task embed --device mps --max-length 128 --batch-size 32 --bucket-lengths
python -m src.train.run --experiment e32 --dataset history --device mps --normalize-reference
python -m src.eval.evaluate --experiment e32 --dataset history

python -m src.eval.llm --task classify --model Qwen/Qwen3-1.7B --device mps --max-length 192 --batch-size 8 --split val --subset-size 1000
python -m src.eval.llm --task classify --model Qwen/Qwen3-1.7B --device mps --max-length 192 --batch-size 8 --split test --subset-size 1000
python -m src.eval.evaluate --experiment e11 --dataset history --matched
python -m src.eval.evaluate --experiment e32 --dataset history --matched
```

使用同一批 1,000 个验证节点比较三种提示词。测试集固定为 1,000 个节点，以种子 42 无放回抽样。保存的节点编号在 results/e31/test_node_ids.json。正式比较使用相同编号，整个图的测试结果另存。Embedding 对全部 41,551 个节点编码，每块内部按长度分批，缓存行仍按节点编号顺序写入。E3.2 原始 RoBERTa 组复用 E1.1，另外运行 RoBERTa 单位范数对照。

## 汇总并编译

```bash
python -m src.eval.graph_analysis --dataset all
python -m src.eval.node_analysis --dataset all
python -m src.eval.summarize
python -m src.eval.plot
python -m src.eval.report_tables
```
