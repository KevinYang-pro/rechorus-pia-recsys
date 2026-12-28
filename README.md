# 基于 ReChorus 的 PIA 复现与校准物品残差融合

在 [ReChorus](https://github.com/THUwangcy/ReChorus) 中复现 Vuong 等的 [On the Mechanisms of Collaborative Learning in VAE Recommenders](https://arxiv.org/abs/2511.06781v1)，比较 MultiVAE、MultiVAE-IAF、RecVAE 及其对照模型。我们在推断时融合训练集物品关联分数与 RecVAE+PIA 的预测分数，使两个数据集的 NDCG@50 和 Recall@50 在三个种子上均有提升。

## 实验结果

下表比较相同 RecVAE+PIA 权重在融合前后的测试表现。均值保留四位小数，增幅按未舍入的均值计算。

| 数据集 | 验证集选定的方法 | NDCG@50 | 相对提升 | Recall@50 | 相对提升 |
| --- | --- | ---: | ---: | ---: | ---: |
| MovieLens-1M | EASE，λ = 100，α = 0.1 | 0.3106 → 0.3209 | +3.34% | 0.4812 → 0.4900 | +1.82% |
| Amazon Grocery | 收缩余弦共现图，α = 0.2 | 0.0414 → 0.0461 | +11.41% | 0.1224 → 0.1296 | +5.86% |

仅用 Python 标准库即可从仓库内的汇总记录核对两项增幅和各随机种子的变化。

```bash
python verify_results.py
```

- [主实验](results/coursework_final/main_runs.csv) 包含 2 个数据集、7 个模型、3 个种子，共 42 次训练。框架基线为 BPRMF 和 NeuMF。
- [单因素消融](results/coursework_final/ablation_runs.csv) 固定种子 0，分别关闭输入掩码或加快 KL 退火，共新增 8 次训练。
- [验证配置](results/innovation_final_20261202/selection.json) 与 [测试数据表](results/innovation_final_20261202/test_results.csv) 记录 6 份权重各自对应的 5 种预测方式，共 30 次评测。

## 方法与实现

[PIA 对齐项](code/ReChorus/src/models/general/VaeBase.py) 让用户隐表示靠近已交互物品的锚点。[训练器](code/ReChorus/src/helpers/VAERunner.py) 按用户组织批次，主实验采用作者发布的采样实现。对 MultiVAE 的直接比较保留相同的 IAF 后验结构。

[残差模块](innovation/graph_residual.py) 从二值训练矩阵构造共现图或求解零对角岭回归。两路分数分别按用户在非训练物品上的均值和标准差做标准化，再计算 `Z(s_vae) + α × Z(s_item)`。在 [ReChorus 适配器](code/ReChorus/src/models/general/CalibratedResidualRecVAE.py) 中复用原权重，α 为零时直接保留原始预测。

验证集按三个种子的平均 NDCG@50 选择估计方法和权重。全物品排序时排除占位物品和训练物品，测试时额外屏蔽验证物品。实验固定数据切分，评测已有训练历史的用户。改进阶段沿用复现时已经查看原模型结果的测试集，并增加验证搜索预算。

## 环境与测试

推荐 Python 3.10。以下命令在仓库根目录执行。GPU 实验使用 PyTorch 2.6.0 和 CUDA 12.4。

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# Linux / macOS 使用 source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python run.py check
```

仅用 CPU 时，可将 PyTorch 安装地址替换为 `https://download.pytorch.org/whl/cpu`。12 项数值测试不需要原始数据或权重。

## 数据准备

公开仓库保留源码、实验配置和汇总指标。原始数据、逐用户结果、权重及临时评分矩阵不随仓库发布。获得课程提交包的读者可以把其中的 `代码/data/` 复制到仓库根目录。

| 数据集 | 训练交互 | 验证交互 | 测试交互 | 准备方式 |
| --- | ---: | ---: | ---: | --- |
| MovieLens-1M | 460132 | 57570 | 57570 | 从 [GroupLens](https://grouplens.org/datasets/movielens/1m/) 获取 `ratings.dat`，放入 `data/MovieLens_1M/raw/`，执行下方预处理命令 |
| Grocery | 121892 | 14681 | 14681 | 使用原工程归档的食品类评论切分，将三个文件放入 `data/Grocery_and_Gourmet_Food/`。原归档未记录上游版本 |

```bash
python code/experiments/prepare_ml1m.py --seed 0
```

MovieLens 保留评分至少为 4 的交互和至少有 5 条正反馈的用户，按用户随机切分约 80% / 10% / 10%。Grocery 每人各留出一个验证和测试物品。两个数据集均需制表符分隔的 `train.csv`、`dev.csv`、`test.csv`，含 `user_id`、`item_id` 和 `time` 列，编号从 1 开始。

## 运行实验

```bash
python run.py smoke --cpu
python run.py main --seeds 0,1,2
python run.py ablation
python run.py backbones
python run.py innovation
python innovation/verify_final_adapter.py
```

- `smoke` 为每个数据集训练 4 轮 MultiVAE，检查环境和数据。主实验和消融分别输出到 `results/rerun_main` 和 `results/rerun_ablations`。
- `backbones` 根据仓库内的 6 份相对路径配置重建 RecVAE+PIA 权重，遇到已有权重会跳过。只复跑残差方案时，可以从此步开始。
- `innovation` 依次运行共现图验证、岭回归验证、冻结选参和测试。结果写入 `results/repeated_cosine`、`results/repeated_ridge` 和 `results/repeated_final`。为防止覆盖，重复运行前请先归档原输出。
- 验证程序会核对重建权重的基线分数与原四位小数日志。若核对失败，请检查数据切分、随机种子、PyTorch 版本及硬件差异。最后一步用每个数据集的前 35 位验证用户核对框架推断与独立评分实现。

## 引用与许可

- ReChorus 框架和本地适配代码见 [code/ReChorus](code/ReChorus)，保留上游 [MIT 许可](code/ReChorus/LICENSE)。
- 核验用的 PIAVAE 作者代码取自 [amazon-science/PIAVAE](code/reference/PIAVAE/SOURCE.md)，遵循 [CC BY-NC 4.0](code/reference/PIAVAE/LICENSE.txt)。
- Steck, H. [Embarrassingly Shallow Autoencoders for Sparse Data](https://doi.org/10.1145/3308558.3313710). WWW, 2019.
