# 裂缝分割：从 U-Net 到 unet_sass_v4b

一个基于 PyTorch 的道路裂缝语义分割项目。以 U-Net 为骨架，逐步引入**拓扑监督（桥损失 / 软 clDice / 分叉 BCE）**、**结构感知扫描 SASS**、**分叉引导门控**与**信息流修正**，最终形成 `unet_sass_v4b`。配套 9 组主实验与 3 组诊断实验，全部结果在同一测试口径下可比。

> 本仓库为课程实训产出，代码与数据均来自真实实验。数值取自 `results/`，图件在 `figures/`，无任何虚构。

---

## 一、核心结果

在 DeepCrack 测试集（237 张，阈值 0.5）上的最终对比：

| 实验 | mIoU | Dice | clDice | 断裂差 | 说明 |
|---|---|---|---|---|---|
| baseline（U-Net） | 0.6968 | 0.8150 | 0.8049 | -4.54 | 纯 CNN 基线 |
| + 桥损失 | 0.7136 | 0.8096 | 0.8249 | -4.07 | 拓扑监督见效 |
| sass_v3 | 0.7492 | 0.8421 | 0.8626 | -3.92 | 深结合 |
| sass_v4 | 0.7548 | 0.8494 | 0.8595 | -3.92 | 三路拓扑引导 |
| **sass_v4b** | **0.7371** | **0.8487** | **0.8625** | **-3.81** | 信息流修正，连通性最优 |

**诚实的结论**（详见第六章）：门控诊断显示 `gate_main` 全程接近 1，额外两路扫描几乎未被采用；单分支 `clDice=0.8651` 反而略高于三分支 v4b 的 0.8625；Oracle 真值分叉图也未带来提升。因此真正稳定有效的机制是**拓扑监督**与**扫描后的信息流修正**，而非三路扫描本身的复杂度。

---

## 二、目录结构

```
crack_seg_github/
├── README.md / requirements.txt
├── train.py                 # 训练入口（按 YAML 配置驱动）
├── predict.py               # 推理与可视化入口
├── configs/                 # 主实验配置（config.yaml ~ config_sass_v4b.yaml）
│   └── ablation/            # 消融/诊断配置（lambda_* / oracle / branch_* / loss_* / seed_*）
├── data/
│   ├── dataset.py           # CrackDataset：列表驱动读取、双线性/最近邻缩放、二值化、翻转增强
│   └── skeleton.py          # 骨架 / 桥 / 分叉标签生成
├── models/
│   ├── unet.py              # U-Net 骨架与 v4b 前向（mid_processor / shallow_processor / 重算 e3）
│   ├── mamba_block.py       # 状态空间块与三路结构感知扫描、门控融合
│   └── factory.py           # 按 arch 构建模型
├── losses/losses.py         # BCE / Dice / Bridge / 软 clDice / Junction BCE
├── utils/                   # 配置加载、指标、随机种子
├── scripts/                 # 数据转换、混合列表、评价、连通性分析等
├── results/                 # 各实验的 summary.json / history.csv / diagnostics.csv、汇总表
└── figures/                 # 报告用图（结构图、训练曲线、消融对比、可视化结果等）
```

---

## 三、环境

Python 3.10.11 + PyTorch 2.14.1（CPU 版）。全部实验在 CPU 上完成，无 CUDA 依赖。

```bash
pip install -r requirements.txt
# torch / torchvision 走 CPU 源：
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

---

## 四、数据准备（重要）

**数据集与权重不随仓库提供**（2.1 GB 数据、121 MB 权重，超出 GitHub 单文件 100 MB 限制）。请自行准备：

- DeepCrack（主数据集）、CrackForest（CFD）、CrackTree 三套公开路面裂缝数据集。
- 训练混合列表 `train_ext.txt` = DeepCrack 300 + CFD 118 + CrackTree 206 = 624 张；测试固定用 DeepCrack `test.txt`（237 张）。
- 若要完全复现数值，需保留原始数据集与随机种子 42。

配置里的数据路径为本机绝对路径，克隆后请按实际位置修改 `configs/*.yaml` 的 `data.root` / `data.train_list` / `data.val_list`，以及 `output.dir`。

---

## 五、运行

```bash
# 训练 v4b（改好配置路径后）
python train.py --config configs/config_sass_v4b.yaml --exp-name sass_v4b

# 推理
python predict.py --config configs/config_sass_v4b.yaml

# 消融评价（在固定测试集上算区域与拓扑指标）
python scripts/evaluate_ablation.py

# 连通性评价
python scripts/evaluate_connectivity.py
```

每组实验单独产出 `{exp}_history.csv`、`{exp}_summary.json`、`{exp}_best.pth`，互不覆盖。

---

## 六、方法要点

1. **拓扑监督**：桥损失在骨架周围容错区抑制细小断裂；软 clDice 在骨架交集上优化；Junction BCE 监督分叉点定位。
2. **结构感知扫描 SASS**：在 e2（128×128）把特征按 Main（纵向）/ Cross（横向）/ Junction（分叉中心）排成三条序列，经状态空间模块扫描后 softmax 门控融合。`num_branches` 控制路数。
3. **分叉引导**：中层探测产分叉热力图 J 并上采样，浅层排序键为 `p_norm - 0.6·J`，使分叉点优先被扫描。
4. **v4 → v4b 信息流修正**：v4 的中层 e3 来自未经扫描的 e2_raw；v4b 改为从**已扫描的 e2** 重算 e3，让扫描结果真正进入中层。参数量不变（1,992,235），四项连通性指标全面改善。

---

## 七、实验设计

- 9 组主实验：baseline → bridge → sass 系列 → v2 → v3 → v4 → v4b。
- 3 组诊断实验：`lambda_00`（引导权重=0）、`oracle_junction`（真值分叉图）、`branch_main_only`（仅主分支）。
- 统一设置：256×256，batch 4，Adam lr 1e-3，30 epoch，seed 42，固定 237 张测试图。
- 后续验证优先级与损失开关耦合等问题见报告第六章；本报告遵循"不重复已完成实验"原则。

---

## 八、参考文献

- Ronneberger et al. U-Net, MICCAI 2015. arXiv:1505.04597
- Shit et al. clDice, CVPR 2021. arXiv:2003.07311
- Gu & Dao. Mamba, arXiv:2312.00752
- Zou et al. DeepCrack, IEEE TIP 2019, 28(3):1498-1512
- Shi et al. CrackForest, IEEE TITS 2016, 17(12):3434-3445
- Zou et al. CrackTree, Pattern Recognition Letters 2012, 33(3):227-238
