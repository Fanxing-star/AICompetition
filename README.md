# 青光眼眼底图像二分类

## 一句话概括

在 5 万张眼底图像、阳性率仅 3.2% 的极端类别不平衡场景下，从零搭建 PyTorch 训练/评估/推理链路，完成 50+ 组单变量对照实验，最终以 4 模型 8 视图 FP16 集成方案取得公榜 **AUPRC 87.60 / AUROC 0.9926**。

## 核心成绩

| 指标 | 数值 |
|---|---|
| 公榜最终成绩（test2） | **AUPRC 87.60 / AUROC 0.9926** |
| 本地留出验证集（valid，5,849 张，191 阳性） | AP 0.8953 / AUROC 0.9930 |
| 最终方案 | 4 模型 / 8 TTA 视图 / PyTorch FP16 |
| 权重体积 | 286.2 MB（上限 500 MB） |
| 单图端到端延迟 | 90.259 ms（100 张样本，上限 100 ms） |
| 数据规模 | train 51,396 张（阳性 1,657，3.22%）、valid 5,849 张（阳性 191，3.27%） |

## 技术方案

- **任务**：眼底图像青光眼二分类，输出阳性概率；官方主指标 AUPRC，辅助指标 AUROC。
- **骨干与预训练**：ResNet-50（ImageNet-1k）、EfficientNetV2-M（ImageNet-21k→1k）、ConvNeXt-Small（ImageNet-22k→1k），仅使用非医学公开预训练权重；另系统探索过 EfficientNetV2-S、ConvNeXt-Tiny、Swin-T、ViT-B/16、ResNeXt 等骨干。
- **训练**：512×512 输入，AdamW + cosine 学习率，8 epoch 基线协议；JPEG draft 解码、几何增强（翻转 + 仿射）；发现 `zoomlite`（RandomResizedCrop 0.65–1.0）可显著提升域外尺度/构图鲁棒性。
- **推理与融合**：单模型多视图（none / hflip / hv）softmax 概率平均后取 logit；跨模型 logit 做推理集内无监督 z-score 标准化，按 3:2:1:1 加权融合，再经 valid 上拟合的 Platt 校准（只改变概率尺度，不改变排序）。
- **部署优化**：多视图合并为单 batch 前向 + `channels_last` + FP16；严格遵守 T4 16GB、单图 ≤100 ms、权重 ≤500 MB、Python 3.12 / PyTorch 2.10 约束。

## 实验方法与工程亮点

- **严格单变量对照**：累计 50+ 组实验（EXP-01 ~ EXP-51），覆盖骨干、增强、损失、分辨率、TTA、集成、模型 soup、全量重训等方向。
- **统计显著性裁决**：采用配对 bootstrap（95% CI、P(Δ>0)）、DeLong 检验、top-k 阳性 jackknife，并预注册采纳门槛，避免在 191 个阳性的小验证集上过拟合选择偏差。
- **数据分析**：数据完整性审计、train↔valid 近似重复检测（dHash/pHash）、困难负样本挖掘、错误样本归因、标签噪声核查。
- **关键发现**：验证集与公榜存在域偏移；`zoomlite` 增强在 valid 上仅 +0.0044，公榜却 +1.69 分（约 3.8 倍放大），据此将模型筛选从「只看 valid AP」升级为「同分布精度 + 域鲁棒性」双轴评估。
- **合规与可复现**：完成官方提交包结构（`code/`、`model/`、`licenses/`、核验清单 xlsx、空 `out/`）、SHA-256 校验、推理冒烟与延迟测试；整理完整举证材料与复现脚本。
 
## 代码目录与运行环境

- [训练、评估和集成代码](src/) 包含 `train.py`、`evaluate.py` 和 `ensemble.py`。
- [提交版推理代码](最终提交推理脚本/) 包含 `predict_and_cost.py` 和独立的依赖清单。
- 训练前请配置 `src/config.py` 中的数据和输出目录。代码需要自备有权使用的竞赛数据，提交版推理还需要相应权重。

训练环境可先安装根目录依赖，然后查看训练参数：

```bash
python -m pip install -r requirements.txt
python src/train.py --help
```
