# Funet 脊柱内镜二值分割

以 SurgMotion ViT-L 作为冻结特征提取器，只训练 MaskFormer 二值分割头。所有新增代码都在本目录，不修改上游模型或分割任务。训练不依赖 .codex 或之前实验的派生数据。

## 启动

在 SurgMotion-SpineEndo 仓库根目录运行。需要已安装的 surgmotion Conda 环境、可用的单张 GPU 和 matplotlib。

```bash
# 先检查可用显卡，再指定物理 GPU 编号和实验名
nvidia-smi
GPU=1 bash funet_segmentation/train.sh FUNET-F01_vitl_frozen_maskformer
```

脚本自行激活环境。实验名称只接受字母、数字、下划线和连字符。每次创建新目录，时间以北京时间为准。同一秒重名会停止。更改实验设置前，复制并保留原始配置，修改 vitl.yaml 并提交。模型、数据、日志及权重不进入 Git。

## 从输入到预测

1. train.sh 保存 Git 版本、工作区状态和配置快照，调用 train.py。vitl.yaml 的 data 相对于仓库根目录。输入为 ../datasets/Funet/extracted/INERVE-{Train,Valid,Test}Set/，其中 Frame/数字.png 对应 GT/数字.jpg。
2. data.py 检查同名配对与尺寸。GT 灰度 ≥128 为前景，避开 JPEG 非零背景。evals.segmentation_frozen.eval.SegmentationPairTransform 做图像双线性缩放、ImageNet 归一化和标签最近邻缩放。保留空标签与训练集末批。
3. train.py 的 load_encoder 调用 evals.image_classification_frozen.models.init_module，动态载入 evals.segmentation_frozen.modelcustom.vit_encoder_segmentation。单图复制为两帧，vit_large_rope 从第 24 层输出 196 个 1024 维图块向量。严格验证 SHA-256、参数键、逐项张量值及冻结状态。
4. encode 在无梯度模式下提取固定 FP32 特征并仅缓存于显存。没有随机增强。若解冻编码器或引入每轮随机增强，必须改用在线编码。
5. src.models.segmentation.MaskFormerSegmentationHead 将特征恢复为空间网格，像素解码器与两层查询解码器生成主掩码和辅助掩码。单查询输出的是前景分数，没有类别分支。优化器只接收 head.parameters()。
6. evals.segmentation_frozen.losses.BinarySegmentationLoss 计算 BCE + Dice 损失 + 0.5 × 结构损失，另加 0.25 × 辅助损失。沿用原版 WarmupCosineLRSchedule 和 CosineWDSchedule，AdamW 学习率 0.001 到 0.0005，权重衰减 0.01 到 0.005，无预热。
7. 每轮验证全部 680 张，按平均 IoU 严格提升保存最优头。20 轮结束后加载 best.pt 并首次读取测试集。evals.segmentation_frozen.metrics.compute_binary_segmentation_metrics 按图计算，批间按样本数加权，概率 >0.5 为前景，MAE 使用连续概率。

## 复现实验和解释

论文第 9 页描述冻结探测，第 14 页表 8 报告息肉 Dice 与 MAE。分割头结构和损失来自 8b6acffd16 的 configs/foundation_dense_tasks/vjepa2/CVC-12K 示例。该示例是流程测试。224 像素、批量 16、20 轮、随机种子 42 是本项目首轮设置，不宣称复现论文完整配方。

当真实和预测都为空时原版 Dice、IoU 记 1。验证集 012800 和测试集 012801 像素完全相同，标注不同。保留原划分，另报排除该测试帧的敏感性分析和非空真值子集结果。未确认患者级独立性。所有统计按缩放后的标签计算。

## 输出索引

每次运行位于 funet_segmentation/runs/YYYY-MM-DD/名称_HHMMSS/。

- config.yaml、commit.txt、git_status.txt 和各划分 txt 记录配置、代码状态和帧顺序（训练实际按轮打乱）。
- checkpoints/best.pt 与 latest.pt 保存分割头、优化器、轮次和验证指标。使用时仍需 vitl.yaml 指定的 ViT-L 编码器。
- train_logs/console.log 与 epochs.csv 记录运行日志、训练损失、验证损失和验证指标。
- results/loss.png 为两条损失曲线。可在环境中执行 python funet_segmentation/plot.py 运行目录 重新绘制。
- results/test.json 与 test_frames.csv 分别保存汇总和逐帧测试结果。不得用这些结果调整当前实验的选模标准。

## 质量检查

在仓库根目录激活 surgmotion 环境。用实际运行目录替换下方路径。检查点复核会检查每轮记录、样本数、最优轮次、优化器累计步数，并从逐图结果重算测试指标。

```bash
PYTHONPATH=. python funet_segmentation/test_funet.py
python funet_segmentation/verify_run.py funet_segmentation/runs/2026-12-21/FUNET-F01_vitl_frozen_maskformer_031539
```
