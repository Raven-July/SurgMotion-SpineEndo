# 下游二值分割

以 SurgMotion ViT-L 作为冻结特征提取器，只训练 MaskFormer 二值分割头。所有新增代码都在本目录，不修改上游模型或分割任务。训练不依赖 .codex 或之前实验的派生数据。

## 启动

在 SurgMotion-SpineEndo 仓库根目录运行。需要已安装的 surgmotion Conda 环境、可用的单张 GPU 和 matplotlib。

```bash
# 先检查可用显卡，再指定物理 GPU 编号和实验名
nvidia-smi
GPU=1 bash downstream_segmentation/train.sh FUNET-F01_vitl_frozen_maskformer
```

脚本自行激活环境。实验名称只接受字母、数字、下划线和连字符。每次创建新目录，时间以北京时间为准。同一秒重名会停止。更改实验设置前，复制并保留原始配置，修改 datasets/funet/vitl.yaml 并提交。模型、数据、日志及权重不进入 Git。

## 从输入到预测

1. train.sh 保存 Git 版本、工作区状态和配置快照，调用 train.py。datasets/funet/vitl.yaml 的 data 相对于仓库根目录。输入为 ../datasets/Funet/extracted/INERVE-{Train,Valid,Test}Set/，其中 Frame/数字.png 对应 GT/数字.jpg。
2. datasets/funet/data.py 检查同名配对与尺寸。GT 灰度 ≥128 为前景，避开 JPEG 非零背景。evals.segmentation_frozen.eval.SegmentationPairTransform 做图像双线性缩放、ImageNet 归一化和标签最近邻缩放。保留空标签与训练集末批。
3. train.py 的 load_encoder 调用 evals.image_classification_frozen.models.init_module，动态载入 evals.segmentation_frozen.modelcustom.vit_encoder_segmentation。单图复制为两帧，vit_large_rope 从第 24 层输出 196 个 1024 维图块向量。严格验证 SHA-256、参数键、逐项张量值及冻结状态。
4. encode 在无梯度模式下提取固定 FP32 特征并仅缓存于显存。没有随机增强。若解冻编码器或引入每轮随机增强，必须改用在线编码。
5. src.models.segmentation.MaskFormerSegmentationHead 将特征恢复为空间网格，像素解码器与两层查询解码器生成主掩码和辅助掩码。单查询输出的是前景分数，没有类别分支。优化器只接收 head.parameters()。
6. evals.segmentation_frozen.losses.BinarySegmentationLoss 计算 BCE + Dice 损失 + 0.5 × 结构损失，另加 0.25 × 辅助损失。沿用原版 WarmupCosineLRSchedule 和 CosineWDSchedule，AdamW 学习率 0.001 到 0.0005，权重衰减 0.01 到 0.005，无预热。
7. 每轮验证全部 680 张，按平均 Dice 严格提升保存最优头。20 轮结束后加载 best.pt 并首次读取测试集。evals.segmentation_frozen.metrics.compute_binary_segmentation_metrics 按图计算，批间按样本数加权，概率 >0.5 为前景，MAE 使用连续概率。

## 复现实验和解释

论文第 9 页描述冻结探测，第 14 页表 8 报告息肉 Dice 与 MAE。分割头结构和损失来自 8b6acffd16 的 configs/foundation_dense_tasks/vjepa2/CVC-12K 示例。该示例是流程测试。224 像素、批量 16、20 轮、随机种子 42 是本项目首轮设置，不宣称复现论文完整配方。

当真实和预测都为空时原版 Dice、IoU 记 1。验证集 012800 和测试集 012801 像素完全相同，标注不同。保留原划分，另报排除该测试帧的敏感性分析和非空真值子集结果。未确认患者级独立性。所有统计按缩放后的标签计算。

## 输出索引

每次运行位于 downstream_segmentation/runs/YYYY-MM-DD/名称_HHMMSS/。

- config.yaml、commit.txt、git_status.txt 和各划分 txt 记录配置、代码状态和帧顺序（训练实际按轮打乱）。
- checkpoints/best.pt 与 latest.pt 保存分割头、优化器、轮次和验证指标。使用时仍需 datasets/funet/vitl.yaml 指定的 ViT-L 编码器。
- train_logs/console.log 与 epochs.csv 记录运行日志、训练与验证的 Loss、Dice 和 MAE。
- results/ 内的 loss.png、dice.png、mae.png 各绘制训练和验证两条曲线。可在环境中执行 python downstream_segmentation/plot.py 运行目录 重新绘制。
- results/test.json 与 test_frames.csv 分别保存汇总和逐帧测试结果。不得用这些结果调整当前实验的选模标准。

## 质量检查

在仓库根目录激活 surgmotion 环境。用实际运行目录替换下方路径。检查点复核会检查每轮记录、样本数、最优轮次、优化器累计步数，并从逐图结果重算测试指标。

```bash
PYTHONPATH=. python downstream_segmentation/test_funet.py
python downstream_segmentation/verify_run.py downstream_segmentation/runs/2026-12-21/FUNET-F01_vitl_frozen_maskformer_031539
```

## 数据集扩展与历史兼容

训练、验证、回放和绘图共用根目录脚本。增加数据集时，在 datasets/ 下新增适配器和 YAML，并在 datasets/__init__.py 注册。适配器提供图像路径列表 frames，按索引返回图像张量、二值标签和帧编号。使用 CONFIG 指定文件，同时传入实验名。仅在 Funet 配置中指定要额外排除的重复帧。

FUNET-F01 的配置早于 dataset 字段，读取时按 funet 处理。F01 原始选模指标为验证 IoU，第 17 轮也是验证 Dice 最高轮；不修改旧结果。其历史日志中训练集只有 Loss。新实验按验证 Dice 最大值选模，平分取较早轮。Dice 对前景概率大于 0.5 的区域计算，MAE 为连续概率与标签的平均绝对差。训练指标是训练期间每批更新前的样本加权均值，验证指标在每轮训练结束后计算。

## 测试集图像复核

在仓库根目录执行以下命令。图像及预测仅保存在被 Git 忽略的运行目录。

```bash
conda activate surgmotion
export PYTHONPATH=. CUDA_VISIBLE_DEVICES=1
run=downstream_segmentation/runs/2026-12-21/FUNET-F01_vitl_frozen_maskformer_031539
python downstream_segmentation/predict_masks.py "$run"
python downstream_segmentation/visualize.py "$run"
python downstream_segmentation/plot.py "$run" dice mae
```

predict_masks.py 重载最佳检查点，核对逐帧重叠指标并保存 results/replay_masks.npz。visualize.py 生成 results/visualizations/ 下的四栏图，颜色分别表示重叠（绿）、漏检（蓝）、误报（橙红）。GT 与预测在评测网格上叠加，像素数按该网格统计。MAE 从原始逐帧结果读取。高分组要求有前景，低分组包含完全漏检和低重叠，空标注组优先选择误报面积大的帧。抽样尽量拉开数字编号，不能据此认定不同病例。选例用于定性分析，不代表平均水平。

## FUNET-F02 冻结编码器对照

保留 vitl.yaml 作为 F01 默认配置。F02 只替换编码器文件和校验值，使用相邻 vjepa2-SpineEndo 仓库的 SM-F01 第 18 轮 best_encoder.pt。加载头部检查点时读取该次运行的 config.yaml，切勿为 F02 搭配 F01 编码器。以下命令会重新训练，请先确认没有同名作业。

~~~bash
CONFIG=downstream_segmentation/datasets/funet/vitl_sm_f01_e18.yaml GPU=1 \
  bash downstream_segmentation/train.sh FUNET-F02_sm_f01_e18_vitl_frozen_maskformer
~~~

回放采用与训练评估相同的整集特征缓存与分批索引，避免直接前向和缓存路径在阈值附近产生掩码差异。原运行的 Test.txt 不会被覆盖。

## PELD 多实例对照

在本仓库根目录先确认 GPU 空闲。使用同一个 surgmotion 环境，需要 scipy、OpenCV。两个脚本参数示例如下，重复调用会新建运行。

~~~bash
GPU=0 CONFIG=downstream_segmentation/datasets/peld/official.yaml bash downstream_segmentation/train.sh PELD-F01_vitl_instance_maskformer
GPU=1 CONFIG=downstream_segmentation/datasets/peld/sm_f01_e18.yaml bash downstream_segmentation/train.sh PELD-F02_vitl_instance_maskformer
~~~

直接读取 ../datasets/PELD 原图与多边形，ID 0–3 沿用数据目录 classes.txt 推断名称，尚无发布方映射表。split.csv 只保留现有 PELD 分组清单的编号、集合与组号。按相邻编号或中心区域高相关性分组，排除 0769、0770、0921、0922 四个标注冲突的重复项，剩余 486/60/60。非官方患者划分，不能据此认定病例独立。

train_instances.py 复用 train.load_encoder 冻结 ViT-L。实例头继承 MaskFormerSegmentationHead，保留 10 个查询，分别输出四类加空类别的 logits 和独立掩膜。每个标注多边形单独栅格化。匈牙利匹配采用类别概率、BCE 和软 Dice，分类含未匹配查询，掩膜损失仅在匹配对计算。验证逐轮按 224 网格的四类宏平均实例 AP50–95 选模，同分取早。训练集与验证集的语义 Dice、IoU 为分类型跨帧汇总像素后等权平均，非空类别胜出的查询按类别合并，掩膜概率严格大于 0.5；语义 MAE 取对应查询最大掩膜概率。测试只在选模后评估。

AP 每个非空查询取最高前景类别，以类别概率乘掩膜内平均概率排序，同图同类一对一贪心匹配，0.50–0.95 共 10 个 IoU 阈值与 101 点插值。未按置信度截断，未应用 NMS。该评估口径与原图尺度 YOLO 指标不能直接横比。results/instances.npz 按测试 ID 保存独立查询掩膜、类别概率、分数、四类语义并集以及逐实例 GT，填充的标签为 -1。

在仓库根目录指定两次运行的目录，执行 PYTHONPATH=. python downstream_segmentation/compare_peld.py "$F01" "$F02" 即可核对初始头、配置和数据划分，重算 AP 与语义 Dice，并将 paired.csv、comparison.png、examples.png 写入第二次运行的 results。对照图按真值选择重复类别及固定间隔样例，轮廓编号为类别 ID 与本图实例序号，两模型之间不共享序号。当前 1280×720 整幅缩放为 224×224，未做等比例填充。
