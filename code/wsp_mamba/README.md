# WSP-Mamba

用当前和过去的图像、温度、激光功率设定值，预测未来指定帧的稳定、顶丝或熔断状态。

- **Atto → SWME**。ConvNeXt V2-Atto 保留四阶段，在 640×640 输入下输出 20×20×320 特征图。通道投影至 96，依次经过 **RW-M** 与 **SW-M** 后逐帧汇聚。边缘窗口使用实际格子，避免把相对边缘拼入同一窗。
- **短温度 TCN → DGF**。短温度保留 40 个时间位置。图像查询短温度，视觉和交互特征分别经过门控与残差，然后沿时间汇总。
- **长温度 TCN、功率 MLP**。独立编码最多 168 个温度点和 84 个功率设定值。和 DGF 汇总拼成 144 维基础窗口向量。
- **BPM → 分类头**。单条训练参考提供逐帧图温特征和 144 维整窗向量。时序交叉注意力负责读取内容，整窗门控控制残差强度。保留 144 维输入，继承并微调 foundation 分类头。

## 在 IDE 中怎么运行

1. 共用项目的 `code/split_data.py`、已配对墙数据、功率表和 `data_config.py`。训练按已保存的整墙划分和训练层清单读窗，验证和测试使用各自完整墙的有效窗口。
2. 在本目录 `config.py` 选择 `FUTURE_FRAMES`。首次对照用 `IMAGE_SAMPLING = "all"`。比较少帧时保留 `WINDOW_SIZE = 20`，设 `IMAGE_SAMPLING = "uniform"`，再用 `IMAGE_STEPS = 5` 或 `6`。温度和功率的历史范围沿用相同口径。
3. 已有匹配的 foundation 可直接跳至第 4 步。需要新训练时，用 `TRAIN_STAGE = "foundation"` 在 IDE 运行 `train.py`。`ATTO_WEIGHTS_FILE` 已指向项目根目录下的 `weights/pretrained/convnextv2_atto_1k_224_ema.pt`。上传时按相同位置放置这份权重。留空时可用 PyTorch 缓存或下载 [Atto 官方权重](https://dl.fbaipublicfiles.com/convnext/convnextv2/im1k/convnextv2_atto_1k_224_ema.pt)。临时验证代码时可将 `ATTO_PRETRAINED` 设为 `False`。
4. 在 `REFERENCE_WINDOWS` 中填写（训练墙文件夹名, 层号, 目标熔断帧的原始编号）。编号取自 `frame_manifest.csv` 的 `source_frame_number`。程序按 `FUTURE_FRAMES` 定位历史末帧，筛选末帧稳定、目标帧熔断的有效训练窗口。基础训练完成后，设 `TRAIN_STAGE = "bpm"` 并运行 `train.py`。建库后将两端的实际帧号写入 `reference_manifest.csv`。仍可用 `FOUNDATION_RUN_DIR` 指定基础权重的运行目录。两阶段共用同一提前量、实际选图位置、图温功率版本和窗口清单。
5. 在 IDE 运行 `evaluate.py`，默认评估测试集。`EVALUATION_RUN_DIR` 可指定某次运行。`EVALUATION_EPOCH = "transition_f1"` 选择另一份权重，设 `EVALUATION_SPLIT = "both"` 可在同一总表汇总该权重的验证和测试。`predict.py` 支持对运行快照中的一面墙做离线回放。
  
`MAMBA_BACKEND = "auto"` 在可用的 CUDA 环境优先用 [Mamba 官方 SSD 核](https://github.com/state-spaces/mamba)。普通 PyTorch 路径也执行同一因果 SSD，可用于本地核对。云端若需优化，可按官方环境说明安装 `mamba-ssm`，再通过启动行核对所用后端。CPU 运行 640×640 批量训练耗时较长。

## 双分支 BPM

- 默认 `TRAIN_STAGE = "bpm"`、`BPM_VARIANT = "full"`，H20、20 张图、一对 SWME。先核对匹配的基础运行，留空目录会寻找最近的兼容结果，控制台与 `foundation.json` 记录选中目录及轮次。旧版拼接 BPM 仍可用原配置评估，不能作为新版训练的起点。
- 在冻结的编码器上重新提取一次训练和验证缓存。每窗保留 DGF 池化前的逐帧表示和原始整窗向量。参考帧数随实际选图位置改变，交叉注意力至少需要两个时间位置。目标熔断帧只用于定位与监督。运行权重保存两种参考表示，评估时无需重新构建参考。
- 时序分支用当前帧查询参考序列，单头缩放点积注意力沿参考时间归一化，再投影回 96 维。门控分支对两个整窗向量共享 144→64 投影，计算余弦相似度。Sigmoid 的正斜率初始约为 10，中心初始为训练集相似度中位数，两者均参与训练。投影回图温特征的输出层零初始化，初始评估分数与基础模型一致。
- 每窗用一个 g 缩放时间修正量，再与当前图温特征相加并沿时间平均。代码利用均值的线性性质复用原图温均值。长温度和功率特征保持原样。
- 三分类沿用原有带权主损失。稳定→熔断和稳定→稳定分别为门控正负样本，其他窗口不计入辅助项。训练目标为主损失加 `BPM_LOSS_WEIGHT` 倍的二元 Focal Loss，默认系数 0.2，`BPM_FOCAL_GAMMA` 默认 2，不额外加类别权重。无有效正负样本的批次仅训练主任务。验证按原加权交叉熵和稳定转熔断 F1 保存权重。
- `history.csv` 的 `train_loss` 为主损失，`train_bpm_objective` 为实际训练目标，另列门控损失、正负样本数量和 g 均值、斜率与中心。验证和评估的 `bpm_gates.csv`、单墙回放的 `bpm_gate` 用于排查逐窗行为。g 表示参考注入强度，不能直接解释成熔断概率。

## 消融

| 要验证的部分 | 配置 |
| --- | --- |
| 移位窗口 | `SHIFT_SECOND_BLOCK = False`。两块均为规则分窗，保留两套独立权重。 |
| 图温双门控融合 | `USE_DGF = False`。图像与短温度分别汇总，拼接后投影至同一融合维度。 |
| 仅时序注意力 | `BPM_VARIANT = "attention"`，直接加时序残差，无门控损失。 |
| 仅整窗门控 | `BPM_VARIANT = "gate"`，门控缩放固定整窗参考的投影，不做逐帧交叉注意力。 |
| 双分支 | `BPM_VARIANT = "full"`，同时使用时序注意力和门控。取相同的 foundation 权重作上述对照。 |
| 历史冻结头对照 | `TRAIN_STAGE = "frozen_head"` 仍按旧方案随机重建分类头，与继承分类头的 BPM 存在初始化差异。 |

每组用同一预测跨度与划分比较。验证损失和稳定转熔断 F1 各选一份权重。运行目录包含 `history.csv`、训练曲线、混淆矩阵、验证和测试的总体及熔断层评估、逐窗结果、层事件统计与 `评估总表.xlsx`。换提前量或改编码结构后，可以按新的配置训练基础模型并建立对应的参考库。
