"""六个模型共用的单窗测速。直接在各模型的 evaluate.py 中运行，训练不调用。"""

from copy import copy  # 独立设置测速时的数据打包方式。
from time import perf_counter  # CPU 计时使用单调高精度时钟。

import numpy as np  # 汇总各窗口的耗时分布。
import torch  # 关闭梯度并使用 CUDA 事件测量设备上的前向时间。

from data_utils import write_csv  # 沿用可在 Excel 中打开的 UTF-8 表格。
from training_acceleration import transfer_tensor  # 复用评估时的设备传输设置。


SPEED_MODE = "both"  # "both" 测速并评估，"only" 仅测速，"off" 仅原评估。六个模型共用。
WARMUP_WINDOWS = 30  # 热身窗口不计入统计，排除首次编译等开销。
MEASURE_WINDOWS = 300  # 依次测量真实窗口，每次只输入一个窗口。
TARGET_FPS = 25.0  # 每秒收到多少帧新图像，按每帧预测一次计算时限。


def _summary(scope, durations, budget_ms):  # 各口径分别统计，不把批量吞吐当成逐帧速度。
    times = np.asarray(durations, dtype=np.float64)  # 时长单位均为毫秒。
    mean = float(times.mean())  # 以总时间计算能完成的预测次数。
    p50, p95, p99 = np.percentile(times, [50, 95, 99])  # 分位数能反映偶发的慢窗口。
    wait_ms, peak_wait_ms = 0.0, 0.0  # 模拟固定到帧间隔、单队列、不丢帧的串行服务。
    for duration in times:  # 上一窗未完成时，下一帧到达后须等待。
        wait_ms = max(0.0, wait_ms + float(duration) - budget_ms)  # 每到一帧，队列消化一个帧间隔。
        peak_wait_ms = max(peak_wait_ms, wait_ms)  # 含最后一窗对下一帧造成的等待。
    return {  # 不对单窗 FPS 直接求平均。
        "测速范围": scope, "预测次数每秒": round(1000.0 / mean, 3),  # 每个窗口只输出一次预测。
        "平均ms": round(mean, 3), "P50ms": round(float(p50), 3),  # 均值和中位数。
        "P95ms": round(float(p95), 3), "P99ms": round(float(p99), 3),  # 尾部延迟。
        "最大ms": round(float(times.max()), 3), "单窗超时数": int(np.sum(times > budget_ms)),  # 按未舍入的延迟比较。
        "单窗超时率%": round(float(np.mean(times > budget_ms)) * 100, 3),  # 不含等待前窗的排队时间。
        "定频串行模拟最大等待ms": round(peak_wait_ms, 3),  # 由帧率与各窗口耗时推算，非现场实测。
    }  # 返回 CSV 中的一行。


@torch.inference_mode()  # 测速不计算损失或梯度。
def benchmark(model, dataset, device, precision, destination, phase, checkpoint, epoch):
    """测量单窗串行推理，包含真实历史图像、温度和功率，不使用跨窗特征缓存。"""
    if SPEED_MODE not in ("only", "both"):  # 关闭测速时由评估入口跳过本函数。
        raise ValueError('SPEED_MODE 只能是 "only"、"both" 或 "off"。')  # 避免误写模式后意外重评。
    if WARMUP_WINDOWS < 0 or MEASURE_WINDOWS < 1 or not np.isfinite(TARGET_FPS) or TARGET_FPS <= 0:  # 检查公共设置。
        raise ValueError("热身窗口数应非负，正式窗口数和目标帧率必须为正。")  # 提示修正配置。
    if not len(dataset):  # 没有真实输入时不能报告速度。
        raise ValueError("测速集合没有可用窗口。")  # 不伪造零耗时。
    samples = copy(dataset)  # 不改变原评估数据集。
    samples.packed_images = True  # 六个模型均使用 uint8 灰度图，在模型内完成像素归一化。
    settings = samples.settings  # 使用当前权重对应的窗口和采样规则。
    count = min(MEASURE_WINDOWS, len(samples))  # 短集合只统计实际存在的窗口。
    start = min(WARMUP_WINDOWS, len(samples) - count)  # 集合足够长时，正式样本紧接热身样本。
    budget_ms = 1000.0 / TARGET_FPS  # 新帧到达前可用的计算时间。
    cuda = device.type == "cuda"  # CPU 和 GPU 使用各自适用的时钟。
    model.eval()  # 与验证、测试一致，禁用随机失活。
    if cuda:  # CUDA 前向异步执行，使用同一设备的事件计时。
        stream = torch.cuda.current_stream(device)  # 与模型计算使用同一条默认执行流。
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)  # 重复利用事件。
        torch.cuda.synchronize(device)  # 排除加载权重等先前操作。
    forward_ms, ready_ms, replay_ms = [], [], []  # 分开保存模型、输入就绪和离线回放时间。
    print(f"单窗测速 | {phase} | batch=1 | 预热 {WARMUP_WINDOWS} 次，实测 {count} 次", flush=True)  # 首次编译可能较慢。
    last_notice = perf_counter()  # 长时间运行时报告进度，避免误认为程序卡住。
    for step in range(-WARMUP_WINDOWS, count):  # 负数序号只预热，不计入结果。
        index = (start + step) % len(samples)  # 仅短集合的热身可能循环，正式窗口不会重复。
        t0 = perf_counter()  # 离线回放包含图片读取、预处理和信号组窗。
        images, histories, _, _ = samples[index]  # 忽略未来标签，禁止用训练时缓存的特征替代图像。
        images, histories = images.unsqueeze(0), histories.unsqueeze(0)  # 一次一窗，保留全部选中的历史帧。
        t1 = perf_counter()  # 输入张量已在主机上准备好。
        images = transfer_tensor(images, device, settings)  # 传输本窗选中的全部图像。
        histories = transfer_tensor(histories, device, settings)  # 传输对应的温度和功率。
        with precision.context():  # 按当前评估实际使用的混合精度运行。
            if cuda:  # 传输完成之后才记录前向起点。
                begin.record(stream)  # 记录在设备时间线上。
            else:  # CPU 前向为同步调用。
                cpu_start = perf_counter()  # 只计模型调用本身。
            logits = model(images, histories)  # 含图像编码、时序、融合、可选 BPM 和分类头。
            if cuda:  # 在 Softmax 前结束纯模型计时。
                end.record(stream)  # 记录设备前向终点。
            else:  # CPU 同步结束。
                elapsed = (perf_counter() - cpu_start) * 1000.0  # 转为毫秒。
        scores = logits.float().softmax(dim=-1).cpu()  # 阻塞读回三类分数，等 GPU 计算完成。
        scores.argmax(dim=-1).item()  # 将分类决策的开销也计入单窗响应。
        t2 = perf_counter()  # 后续诊断及写表不计入推理。
        if not torch.isfinite(scores).all().item():  # 只检查已读回的 CPU 分数。
            raise ValueError(f"第 {index} 个窗口出现非有限分数，已停止测速。")  # 避免报告无效速度。
        if step >= 0:  # 仅记录正式测量。
            forward_ms.append(begin.elapsed_time(end) if cuda else elapsed)  # 已阻塞回读，可以安全查询事件时间。
            ready_ms.append((t2 - t1) * 1000.0)  # 含主机到设备传输、模型、回读及分类。
            replay_ms.append((t2 - t0) * 1000.0)  # 包括本机读图，沿用数据集的原图缓存。
        if t2 - last_notice >= 15.0:  # 在计时区间之外刷新，不干扰单次延迟。
            progress = f"预热 {WARMUP_WINDOWS + step + 1}/{WARMUP_WINDOWS}" if step < 0 else f"实测 {step + 1}/{count}"  # 说明阶段。
            print(f"单窗测速 | {progress}", flush=True)  # 最多每 15 秒提示一次。
            last_notice = t2  # 从本次报告后重新累计。
    first = samples.windows[start]  # 记录实际取图方案，方便复核不同模型用的输入。
    offsets = [idx - first["start_seq_idx"] + 1 for idx in first["image_indices"]]  # 位置从 1 开始。
    backend = next((m.backend for m in model.modules() if type(m).__name__ == "MambaSequence"), "")  # 记录实际 SSD 实现。
    meta = {  # 写入每行，便于多个实验拼表。
        "模型": settings["model_name"], "阶段": settings.get("train_stage", ""), "集合": phase,  # 区分基线和 BPM。
        "权重": checkpoint, "轮次": epoch, "预测帧数": settings["future_frames"],  # 定位同一预测任务。
        "历史跨度": settings["window_size"], "输入图数": len(offsets), "取图位置": ";".join(map(str, offsets)),  # 取实际窗口。
        "分辨率": f"{images.shape[-1]}x{images.shape[-2]}", "批量": 1, "预热次数": WARMUP_WINDOWS,  # 保留硬件负担。
        "实测窗口数": count, "首窗索引": start, "目标FPS": TARGET_FPS, "时限ms": round(budget_ms, 3),  # 实测与时限。
        "设备": torch.cuda.get_device_name(device) if cuda else "CPU", "精度": precision.description()["compute_dtype"],  # 当前设备。
        "Mamba后端": backend, "PyTorch": torch.__version__, "CPU线程": torch.get_num_threads(),  # 复现测速条件。
    }  # 报告保存在所选权重对应的结果目录。
    rows = []  # 三个统计范围互相包含，不能相加。
    for scope, durations in (("纯模型前向", forward_ms), ("输入就绪至分类", ready_ms), ("含读图与组窗的离线回放", replay_ms)):  # 同一次推理。
        row = _summary(scope, durations, budget_ms)  # 分别统计每个口径。
        rows.append({**row, **meta})  # 附上可复核的配置信息。
        print(f"{scope} | {row['预测次数每秒']:.2f} 次/秒 | 平均 {row['平均ms']:.2f} ms | "  # 打印平均响应。
              f"P95 {row['P95ms']:.2f} ms | P99 {row['P99ms']:.2f} ms | "  # 同时报告尾部延迟。
              f"超过 {budget_ms:g} ms {row['单窗超时数']}/{count}", flush=True)  # 帮助判断时间余量。
    path = destination / "inference_speed.csv"  # 独立文件，不覆盖已有精度报告。
    write_csv(path, rows, list(rows[0]))  # 按表头顺序保存三组结果。
    print(f"测速表 {path}，未计相机采集、通信和排队。", flush=True)  # 明确系统边界。
