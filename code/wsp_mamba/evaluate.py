"""加载一次 WSP-Mamba 权重，评估固定划分里的有效窗口。"""

from pathlib import Path

import numpy as np
import torch

if __package__:
    from .blocks import select_scan_backend
    from .config import FORMAT_VERSION, MODEL_NAME, get_settings, model_options, validate_settings
    from .dataset import WindowDataset, load_sequences, make_loader
    from .model import WSPMamba
else:
    from blocks import select_scan_backend
    from config import FORMAT_VERSION, MODEL_NAME, get_settings, model_options, validate_settings
    from dataset import WindowDataset, load_sequences, make_loader
    from model import WSPMamba

from data_utils import read_json, validate_membership, write_csv  # 单独导出 BPM 门控，保留公共报告格式。
from evaluation_reports import _metrics, save_evaluation_reports
from resnet_result_reports import save_result_workbook
from training_acceleration import PERFORMANCE_KEYS, PrecisionPolicy, transfer_tensor
import inference_speed  # 六个模型共用同一套单窗测速。
from training_console import PhaseProgress
from wall_runtime import (_batch_forward, _batch_loss_sum, _phase_metrics, _phase_start, load_weights,
                          make_criterion, setup_environment, training_run_sort_key)

BEST_LOSS_FILE = "best_model.pt"
BEST_TRANSITION_FILE = "best_transition_f1.pt"
POWER_SNAPSHOT = "power_settings.csv"
PHASE_TITLES = {"train": "训练集重评", "val": "验证", "test": "测试"}
PHASE_DIRS = {"train": ".", "val": "validation", "test": "evaluation"}


def completed_runs(output_root, specified):
    """按新到旧读取此模型完整运行的选模信息。"""
    if specified:
        candidates = [Path(specified)]
    else:
        candidates = [path.parent for path in Path(output_root).glob("*/training_summary.json")]
        candidates.sort(key=training_run_sort_key, reverse=True)
    for run in candidates:
        manifest = run / "training_summary.json"
        if not manifest.is_file():
            continue
        summary = read_json(manifest)
        if (summary.get("completed") and summary.get("format_version") == FORMAT_VERSION
                and summary.get("model_name") == MODEL_NAME and (run / BEST_LOSS_FILE).is_file()):
            yield run, summary


def select_checkpoint(run, summary, selector):
    """验证选择的权重文件确实存在。"""
    use_transition = selector == "transition_f1"
    file = BEST_TRANSITION_FILE if use_transition else BEST_LOSS_FILE
    epoch = summary["best_transition_f1_epoch" if use_transition else "best_epoch"]
    if epoch is None or not (run / file).is_file():
        raise ValueError(f"{run} 没有可用的 {file} 权重，请检查该次验证的转变样本。")
    return file, epoch


def restore_run(current):
    """读取训练时保存的模型、数据参数，仅允许评估修改运行资源。"""
    found = next(completed_runs(current["output_root"], current["evaluation_run_dir"]), None)
    if found is None:
        raise ValueError("找不到已完成的 WSP-Mamba 训练，请检查 EVALUATION_RUN_DIR。")
    run, summary = found
    settings = read_json(run / "config.json")
    operational = (
        "data_root", "device", "cpu_threads", "num_workers", "evaluation_batch_size",
        "progress_mode", "progress_refresh_seconds", "plain_log_interval_seconds",
        "evaluation_split", "evaluation_epoch", "mamba_backend",
    ) + PERFORMANCE_KEYS
    settings.update({name: current[name] for name in operational if name in current})
    validate_settings(settings)
    file, epoch = select_checkpoint(run, summary, current["evaluation_epoch"])
    reports = run / "transition_f1_evaluation" if file == BEST_TRANSITION_FILE else run
    return run, settings, file, epoch, reports


def restore_data(run, settings):
    """验证图温、标注与功率快照后，使用训练时冻结的窗口。"""
    split = read_json(run / "split_snapshot.json")
    validate_membership(split["records"])
    snapshot = read_json(run / "dataset_snapshot.json")
    sequences, fingerprint = load_sequences(split["records"], settings, (run / POWER_SNAPSHOT).read_bytes())
    if fingerprint != snapshot["fingerprint"]:
        raise ValueError("当前图温、标注或功率输入与训练快照不一致，请核对原数据版本。")
    return sequences, snapshot["windows"], read_json(run / "normalization.json")


def restore_model(run, settings, file, device):
    """从完整权重恢复网络及 BPM 参考向量。"""
    configuration = read_json(run / "model_config.json")
    options = configuration["model_settings"]
    if options != model_options(settings, options["reference_count"]):
        raise ValueError("保存的模型结构与训练配置不一致。")
    backend = select_scan_backend(settings["mamba_backend"], device)
    print(f"Mamba SSD 后端：{backend}", flush=True)
    model = WSPMamba(options, scan_backend=backend).to(device)
    load_weights(model, run / file, device)
    return model, make_criterion(configuration["class_weights"], device)


def forward_batch(model, batch, dataset, criterion, device):
    """训练缓存与真实图像使用同一个分类头，标签不传给门控。"""
    settings = dataset.settings  # 读取设备传输选项。
    if isinstance(batch, dict):
        if not model.dual_bpm:
            return (*_batch_forward(model, batch, dataset, criterion, device), None)  # 基础模型及旧版评估。
        images = transfer_tensor(batch["images"], device, settings)  # 灰度图或去重后的图像。
        histories = transfer_tensor(batch["temperatures"], device, settings)  # 截止当前时刻的图温功率记录。
        inverse = batch["inverse"]  # 无复用时为 None。
        if inverse is not None:
            inverse = transfer_tensor(inverse, device, settings)  # 恢复窗口内的时间次序。
        logits, gate = model(images, histories, inverse, return_gate=True)  # 逐窗推理并保留门控打分。
        labels, indices = batch["labels"], batch["indices"]  # 仅用于损失及报告。
        sampled, actual = batch["nominal_image_frames"], batch["encoded_image_frames"]  # 保留吞吐统计。
    else:
        features, labels, indices = batch[:3]  # 全部冻结阶段共享整窗缓存。
        tokens = transfer_tensor(batch[3], device, settings) if len(batch) == 4 else None  # 新 BPM 缓存。
        features = transfer_tensor(features, device, settings)  # 读取未修正的整窗特征。
        logits, gate = model.classify_features(features, tokens, return_gate=True)  # 复用原分类头。
        indices, sampled, actual = indices.tolist(), 0, 0  # 缓存阶段不重复做图像编码。
    loss = criterion(logits.float(), transfer_tensor(labels, device, settings))  # 三分类逐窗主损失。
    return loss, logits, labels.tolist(), indices, sampled, actual, gate  # gate 是 Sigmoid 前的分数。


def gate_focal_loss(logits, current, targets, gamma):
    """稳定→熔断为正，稳定→稳定为负，其他窗口不参与辅助损失。"""
    valid = (current == 0) & ((targets == 0) | (targets == 2))  # 配置校验固定类别顺序。
    signed = torch.where(targets == 2, logits.float(), -logits.float())  # 统一为真值方向的打分。
    ce = torch.nn.functional.softplus(-signed)  # 稳定计算负对数概率。
    focal = ce * (-torch.expm1(-ce)).clamp_min(1e-8).pow(gamma)  # 无额外正负类权重。
    masked = focal.masked_fill(~valid, 0.0)  # 不合格窗口梯度为零。
    return masked.sum() / valid.sum().clamp_min(1)  # 整批没有合格窗口时辅助项为零。


def run_loader(model, loader, criterion, device, precision, phase, *, optimizer=None, epoch=None, epochs=None):
    """同一批次前向用于训练或验证。验证时只计算一次，完整结果供报告复用。"""
    training = optimizer is not None
    model.train(training)
    started = _phase_start(device)
    dataset = loader.dataset
    progress = PhaseProgress(len(loader), dataset.settings, phase, epoch, epochs)
    total_loss, nominal, encoded = 0.0, 0, 0
    labels, scores, indices = [], [], []
    gates, auxiliary_sum, objective_sum = [], 0.0, 0.0  # 门控按实际窗口顺序记录，不改变选模损失。
    try:
        with torch.set_grad_enabled(training):
            for number, batch in enumerate(loader, start=1):
                if training:
                    optimizer.zero_grad(set_to_none=True)
                with precision.context():
                    losses, logits, targets, positions, sampled, actual, gate = forward_batch(
                        model, batch, dataset, criterion, device,
                    )
                total_loss += _batch_loss_sum(losses)
                objective = losses.mean()  # 保留原三分类归约。
                if gate is not None:
                    current = [dataset.windows[i]["current_label"] for i in positions]  # 仅辅助监督使用。
                    aux = gate_focal_loss(gate, torch.as_tensor(current, device=device),
                                          torch.as_tensor(targets, device=device), dataset.settings["bpm_focal_gamma"])
                    objective = objective + dataset.settings["bpm_loss_weight"] * aux  # λ 只缩放辅助损失。
                    eligible = sum(c == 0 and y in (0, 2) for c, y in zip(current, targets))  # 按有效数汇总。
                    auxiliary_sum += aux.detach().item() * eligible  # 统计时剔除整批无监督的情况。
                    objective_sum += _batch_loss_sum(objective) * len(targets)  # 按批大小汇总实际反传目标。
                    gates.append(gate.detach().float().sigmoid().cpu().numpy())  # 分离梯度，仅保留每窗 g。
                if training:
                    precision.backward_step(objective, model, optimizer)  # 验证和测试不更新参数。
                labels.extend(targets)
                indices.extend(positions)
                scores.append(torch.softmax(logits.detach().float(), dim=-1).cpu().numpy())
                nominal += sampled
                encoded += actual
                window = dataset.windows[positions[-1]]
                progress.update(number, total_loss / len(indices), window["sequence_id"], window["layer_id"])
    finally:
        progress.close()
    if not indices:
        raise ValueError(f"{phase}没有有效预测窗口。")
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.concatenate(scores, axis=0)
    predictions = scores.argmax(axis=1)
    metrics = _metrics(labels, predictions, dataset.settings["class_names"])
    _phase_metrics(metrics, total_loss, len(indices), device, started, nominal, encoded)
    result = dict(metrics=metrics, labels=labels, scores=scores, predictions=predictions, indices=indices)
    if gates:
        values = np.concatenate(gates)  # 与 indices 一一对应。
        result["bpm_gate"] = values  # 回放与离线报告共用此次推理。
        stable = np.asarray([dataset.windows[i]["current_label"] == 0 for i in indices])  # 当前真值稳定。
        positive, negative = stable & (labels == 2), stable & (labels == 0)  # 只统计指定转变。
        count = int(positive.sum() + negative.sum())  # 辅助监督的实际样本数。
        metrics["bpm_gate_loss"] = auxiliary_sum / count if count else None  # 缺失不按零报告。
        metrics["bpm_g_mean"] = float(values.mean())  # 全部窗口的门控均值。
        if training:
            metrics["bpm_objective"] = objective_sum / len(indices)  # 含辅助项的实际训练目标。
        for group, mask in (("positive", positive), ("negative", negative)):
            metrics[f"bpm_{group}_count"] = int(mask.sum())  # 同时给出分母。
            metrics[f"bpm_{group}_g_mean"] = float(values[mask].mean()) if mask.any() else None  # 缺类留空。
    return result


def save_reports(destination, dataset, result, phase):
    """调用公共结果报告和三页 Excel 总表。"""
    settings = dataset.settings
    names = settings["class_names"]
    save_evaluation_reports(destination, dataset, result, names, phase)
    if "bpm_gate" in result:
        fields = ["sequence_id", "layer_id", "end_seq_idx", "target_seq_idx", "current_state", "target_state"]
        rows = []  # 独立逐窗表便于按墙排查高门控误报。
        for index, g, pred in zip(result["indices"], result["bpm_gate"], result["predictions"]):
            row = {key: dataset.windows[index][key] for key in fields}  # 保留实际时间索引和标签。
            rows.append(dict(row, bpm_gate=float(g), predicted_state=names[pred]))  # g 不等于熔断概率。
        write_csv(destination / "bpm_gates.csv", rows, list(rows[0]))  # 不修改公共评估逻辑。
    if phase != "train":
        # 通用报告包含逐类柱图，WSP-Mamba 按本课题的输出约定保留矩阵和曲线。
        for folder in (destination, destination / "breakoff_layers"):
            (folder / "class_metrics.png").unlink(missing_ok=True)
        save_result_workbook(destination.parent, MODEL_NAME, result["checkpoint"],
                             result["model_epoch"], settings["future_frames"], names)


def main(current=None):
    current = get_settings() if current is None else current
    run, settings, checkpoint, epoch, report_root = restore_run(current)
    device = setup_environment(settings)
    model, criterion = restore_model(run, settings, checkpoint, device)
    precision = PrecisionPolicy(settings, device)
    sequences, windows, normalization = restore_data(run, settings)
    choice = current["evaluation_split"]
    phases = {"all": ("train", "val", "test"), "both": ("val", "test")}.get(choice, (choice,))
    if inference_speed.SPEED_MODE != "off":  # 在 code/inference_speed.py 统一设置六个模型的测速模式。
        phase = phases[-1]  # 只测所选的最后一个集合，both 和 all 均只测测试集。
        samples = WindowDataset(sequences, windows[phase], settings, normalization)  # 按所选权重恢复真实输入。
        inference_speed.benchmark(model, samples, device, precision, report_root / PHASE_DIRS[phase],  # 单窗测速不改评估批量。
                                  phase, checkpoint, epoch)  # 与本次评估使用同一份权重及精度。
        if inference_speed.SPEED_MODE == "only":  # 仅测速时跳过原有整集推理和报告。
            return report_root  # 已有准确率和图表保持不变。
    for phase in phases:
        dataset = WindowDataset(sequences, windows[phase], settings, normalization)
        loader = make_loader(dataset, settings, device)
        result = run_loader(model, loader, criterion, device, precision, PHASE_TITLES[phase])
        result.update(model_epoch=epoch, checkpoint=checkpoint)
        destination = report_root / PHASE_DIRS[phase]
        save_reports(destination, dataset, result, phase)
        print(f"{PHASE_TITLES[phase]}完成，准确率 {result['metrics']['accuracy']:.2%}。报告 {destination}", flush=True)
    return report_root


if __name__ == "__main__":
    main()
