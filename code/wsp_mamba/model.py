"""WSP-Mamba 从历史三模态输入到未来指定帧的三分类分数。"""

import torch
from torch import nn

if __package__:
    from .backbone import ConvNeXtV2Atto
    from .blocks import BreakOffPrecursorMatching, DualBranchBPM, DualGatedFusion, ShiftedWindowMambaEncoder, temperature_tcn
else:
    from backbone import ConvNeXtV2Atto
    from blocks import BreakOffPrecursorMatching, DualBranchBPM, DualGatedFusion, ShiftedWindowMambaEncoder, temperature_tcn


class WindowEncoder(nn.Module):
    """图像、长短温度和功率分支，产出 BPM 前的窗口向量。"""

    def __init__(self, options, scan_backend):
        super().__init__()
        image_width = options["swme_width"]
        self.history_sizes = (options["short_temperature_steps"], options["long_temperature_steps"],
                              options["power_steps"])
        self.image_imagenet_normalization = options["image_imagenet_normalization"]
        self.freeze_image_backbone = options["freeze_image_backbone"]
        self.atto = ConvNeXtV2Atto()
        self.image_projection = nn.Conv2d(self.atto.widths[-1], image_width, 1)
        self.swme = ShiftedWindowMambaEncoder(
            image_width, options["spatial_window_size"], options["spatial_shift_size"],
            options["mamba_state_dim"], options["mamba_head_dim"], scan_backend,
            options["shift_second_block"], pairs=options.get("swme_pairs", 1),  # 旧权重按一对构建。
        )
        short_widths = options["short_temperature_channels"]
        long_widths = options["long_temperature_channels"]
        self.short_temperature = temperature_tcn(options["short_temperature_kernel"], short_widths, options["dropout"])
        self.long_temperature = temperature_tcn(options["long_temperature_kernel"], long_widths, options["dropout"])
        self.power = nn.Sequential(nn.Linear(options["power_steps"], 32), nn.GELU(),
                                   nn.Linear(32, options["power_feature_dim"]))
        self.use_dgf = options["use_dgf"]
        if self.use_dgf:
            self.fusion = DualGatedFusion(image_width, short_widths[-1], options["dgf_heads"], options["dropout"])
        else:
            # DGF 的对照仍使用图像与短温度，并给下游同样宽度的融合向量。
            self.fusion = nn.Linear(image_width + short_widths[-1], image_width)
        self.feature_dim = image_width + long_widths[-1] + options["power_feature_dim"]

        self.register_buffer("imagenet_mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1),
                             persistent=False)
        self.register_buffer("imagenet_std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1),
                             persistent=False)
        if self.freeze_image_backbone:
            self.atto.requires_grad_(False)
            self.atto.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_image_backbone:
            self.atto.eval()
        return self

    def encode_frames(self, images):
        """对本批唯一灰度图计算空间特征，保留末端特征网格。"""
        if images.dtype == torch.uint8:
            images = images.float().div(255.0)
        images = images.expand(-1, 3, -1, -1)
        if self.image_imagenet_normalization:
            images = (images - self.imagenet_mean) / self.imagenet_std
        return self.image_projection(self.atto(images))

    def forward(self, frame_grids, histories, return_tokens=False):
        short, long, power = histories.split(self.history_sizes, dim=-1)
        image = self.swme(frame_grids)  # [批量, 图像帧数, SWME 通道]
        short_tokens = self.short_temperature(short).transpose(1, 2)
        if self.use_dgf:
            tokens = self.fusion(image, short_tokens)  # 保留当前窗口的逐帧图温特征。
            image_temperature = tokens.mean(dim=1)  # 与原 foundation 的汇总顺序一致。
        else:
            if return_tokens:
                raise ValueError("图温分支未启用 DGF，无法取出其逐帧特征。")
            image_temperature = self.fusion(torch.cat((image.mean(1), short_tokens.mean(1)), dim=-1))
        # 长温度末端的 TCN 感受野覆盖配置中的完整长历史。
        temperature = self.long_temperature(long)[..., -1]
        power_features = self.power(power.squeeze(1))
        window = torch.cat((image_temperature, temperature, power_features), dim=-1)  # 原始 144 维。
        return (window, tokens) if return_tokens else window  # 只在新版 BPM 中保留池化前序列。


class WSPMamba(nn.Module):
    """以相同接口执行基础分类、前兆匹配分类和同批图像编码复用。"""

    def __init__(self, options, scan_backend="torch"):
        super().__init__()
        self.options = dict(options)
        self.encoder = WindowEncoder(options, scan_backend)
        self.encoder_frozen = False
        self._build_head(options["reference_count"])

    def _build_head(self, reference_count):
        width = self.encoder.feature_dim
        self.bpm = None
        if reference_count and "bpm_variant" in self.options:
            self.bpm = DualBranchBPM(self.options, width)  # 新版只修改图温部分，分类头输入宽度保持不变。
        elif reference_count:  # 兼容旧版 176 维拼接头。
            self.bpm = BreakOffPrecursorMatching(
                width, reference_count, self.options["bpm_match_dim"], self.options["bpm_feature_dim"],
            )
            width += self.options["bpm_feature_dim"]
        hidden = self.options["classifier_hidden_dim"]
        self.classifier = nn.Sequential(nn.Linear(width, hidden), nn.GELU(),
                                        nn.Dropout(self.options["dropout"]),
                                        nn.Linear(hidden, self.options["num_classes"]))

    def initialize_backbone(self, pretrained, weights_file):
        if pretrained:
            self.encoder.atto.load_pretrained(weights_file)

    def freeze_encoder(self):
        self.encoder_frozen = True
        self.encoder.requires_grad_(False)
        self.encoder.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.encoder_frozen:
            self.encoder.eval()
        return self

    def reset_head(self):
        """保留原 frozen_head 无参考对照的随机初始化。"""
        self._build_head(0)  # 只在旧的无参考对照调用。
        self.classifier.to(next(self.encoder.parameters()).device)  # 新头移至编码器设备。

    @property
    def dual_bpm(self):
        return isinstance(self.bpm, DualBranchBPM)  # 区分新头、历史拼接头和基础模型。

    @torch.no_grad()
    def attach_bpm(self, options, train_cache, reference_index):
        """接入新分支并继承已加载的分类头，参考和门控初始化均只用训练缓存。"""
        device = next(self.parameters()).device  # 编码器和分类头已经在目标设备。
        self.options = dict(options)  # 与本次序列长度及消融设置一致。
        self.bpm = DualBranchBPM(options, self.encoder.feature_dim).to(device)  # 只初始化新增模块。
        self.bpm.reference_window.copy_(train_cache.features[reference_index:reference_index + 1])  # 整窗参考。
        self.bpm.reference_tokens.copy_(train_cache.tokens[reference_index:reference_index + 1])  # 逐帧参考。
        if self.bpm.gated:
            chunks = train_cache.features.split(1024)  # 分批初始化，避免将整份缓存搬入显存。
            scores = torch.cat([self.bpm.similarity(part.to(device)) for part in chunks])  # 仅训练窗口。
            self.bpm.tau.copy_(scores.median())  # 此后中心阈值与分类头共同训练。

    def encode_window(self, images, histories, inverse=None, *, return_tokens=False):
        """由全窗图像或本批唯一图像组装逐帧网格。"""
        if inverse is None:
            batch, frames = images.shape[:2]
            grids = self.encoder.encode_frames(images.flatten(0, 1))
            grids = grids.reshape(batch, frames, *grids.shape[1:])
        else:
            unique = self.encoder.encode_frames(images)
            grids = unique[inverse]  # 按每窗原始时间次序还原。
        return self.encoder(grids, histories, return_tokens=return_tokens)  # 共享帧与普通批次走同一编码器。

    def classify_features(self, features, tokens=None, *, return_gate=False):
        gate_logits = None  # 无门控的历史模型继续返回三类分数。
        if self.dual_bpm:
            features, gate_logits = self.bpm(features, tokens)  # 门控训练使用未过 Sigmoid 的分数。
        elif self.bpm is not None:
            features = torch.cat((features, self.bpm(features)), dim=-1)  # 旧版拼接头仅用于恢复。
        logits = self.classifier(features)  # 新版继承原分类头并继续微调。
        return (logits, gate_logits) if return_gate else logits  # 保留普通推理接口。

    def forward(self, images, histories, inverse=None, *, return_gate=False):
        encoded = self.encode_window(images, histories, inverse, return_tokens=self.dual_bpm)  # 单次编码。
        if self.dual_bpm:
            return self.classify_features(*encoded, return_gate=return_gate)  # 同时使用整窗和序列。
        return self.classify_features(encoded, return_gate=return_gate)  # 保持旧权重输出不变。

    def forward_shared_frames(self, images, inverse, histories):
        return self.forward(images, histories, inverse)  # 批内去重和独立窗口共享同一路径。
