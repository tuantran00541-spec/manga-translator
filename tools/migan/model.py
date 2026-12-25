#!/usr/bin/env python3
"""MI-GAN generator (Picsart AI Research, ICCV 2023) adapted for this repo.

Architecture adapted from upstream lib/model_zoo/migan_inference.py
(https://github.com/Picsart-AI-Research/MI-GAN, MIT License,
Copyright (c) 2024 Picsart AI Research; weights MIT per LICENSE-WEIGHTS).
Changes vs upstream, needed for the app's dynamic LaMa ONNX contract
(image/mask float32 dynamic HxW, mask 1=hole, output "inpainted" 0..1):

1. Upsample2d: upstream multiplies nearest-upsample by a fixed-resolution
   checkerboard buffer. That is exactly zero-insertion upsampling, done
   here with a depthwise conv_transpose2d identity kernel (dynamic HxW,
   numerically identical).
2. SeparableConv2d noise: upstream adds a fixed-resolution random buffer
   scaled by a learned scalar. Here the noise field is a deterministic
   coordinate hash (same distribution scale, dynamic HxW), used in both
   training and export so parity is exact. Fine-tuning adapts the
   learned noise_strength scalars to the new field.
3. MiganLamaContract wrapper: pads HxW up to a multiple of 128 (the
   generator downsamples 7x to H/128 and upsamples 7x back), runs the
   generator, crops back, composites known pixels from the input.
   Pad/crop amounts are shape-derived ONNX ops (custom symbolic), so
   the exported graph is truly dynamic.

Generator input convention (upstream demo.py): x = cat([known-0.5,
img_m11 * known]) where known=1 is the known region, img in [-1, 1];
output in [-1, 1] (clamped by the wrapper).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class lrelu_agc:
    def __init__(self, alpha=0.2, gain=1, clamp=None):
        self.alpha = alpha
        self.gain = np.sqrt(2) if gain == 'sqrt_2' else gain
        self.clamp = clamp

    def __call__(self, x, gain=1):
        x = F.leaky_relu(x, negative_slope=self.alpha, inplace=True)
        act_gain = self.gain * gain
        act_clamp = self.clamp * gain if self.clamp is not None else None
        if act_gain != 1:
            x = x * act_gain
        if act_clamp is not None:
            x = x.clamp(-act_clamp, act_clamp)
        return x


def setup_filter(f, device=torch.device('cpu'), normalize=True,
                 flip_filter=False, gain=1, separable=None):
    if f is None:
        f = 1
    f = torch.as_tensor(f, dtype=torch.float32)
    assert f.ndim in [0, 1, 2] and f.numel() > 0
    if f.ndim == 0:
        f = f[np.newaxis]
    if separable is None:
        separable = (f.ndim == 1 and f.numel() >= 8)
    if f.ndim == 1 and not separable:
        f = f.ger(f)
    assert f.ndim == (1 if separable else 2)
    if normalize:
        f /= f.sum()
    if flip_filter:
        f = f.flip(list(range(f.ndim)))
    f = f * (gain ** (f.ndim / 2))
    return f.to(device=device)


class Downsample2d(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.filter = nn.Conv2d(in_channels, in_channels, kernel_size=4,
                                groups=in_channels, padding=1, bias=False,
                                stride=2)
        f = setup_filter([1, 3, 3, 1], gain=1)
        self.filter.weight = nn.Parameter(
            f.repeat([*self.filter.weight.shape[:2], 1, 1]))

    def forward(self, x):
        return self.filter(x)


class Upsample2d(nn.Module):
    def __init__(self, in_channels, resolution=None):
        super().__init__()
        self.in_channels = in_channels
        # Kept for pretrained state_dict compatibility; not used in forward.
        w = torch.tensor([[1., 0.], [0., 0.]], dtype=torch.float32)
        assert resolution is not None
        self.register_buffer(
            'filter_const', w.repeat(1, 1, resolution // 2, resolution // 2))
        # Zero-insertion kernel: conv_transpose2d stride 2 with [[1,0],[0,0]]
        # == nearest-upsample * checkerboard (upstream), dynamic HxW.
        insert = torch.zeros(in_channels, 1, 2, 2)
        insert[:, 0, 0, 0] = 1.0
        self.register_buffer('insert_weight', insert)
        self.filter = nn.Conv2d(in_channels, in_channels, kernel_size=4,
                                groups=in_channels, bias=False)
        f = setup_filter([1, 3, 3, 1], gain=4)
        self.filter.weight = nn.Parameter(
            f.repeat([*self.filter.weight.shape[:2], 1, 1]))

    def forward(self, x):
        x = F.conv_transpose2d(x, self.insert_weight, stride=2,
                               groups=self.in_channels)
        x = F.pad(x, pad=(2, 1, 2, 1))
        return self.filter(x)


def _dyn_noise(x, phase):
    """Deterministic ~U(-sqrt3, sqrt3) field (variance 1), dynamic HxW.

    Computed in float64 with argument reduction: float32 sin of a
    ~40000-radian argument differs between torch and ONNX Runtime
    enough to break export parity (smoke 51787199228, maxdiff 0.29).
    """
    rows = torch.cumsum(torch.ones_like(x[:, :1, :, :1]), dim=2).double()
    cols = torch.cumsum(torch.ones_like(x[:, :1, :1, :]), dim=3).double()
    a = rows * 12.9898 + cols * 78.233 + float(phase)
    a = a - torch.floor(a / 6.283185307179586) * 6.283185307179586
    u = torch.sin(a) * 43758.5453
    u = u - torch.floor(u)
    return ((u - 0.5) * 3.4641016).float()


class SeparableConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, bias=True,
                 activation=None, resolution=None, use_noise=False,
                 down=1, up=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels,
                               kernel_size=kernel_size,
                               padding=kernel_size // 2, bias=bias,
                               groups=in_channels)
        self.conv2 = nn.Conv2d(in_channels, out_channels, kernel_size=1,
                               bias=False, groups=1)
        self.downsample = Downsample2d(in_channels) if down > 1 else None
        self.upsample = (Upsample2d(out_channels, resolution=resolution)
                         if up > 1 else None)
        self.use_noise = use_noise
        self.noise_phase = float(resolution or 0) * 0.371
        if use_noise:
            assert resolution is not None
            # Kept for pretrained state_dict compatibility; forward uses
            # _dyn_noise instead (dynamic HxW).
            self.register_buffer('noise_const',
                                 torch.randn([resolution, resolution]))
            self.noise_strength = nn.Parameter(torch.zeros([]))
        self.activation = activation

    def forward(self, x):
        x = self.conv1(x)
        if self.activation is not None:
            x = self.activation(x)
        if self.downsample is not None:
            x = self.downsample(x)
        x = self.conv2(x)
        if self.upsample is not None:
            x = self.upsample(x)
        if self.use_noise:
            x = x + _dyn_noise(x, self.noise_phase) * self.noise_strength
        if self.activation is not None:
            x = self.activation(x)
        return x


class EncoderBlock(nn.Module):
    def __init__(self, ic_n, oc_n, rgb_n=None,
                 activation=lrelu_agc(alpha=0.2, gain='sqrt_2', clamp=256),
                 down=2):
        super().__init__()
        self.fromrgb = nn.Conv2d(rgb_n, ic_n, 1) if rgb_n is not None else None
        self.conv1 = SeparableConv2d(ic_n, ic_n, 3, activation=activation)
        self.conv2 = SeparableConv2d(ic_n, oc_n, 3, activation=activation,
                                     down=down)
        self.activation = activation

    def forward(self, x, img):
        if self.fromrgb is not None:
            y = self.activation(self.fromrgb(img))
            x = x + y if x is not None else y
        feat = self.conv1(x)
        x = self.conv2(feat)
        return x, feat


class Encoder(nn.Module):
    def __init__(self, resolution=512, ic_n=4, ch_base=32768, ch_max=512,
                 activation=lrelu_agc(alpha=0.2, gain='sqrt_2', clamp=256)):
        super().__init__()
        log2res = int(np.log2(resolution))
        assert 2 ** log2res == resolution
        self.encode_res = [2 ** i for i in range(log2res, 1, -1)]
        self.ic_n = ic_n
        for idx, (resi, resj) in enumerate(
                zip(self.encode_res[:-1], self.encode_res[1:])):
            hidden_ch_i = min(ch_base // resi, ch_max)
            hidden_ch_j = min(ch_base // resj, ch_max)
            block = EncoderBlock(
                hidden_ch_i, hidden_ch_j,
                rgb_n=ic_n if idx == 0 else None, activation=activation)
            setattr(self, 'b{}'.format(resi), block)
        hidden_ch = min(ch_base // self.encode_res[-1], ch_max)
        self.b4 = EncoderBlock(hidden_ch, hidden_ch, activation=activation,
                               down=1)

    def forward(self, img):
        x, feats = None, {}
        for resi in self.encode_res[0:-1]:
            x, feat = getattr(self, 'b{}'.format(resi))(x, img)
            feats[resi] = feat
        x, feat = self.b4(x, img)
        feats[4] = feat
        return x, feats


class SynthesisBlockFirst(nn.Module):
    def __init__(self, oc_n, resolution, rgb_n=None,
                 activation=lrelu_agc(alpha=0.2, gain='sqrt_2', clamp=256)):
        super().__init__()
        self.resolution = resolution
        self.conv1 = SeparableConv2d(oc_n, oc_n, 3, activation=activation)
        self.conv2 = SeparableConv2d(oc_n, oc_n, 3, resolution=4,
                                     activation=activation)
        self.torgb = nn.Conv2d(oc_n, rgb_n, 1) if rgb_n is not None else None

    def forward(self, x, enc_feat):
        x = self.conv1(x)
        x = x + enc_feat
        x = self.conv2(x)
        img = self.torgb(x) if self.torgb is not None else None
        return x, img


class SynthesisBlock(nn.Module):
    def __init__(self, ic_n, oc_n, resolution, rgb_n,
                 activation=lrelu_agc(alpha=0.2, gain='sqrt_2', clamp=256)):
        super().__init__()
        self.resolution = resolution
        self.conv1 = SeparableConv2d(ic_n, oc_n, 3, resolution=resolution,
                                     up=2, activation=activation,
                                     use_noise=True)
        self.conv2 = SeparableConv2d(oc_n, oc_n, 3, resolution=resolution,
                                     up=1, activation=activation,
                                     use_noise=True)
        self.torgb = nn.Conv2d(oc_n, rgb_n, 1) if rgb_n is not None else None
        self.upsample = Upsample2d(rgb_n, resolution=resolution)

    def forward(self, x, enc_feat, img):
        x = self.conv1(x)
        x = x + enc_feat
        x = self.conv2(x)
        if img is not None:
            img = self.upsample(img)
        if self.torgb is not None:
            y = self.torgb(x)
            img = img + y if img is not None else y
        return x, img


class Synthesis(nn.Module):
    def __init__(self, resolution=512, rgb_n=3, ch_base=32768, ch_max=512,
                 activation=lrelu_agc(alpha=0.2, gain='sqrt_2', clamp=256)):
        super().__init__()
        log2res = int(np.log2(resolution))
        assert 2 ** log2res == resolution
        self.resolution = resolution
        self.rgb_n = rgb_n
        self.block_res = [2 ** i for i in range(2, log2res + 1)]
        hidden_ch = min(ch_base // self.block_res[0], ch_max)
        self.b4 = SynthesisBlockFirst(hidden_ch, resolution=4, rgb_n=rgb_n,
                                      activation=activation)
        for resi, resj in zip(self.block_res[:-1], self.block_res[1:]):
            hidden_ch_i = min(ch_base // resi, ch_max)
            hidden_ch_j = min(ch_base // resj, ch_max)
            block = SynthesisBlock(hidden_ch_i, hidden_ch_j, resolution=resj,
                                   rgb_n=rgb_n, activation=activation)
            setattr(self, 'b{}'.format(resj), block)

    def forward(self, x, enc_feats):
        x, img = self.b4(x, enc_feats[4])
        for res in self.block_res[1:]:
            x, img = getattr(self, f'b{res}')(x, enc_feats[res], img)
        return img


class Generator(nn.Module):
    """Upstream MI-GAN generator; resolution only fixes channel widths."""

    def __init__(self, resolution=512):
        super().__init__()
        self.synthesis = Synthesis(resolution=resolution)
        self.encoder = Encoder(resolution=resolution)

    def forward(self, x):
        x, feats = self.encoder(x)
        return self.synthesis(x, feats)


def _const_i64(g, values):
    return g.op("Constant", value_t=torch.tensor(values, dtype=torch.int64))


class _Pad128(torch.autograd.Function):
    """Pad NCHW image+mask bottom/right to a multiple of 128 (dynamic)."""

    @staticmethod
    def forward(ctx, image, mask):
        h, w = image.shape[2], image.shape[3]
        ctx.h, ctx.w = h, w
        ph, pw = (-h) % 128, (-w) % 128
        if ph == 0 and pw == 0:
            return image, mask
        return (F.pad(image, (0, pw, 0, ph), mode='replicate'),
                F.pad(mask, (0, pw, 0, ph), mode='replicate'))

    @staticmethod
    def backward(ctx, grad_image, grad_mask):
        return (grad_image[:, :, :ctx.h, :ctx.w],
                grad_mask[:, :, :ctx.h, :ctx.w])

    @staticmethod
    def symbolic(g, image, mask):
        shape = g.op("Shape", image)
        h = g.op("Gather", shape, _const_i64(g, [2]))
        w = g.op("Gather", shape, _const_i64(g, [3]))
        m128 = _const_i64(g, [128])
        zero = _const_i64(g, [0])
        # ph = (128 - h % 128) % 128
        ph = g.op("Mod", g.op("Sub", m128, g.op("Mod", h, m128)), m128)
        pw = g.op("Mod", g.op("Sub", m128, g.op("Mod", w, m128)), m128)
        pads = g.op("Concat", zero, zero, zero, zero, zero, zero, ph, pw,
                    axis_i=0)
        return (g.op("Pad", image, pads, mode_s="edge"),
                g.op("Pad", mask, pads, mode_s="edge"))


class _CropTo(torch.autograd.Function):
    """Crop NCHW tensor top-left to the spatial size of a reference."""

    @staticmethod
    def forward(ctx, x, ref):
        ctx.x_shape = x.shape
        return x[:, :, :ref.shape[2], :ref.shape[3]]

    @staticmethod
    def backward(ctx, grad_out):
        _n, _c, h, w = ctx.x_shape
        ph = h - grad_out.shape[2]
        pw = w - grad_out.shape[3]
        return F.pad(grad_out, (0, pw, 0, ph)), None

    @staticmethod
    def symbolic(g, x, ref):
        shape = g.op("Shape", ref)
        ends = g.op("Slice", shape, _const_i64(g, [2]), _const_i64(g, [4]))
        starts = _const_i64(g, [0, 0])
        axes = _const_i64(g, [2, 3])
        return g.op("Slice", x, starts, ends, axes)


class MiganLamaContract(nn.Module):
    """image [1,3,H,W] float 0..1 RGB, mask [1,1,H,W] float 1=hole
    -> inpainted [1,3,H,W] float 0..1 (app dynamic LaMa contract)."""

    def __init__(self, generator):
        super().__init__()
        self.generator = generator

    def forward(self, image, mask):
        known = 1.0 - mask
        x = torch.cat([known - 0.5, (image * 2.0 - 1.0) * known], dim=1)
        x, _mask_pad = _Pad128.apply(x, mask)
        gen = self.generator(x)
        gen = _CropTo.apply(gen, image)
        out01 = ((gen + 1.0) * 0.5).clamp(0.0, 1.0)
        return image * known + out01 * mask


def load_pretrained(generator, path):
    """Load upstream migan_512_places2.pt state_dict; report key diffs."""
    sd = torch.load(path, map_location='cpu', weights_only=True)
    if isinstance(sd, dict) and 'state_dict' in sd:
        sd = sd['state_dict']
    missing, unexpected = generator.load_state_dict(sd, strict=False)
    # Only our added insert_weight buffers may be missing; only upstream
    # fixed-resolution buffers may be unexpected (kept, so normally none).
    bad_missing = [k for k in missing if not k.endswith('insert_weight')]
    bad_unexpected = [k for k in unexpected
                      if not (k.endswith('filter_const')
                              or k.endswith('noise_const'))]
    info = {"missing": list(missing), "unexpected": list(unexpected),
            "params": sum(p.numel() for p in generator.parameters())}
    assert not bad_missing, f"missing non-buffer keys: {bad_missing}"
    assert not bad_unexpected, f"unexpected keys: {bad_unexpected}"
    return info
