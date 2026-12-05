"""NAFNet (Chen et al., ECCV 2022) and the proposed Wiener-Guided NAFNet (Sec. 5.2).

The architecture matches megvii-research/NAFNet so the official GoPro checkpoints
(``NAFNet-GoPro-width64.pth`` / ``-width32.pth``) load with strict key matching.
``tlc=True`` reproduces NAFNetLocal (Test-time Local Converter): at inference the global
average pool inside SCA is replaced by a local average pool whose window corresponds to
1.5x the 256x256 training crop, which is what the official GoPro test config uses.

Wiener-Guided NAFNet
    input  = concat[B, I_W, C]  (3 + 3 + 1 = 7 channels)
    output = B + N_phi([B, I_W, C])                                          (Eq. 7)
Only the first conv changes; the weights of the 4 new input channels are zero-initialised
so the model starts exactly at the GoPro-pretrained NAFNet.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        y = (x - mu) / torch.sqrt(var + self.eps)
        return self.weight.view(1, -1, 1, 1) * y + self.bias.view(1, -1, 1, 1)


class SimpleGate(nn.Module):
    def forward(self, x):  # SG(X) = X1 * X2   (Eq. 6)
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class LocalAvgPool(nn.Module):
    """TLC local average pooling (output has the same spatial size as input)."""

    def __init__(self, kernel: int | None = None):
        super().__init__()
        self.kernel = kernel  # set by NAFNet.enable_tlc; None -> global pooling

    def forward(self, x):
        if self.kernel is None or (self.kernel >= x.shape[2] and self.kernel >= x.shape[3]):
            return F.adaptive_avg_pool2d(x, 1)
        n, c, h, w = x.shape
        k1, k2 = min(h, self.kernel), min(w, self.kernel)
        s = x.cumsum(dim=-1).cumsum(dim=-2)
        s = F.pad(s, (1, 0, 1, 0))
        s1, s2 = s[:, :, :-k1, :-k2], s[:, :, :-k1, k2:]
        s3, s4 = s[:, :, k1:, :-k2], s[:, :, k1:, k2:]
        out = (s4 + s1 - s2 - s3) / (k1 * k2)
        _h, _w = out.shape[2:]
        pad = ((w - _w) // 2, (w - _w + 1) // 2, (h - _h) // 2, (h - _h + 1) // 2)
        return F.pad(out, pad, mode="replicate")


class NAFBlock(nn.Module):
    def __init__(self, c: int, dw_expand: int = 2, ffn_expand: int = 2):
        super().__init__()
        dw = c * dw_expand
        self.conv1 = nn.Conv2d(c, dw, 1, bias=True)
        self.conv2 = nn.Conv2d(dw, dw, 3, padding=1, groups=dw, bias=True)
        self.conv3 = nn.Conv2d(dw // 2, c, 1, bias=True)
        # SCA(X) = X * W pool(X)   (Eq. 6)
        self.sca = nn.Sequential(LocalAvgPool(), nn.Conv2d(dw // 2, dw // 2, 1, bias=True))
        self.sg = SimpleGate()
        ffn = ffn_expand * c
        self.conv4 = nn.Conv2d(c, ffn, 1, bias=True)
        self.conv5 = nn.Conv2d(ffn // 2, c, 1, bias=True)
        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)
        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)))
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)))

    def forward(self, inp):
        x = self.norm1(inp)
        x = self.sg(self.conv2(self.conv1(x)))
        x = x * self.sca(x)
        x = self.conv3(x)
        y = inp + x * self.beta
        x = self.conv5(self.sg(self.conv4(self.norm2(y))))
        return y + x * self.gamma


class NAFNet(nn.Module):
    def __init__(self, img_channel: int = 3, width: int = 64, middle_blk_num: int = 1,
                 enc_blk_nums=(1, 1, 1, 28), dec_blk_nums=(1, 1, 1, 1), out_channel: int = 3):
        super().__init__()
        self.out_channel = out_channel
        self.intro = nn.Conv2d(img_channel, width, 3, padding=1, bias=True)
        self.ending = nn.Conv2d(width, out_channel, 3, padding=1, bias=True)
        self.encoders, self.decoders = nn.ModuleList(), nn.ModuleList()
        self.ups, self.downs = nn.ModuleList(), nn.ModuleList()
        chan = width
        for num in enc_blk_nums:
            self.encoders.append(nn.Sequential(*[NAFBlock(chan) for _ in range(num)]))
            self.downs.append(nn.Conv2d(chan, 2 * chan, 2, 2))
            chan *= 2
        self.middle_blks = nn.Sequential(*[NAFBlock(chan) for _ in range(middle_blk_num)])
        for num in dec_blk_nums:
            self.ups.append(nn.Sequential(nn.Conv2d(chan, chan * 2, 1, bias=False), nn.PixelShuffle(2)))
            chan //= 2
            self.decoders.append(nn.Sequential(*[NAFBlock(chan) for _ in range(num)]))
        self.padder_size = 2 ** len(self.encoders)

    # ---- TLC ---------------------------------------------------------------------
    def enable_tlc(self, train_size: int = 256, factor: float = 1.5):
        """Set local pooling windows equal to ``factor * train_size`` image pixels."""
        base = int(train_size * factor)

        def visit(mods, level):
            for blk in mods:
                for m in blk.modules():
                    if isinstance(m, LocalAvgPool):
                        m.kernel = max(base // (2 ** level), 1)
        for lvl, enc in enumerate(self.encoders):
            visit([enc], lvl)
        visit([self.middle_blks], len(self.encoders))
        for i, dec in enumerate(self.decoders):
            visit([dec], len(self.encoders) - 1 - i)
        return self

    def disable_tlc(self):
        for m in self.modules():
            if isinstance(m, LocalAvgPool):
                m.kernel = None
        return self

    # ---- forward -----------------------------------------------------------------
    def _pad(self, x):
        _, _, h, w = x.shape
        ph = (self.padder_size - h % self.padder_size) % self.padder_size
        pw = (self.padder_size - w % self.padder_size) % self.padder_size
        return F.pad(x, (0, pw, 0, ph))

    def forward(self, inp):
        _, _, H, W = inp.shape
        inp = self._pad(inp)
        x = self.intro(inp)
        encs = []
        for enc, down in zip(self.encoders, self.downs):
            x = enc(x)
            encs.append(x)
            x = down(x)
        x = self.middle_blks(x)
        for dec, up, skip in zip(self.decoders, self.ups, encs[::-1]):
            x = dec(up(x) + skip)
        x = self.ending(x)
        x = x + inp[:, : self.out_channel]  # global residual: I_hat = B + N(...)
        return x[:, :, :H, :W]


GOPRO_CFG = {
    64: dict(width=64, middle_blk_num=1, enc_blk_nums=(1, 1, 1, 28), dec_blk_nums=(1, 1, 1, 1)),
    32: dict(width=32, middle_blk_num=1, enc_blk_nums=(1, 1, 1, 28), dec_blk_nums=(1, 1, 1, 1)),
}


def _load_state(path: str):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ck, dict):
        for k in ("params_ema", "params", "state_dict", "model"):
            if k in ck and isinstance(ck[k], dict):
                return ck[k]
    return ck


def build_nafnet(width: int = 64, ckpt: str | None = None) -> NAFNet:
    """Unmodified GoPro NAFNet (3-channel input)."""
    net = NAFNet(img_channel=3, **GOPRO_CFG[width])
    if ckpt:
        net.load_state_dict(_load_state(ckpt), strict=True)
    return net


def build_wg_nafnet(width: int = 64, pretrained: str | None = None,
                    ckpt: str | None = None) -> NAFNet:
    """Wiener-Guided NAFNet (7-channel input [B, I_W, C]).

    ``pretrained``: official 3-channel GoPro checkpoint -> zero-init the 4 new channels.
    ``ckpt``      : a fine-tuned 7-channel checkpoint saved by scripts/train_wg_nafnet.py.
    """
    net = NAFNet(img_channel=7, out_channel=3, **GOPRO_CFG[width])
    if ckpt:
        net.load_state_dict(_load_state(ckpt), strict=True)
    elif pretrained:
        sd = _load_state(pretrained)
        w = sd["intro.weight"]  # (width, 3, 3, 3)
        new_w = torch.zeros(w.shape[0], 7, *w.shape[2:], dtype=w.dtype)
        new_w[:, :3] = w
        sd = dict(sd)
        sd["intro.weight"] = new_w
        net.load_state_dict(sd, strict=True)
    return net


# --------------------------------------------------------------------------------------
# inference helpers (tiling keeps 1080p frames within GPU / MPS memory)
# --------------------------------------------------------------------------------------
def pick_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def run_tiled(net: nn.Module, x: torch.Tensor, tile: int = 0, overlap: int = 64) -> torch.Tensor:
    """x: (1, C, H, W). tile=0 -> whole image at once."""
    _, _, H, W = x.shape
    if tile <= 0 or (H <= tile and W <= tile):
        return net(x)
    out = torch.zeros((1, 3, H, W), device=x.device)
    wsum = torch.zeros((1, 1, H, W), device=x.device)
    step = tile - overlap
    ramp = torch.ones(tile, device=x.device)
    r = torch.linspace(0, 1, overlap + 2, device=x.device)[1:-1]
    ramp[:overlap] = r
    ramp[-overlap:] = r.flip(0)
    win = ramp[:, None] * ramp[None, :]
    ys = list(range(0, max(H - tile, 0) + 1, step))
    xs = list(range(0, max(W - tile, 0) + 1, step))
    if ys[-1] + tile < H:
        ys.append(H - tile)
    if xs[-1] + tile < W:
        xs.append(W - tile)
    for y in ys:
        for x0 in xs:
            patch = x[:, :, y:y + tile, x0:x0 + tile]
            pr = net(patch)
            th, tw = pr.shape[2:]
            ww = win[:th, :tw]
            out[:, :, y:y + th, x0:x0 + tw] += pr * ww
            wsum[:, :, y:y + th, x0:x0 + tw] += ww
    return out / wsum.clamp_min(1e-6)


def to_tensor(img, device):
    import numpy as np
    t = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float()[None]
    return t.to(device)


def to_numpy(t):
    return t[0].clamp(0, 1).permute(1, 2, 0).detach().cpu().numpy().astype("float32")


def nafnet_infer(net, blurred, device, tile=0):
    return to_numpy(run_tiled(net, to_tensor(blurred, device), tile))


def wg_nafnet_infer(net, blurred, wiener_out, conf, device, tile=0):
    import numpy as np
    x = np.concatenate([blurred, wiener_out, conf[..., None]], axis=2)
    return to_numpy(run_tiled(net, to_tensor(x, device), tile))
