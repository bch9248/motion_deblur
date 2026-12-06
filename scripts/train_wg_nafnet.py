#!/usr/bin/env python
"""Fine-tune the Wiener-Guided NAFNet (Sec. 5.2, learning-based method).

* starts from the official GoPro NAFNet; the 4 new input channels [I_W, C] are zero-initialised,
  so iteration 0 is exactly the pretrained model;
* training pairs: GoPro *train* sharp frames re-blurred with random linear PSFs at
  smartphone-like lengths (+ noise + JPEG), mixed with --real-ratio real GoPro pairs
  (keeps the model from forgetting real non-linear blur);
* I_W and C come from the *estimated* PSF (blind patch-wise Wiener), never the GT PSF;
* PSNR loss (as in NAFNet), AdamW, cosine LR.

GPU strongly recommended (DSMLP / Colab). Example:
  python scripts/train_wg_nafnet.py --gopro-root data/GOPRO_Large \
      --pretrained weights/NAFNet-GoPro-width64.pth --iters 20000 --batch 8 --workers 8
Resume:  add --resume checkpoints/wg_nafnet/last.pth
"""
import argparse
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import _common  # noqa: F401
from _common import load_wiener_params
from deblur.datasets import WienerGuidedTrainSet, apply_linear_blur, gopro_pairs, subsample, synth_params
from deblur.io_utils import imread
from deblur.metrics import psnr
from deblur.nafnet import build_wg_nafnet, pick_device, wg_nafnet_infer
from deblur.wiener import wiener_patchwise


class _Wrap(Dataset):
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        x, y = self.ds[i]
        return torch.from_numpy(x), torch.from_numpy(y)


def _worker_init(_):
    os.environ["DEBLUR_FFT_WORKERS"] = "1"
    import deblur.psf, deblur.wiener  # noqa: E401
    deblur.psf.FFT_WORKERS = 1
    deblur.wiener.FFT_WORKERS = 1


def psnr_loss(pred, target):
    # NAFNet PSNRLoss: 10/ln10 * mean(log(mse))  (minimising = maximising PSNR)
    mse = ((pred - target) ** 2).mean(dim=(1, 2, 3))
    return 10.0 / math.log(10.0) * torch.log(mse + 1e-8).mean()


def build_val(root, n, crop, params):
    """A few fixed validation crops: half synthetic linear blur, half real GoPro blur."""
    pairs = subsample(gopro_pairs(root, "test"), n)
    val = []
    for i, (b, s) in enumerate(pairs):
        sh = imread(s, exif=False)
        if i % 2 == 0:
            p = synth_params(i, seed=123)
            bl, _ = apply_linear_blur(sh, p["length"], p["theta"], p["noise"], p["noise_seed"])
            kind = "synth"
        else:
            bl, kind = imread(b, exif=False), "real"
        h, w = sh.shape[:2]
        y, x = (h - crop) // 2, (w - crop) // 2
        sh, bl = sh[y:y + crop, x:x + crop], bl[y:y + crop, x:x + crop]
        r = wiener_patchwise(bl, params)
        val.append((kind, bl, r.restored, r.confidence, sh))
    return val


@torch.no_grad()
def validate(net, val, device):
    net.eval()
    out = {"synth": [], "real": [], "blur_synth": [], "blur_real": []}
    for kind, bl, iw, c, sh in val:
        pred = wg_nafnet_infer(net, bl, iw, c, device)
        out[kind].append(psnr(pred, sh))
        out["blur_" + kind].append(psnr(bl, sh))
    net.train()
    return {k: float(np.mean(v)) for k, v in out.items() if v}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gopro-root", required=True)
    ap.add_argument("--pretrained", default="weights/NAFNet-GoPro-width64.pth")
    ap.add_argument("--width", type=int, default=64, choices=[32, 64])
    ap.add_argument("--out", default="checkpoints/wg_nafnet")
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-new", type=float, default=1e-3, help="LR for the new first-conv input weights")
    ap.add_argument("--l-range", type=float, nargs=2, default=(5.0, 35.0),
                    help="re-blur PSF lengths at GoPro resolution (~7-50 px at 1080p)")
    ap.add_argument("--real-ratio", type=float, default=0.3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--val-n", type=int, default=16)
    ap.add_argument("--val-crop", type=int, default=512)
    ap.add_argument("--amp", action="store_true", help="mixed precision (CUDA only)")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--wiener-config", default=None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = pick_device(args.device)
    params = load_wiener_params(args.wiener_config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    net = build_wg_nafnet(args.width, pretrained=args.pretrained).to(device)
    new_params = [net.intro.weight]
    other = [p for n, p in net.named_parameters() if n != "intro.weight"]
    opt = torch.optim.AdamW([{"params": other, "lr": args.lr},
                             {"params": new_params, "lr": args.lr}],
                            weight_decay=0.0, betas=(0.9, 0.9))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.iters, eta_min=1e-7)
    start, best = 0, -1e9
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["params"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start, best = ck["iter"], ck.get("best", best)
        print(f"resumed from {args.resume} @ iter {start}")

    # the new-channel weights start at zero; give them a larger LR via a gradient scale
    scale = args.lr_new / args.lr
    mask = torch.zeros_like(net.intro.weight)
    mask[:, 3:] = 1.0
    net.intro.weight.register_hook(lambda g: g * (1 + (scale - 1) * mask.to(g.device)))

    ds = WienerGuidedTrainSet(args.gopro_root, crop=args.crop, l_range=tuple(args.l_range),
                              real_ratio=args.real_ratio, wiener=params,
                              length=args.iters * args.batch)
    dl = DataLoader(_Wrap(ds), batch_size=args.batch, num_workers=args.workers, shuffle=False,
                    pin_memory=device.type == "cuda", drop_last=True, worker_init_fn=_worker_init,
                    persistent_workers=args.workers > 0)
    print("building validation set ...")
    val = build_val(args.gopro_root, args.val_n, args.val_crop, params)
    v0 = validate(net, val, device)
    print(f"iter {start}: val {v0}")

    use_amp = args.amp and device.type == "cuda"
    # torch.amp.GradScaler only exists in torch >= 2.3; fall back for older installs
    scaler = (torch.amp.GradScaler("cuda", enabled=use_amp) if hasattr(torch.amp, "GradScaler")
              else torch.cuda.amp.GradScaler(enabled=use_amp))
    net.train()
    it, t0 = start, time.time()
    for x, y in dl:
        if it >= args.iters:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", enabled=use_amp):
            pred = net(x)
            loss = psnr_loss(pred.float(), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        it += 1
        if it % 50 == 0:
            el = time.time() - t0
            print(f"iter {it}/{args.iters} loss {loss.item():.3f} (~{-loss.item():.2f} dB) "
                  f"lr {sched.get_last_lr()[0]:.2e} {el / 50:.2f}s/it")
            t0 = time.time()
        if it % args.val_every == 0 or it == args.iters:
            v = validate(net, val, device)
            score = v.get("synth", 0) + v.get("real", 0)
            print(f"iter {it}: val {v}")
            ck = {"params": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                  "iter": it, "best": max(best, score), "args": vars(args), "val": v}
            torch.save(ck, out / "last.pth")
            if score > best:
                best = score
                torch.save({"params": net.state_dict(), "iter": it, "val": v}, out / "best.pth")
                print(f"  new best -> {out / 'best.pth'}")
    print("done")


if __name__ == "__main__":
    main()
