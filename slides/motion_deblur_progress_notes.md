# Speaker notes: motion-deblur progress deck

## 1. The artifact: motion blur

Motion blur is one of the adverse conditions in our proposal. While the shutter is open the camera moves, so every point is recorded as a short streak. Mathematically the blurred image is the sharp image convolved with a motion kernel, plus noise. It matters because handheld and vehicle cameras blur easily, and blur wipes out exactly the fine edges that sign reading and object detection depend on: the example on the right is the same sign, standing still vs. running past it.

## 2. Data collection & setup

GoPro gives real blurred/sharp pairs at 720p for a standard benchmark. Our self-collected set targets the application: road signs, a sharp reference taken standing still and blurred shots taken while walking / running past the same spot, all with the same shutter and ISO so camera motion is the only change. Pairs are registered before computing PSNR / SSIM.

## 3. Methods: existing vs. ours

Two pairs. Classical: the standard Wiener filter assumes one blur kernel for the whole picture. Real hand shake usually includes some rotation, so the blur direction and length change across the image (left: one red kernel everywhere, right: the true kernel per cell). We estimate a kernel for every patch from its spectrum, deblur each patch, blend them, and also output a confidence map C that says where the estimate is reliable. Learning: the existing NAFNet only sees the blurred image. Our version also gets the Wiener result and C as extra input channels, so it gets a physics-based draft plus a map of where to trust it, and the network fixes the rest. The new input weights start at zero, so before fine-tuning it is exactly the pretrained NAFNet.

## 4. Current results: blind patch-wise Wiener

Real GoPro blur is non-linear, so any linear-PSF Wiener filter loses PSNR against the blurred input; patch-wise estimation with the confidence map recovers a large part of the global baseline's loss. On our camera-shake photos it is about break-even overall and beats global Wiener; per image it is mixed (up to +1.3 dB where the shake is close to a straight line, losses where it is curved), so it needs to know where to trust itself. The confidence map C is the input we will give to the Wiener-Guided NAFNet so the network knows where the Wiener estimate can be trusted.

## 5. Current results: Wiener-Guided NAFNet

Wiener-Guided NAFNet gets the blurred image, the patch-wise Wiener result and the confidence map C as input. Fine-tuning on synthetic smartphone-length blur raises validation PSNR on that kind of blur by about 6 dB, while real GoPro blur stays unchanged. On the real GoPro test set it is within 0.2 dB of the plain pretrained NAFNet, which was trained on GoPro. On our own photos PSNR is not informative (the reference is a separate shot and the blurred input already scores about the same), SSIM is slightly higher than NAFNet and the output is visibly sharper.
