# utils/convolution.py
import numpy as np

def pad_image_channel(channel, pad_h, pad_w, mode='constant'):
    return np.pad(channel, ((pad_h,pad_h),(pad_w,pad_w)), mode=mode)

def convolve_channel(channel, kernel):
    kh, kw = kernel.shape
    ph = kh // 2
    pw = kw // 2
    padded = pad_image_channel(channel, ph, pw, mode='edge')
    h, w = channel.shape
    out = np.zeros_like(channel, dtype=float)
    # flip kernel for convolution
    k = np.flipud(np.fliplr(kernel))
    for i in range(h):
        for j in range(w):
            region = padded[i:i+kh, j:j+kw]
            out[i,j] = np.sum(region * k)
    # clip and return uint8
    out = np.clip(out, 0, 255)
    return out.astype(np.uint8)

def convolve_image(img_np, kernel):
    """
    img_np: HxWxC or HxW
    kernel: 2D ndarray
    """
    if img_np.ndim == 2:
        return convolve_channel(img_np, kernel)
    else:
        h, w, c = img_np.shape
        out = np.zeros_like(img_np)
        for ch in range(c):
            out[:,:,ch] = convolve_channel(img_np[:,:,ch], kernel)
        return out

# Kernels
def kernel_blur_3():
    k = np.ones((3,3), dtype=float) / 9.0
    return k

def kernel_sharpen_3():
    k = np.array([[0, -1, 0],
                  [-1, 5, -1],
                  [0, -1, 0]], dtype=float)
    return k

# Convenience functions
def apply_blur(img_np):
    k = kernel_blur_3()
    return convolve_image(img_np, k)

def apply_sharpen(img_np):
    k = kernel_sharpen_3()
    return convolve_image(img_np, k)
