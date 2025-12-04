# utils/transformations.py
import numpy as np

def _to_homogeneous(coords):
    """coords: (N,2) => (3,N) homogeneous"""
    ones = np.ones((coords.shape[0], 1))
    h = np.concatenate([coords, ones], axis=1).T  # (3, N)
    return h

def _from_homogeneous(h):
    """h: (3,N) => (N,2)"""
    h = h / h[2:3, :]
    return h[:2, :].T

def _bilinear_interpolate_channel(src, x, y):
    """Return interpolated values for coordinates x,y (floats). 
    src: 2D array. x,y are arrays of same shape (N,)"""
    h, w = src.shape
    x0 = np.floor(x).astype(np.int32)
    x1 = x0 + 1
    y0 = np.floor(y).astype(np.int32)
    y1 = y0 + 1

    x0 = np.clip(x0, 0, w-1)
    x1 = np.clip(x1, 0, w-1)
    y0 = np.clip(y0, 0, h-1)
    y1 = np.clip(y1, 0, h-1)

    Ia = src[y0, x0]
    Ib = src[y1, x0]
    Ic = src[y0, x1]
    Id = src[y1, x1]

    wa = (x1 - x) * (y1 - y)
    wb = (x1 - x) * (y - y0)
    wc = (x - x0) * (y1 - y)
    wd = (x - x0) * (y - y0)

    return wa*Ia + wb*Ib + wc*Ic + wd*Id

def warp_image(img, M, out_shape=None):
    """
    Apply affine transform given 3x3 matrix M (homogeneous).
    Uses inverse mapping + bilinear interpolation.
    img: HxWxC ndarray (uint8)
    M: 3x3 ndarray (apply src_coord = M @ [x,y,1]?? We'll use mapping from output->input using inv(M))
    out_shape: (h,w). If None, same as input.
    """
    if out_shape is None:
        out_h, out_w = img.shape[0], img.shape[1]
    else:
        out_h, out_w = out_shape

    invM = np.linalg.inv(M)

    # grid of output coords
    xs = np.arange(out_w)
    ys = np.arange(out_h)
    xx, yy = np.meshgrid(xs, ys)  # shape (H,W)
    pts = np.stack([xx.ravel(), yy.ravel()], axis=1)  # (N,2)
    hpts = _to_homogeneous(pts)  # (3,N)
    src_h = invM @ hpts  # (3,N)
    src_pts = _from_homogeneous(src_h)  # (N,2)
    src_x = src_pts[:,0]
    src_y = src_pts[:,1]

    C = img.shape[2] if img.ndim==3 else 1
    if C == 1:
        img2 = img[:,:,0] if img.ndim==3 else img
        vals = _bilinear_interpolate_channel(img2, src_x, src_y)
        out = vals.reshape((out_h, out_w)).astype(np.uint8)
        return out if img.ndim==2 else out[:,:,None]
    else:
        out = np.zeros((out_h, out_w, C), dtype=np.uint8)
        for c in range(C):
            channel = img[:,:,c]
            vals = _bilinear_interpolate_channel(channel, src_x, src_y)
            out[:,:,c] = vals.reshape((out_h, out_w)).astype(np.uint8)
        return out

# ---------- Transformation matrix builders (3x3) ----------
def translation_matrix(tx, ty):
    M = np.array([[1, 0, tx],
                  [0, 1, ty],
                  [0, 0, 1]], dtype=float)
    return M

def scaling_matrix(sx, sy, center=None):
    if center is None:
        M = np.array([[sx, 0, 0],
                      [0, sy, 0],
                      [0, 0, 1]], dtype=float)
    else:
        cx, cy = center
        # translate -center, scale, translate center
        M = translation_matrix(cx, cy) @ np.array([[sx,0,0],[0,sy,0],[0,0,1]]) @ translation_matrix(-cx,-cy)
    return M

def rotation_matrix(angle_deg, center=None):
    theta = np.deg2rad(angle_deg)
    c = np.cos(theta); s = np.sin(theta)
    R = np.array([[c, -s, 0],
                  [s,  c, 0],
                  [0,  0, 1]], dtype=float)
    if center is None:
        return R
    else:
        cx, cy = center
        return translation_matrix(cx, cy) @ R @ translation_matrix(-cx, -cy)

def shearing_matrix(shx=0.0, shy=0.0):
    M = np.array([[1, shx, 0],
                  [shy, 1, 0],
                  [0, 0, 1]], dtype=float)
    return M

def reflection_matrix(axis='horizontal', center=None):
    if axis.lower() in ['horizontal','h']:
        R = np.array([[-1, 0, 0],
                      [ 0, 1, 0],
                      [ 0, 0, 1]], dtype=float)
    elif axis.lower() in ['vertical','v']:
        R = np.array([[1, 0, 0],
                      [0, -1, 0],
                      [0, 0, 1]], dtype=float)
    else:
        raise ValueError("axis must be 'horizontal' or 'vertical'")

    if center is None:
        return R
    else:
        cx, cy = center
        return translation_matrix(cx, cy) @ R @ translation_matrix(-cx, -cy)

# ---------- Convenience functions that compute matrix & warp ----------
def apply_translation(img_np, tx, ty):
    M = translation_matrix(tx, ty)
    return warp_image(img_np, M, out_shape=(img_np.shape[0], img_np.shape[1]))

def apply_scaling(img_np, sx, sy):
    h, w = img_np.shape[:2]
    M = scaling_matrix(sx, sy, center=(w/2, h/2))
    # output size: scale influences; keep same canvas to visualize
    return warp_image(img_np, M, out_shape=(h, w))

def apply_rotation(img_np, angle_deg):
    h, w = img_np.shape[:2]
    M = rotation_matrix(angle_deg, center=(w/2, h/2))
    return warp_image(img_np, M, out_shape=(h, w))

def apply_shearing(img_np, shx, shy):
    h, w = img_np.shape[:2]
    M = shearing_matrix(shx, shy)
    # to avoid cropping, keep same out_shape
    return warp_image(img_np, M, out_shape=(h, w))

def apply_reflection(img_np, axis='horizontal'):
    h, w = img_np.shape[:2]
    M = reflection_matrix(axis, center=(w/2, h/2))
    return warp_image(img_np, M, out_shape=(h, w))
