"""Shared helpers: noise, tone mapping, sky/room backgrounds, equirect sampling, ffmpeg pipe, torch guard."""
import os
import shutil
import subprocess

import cv2
import numpy as np

FW, FH = 1920, 1080                       # reference output size; bloom radii are given at this width
BLOOM = ((3, .2), (12, .14), (40, .08), (120, .035))   # (sigma px @1920, weight): wide glow lifts the shadows to grey if too big


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def hash01(*ks):
    """Integers -> [0, 1) pseudo random (uint32 mixing, same input gives the same value)."""
    h = np.uint32(2166136261)
    for k in ks:
        h = (h ^ np.asarray(k).astype(np.uint32)) * np.uint32(16777619)
        h ^= h >> np.uint32(15)
        h *= np.uint32(2246822519)
        h ^= h >> np.uint32(13)
    return h.astype(np.float64) / 2 ** 32


def vnoise(x, y, nx, seed):
    """Value noise, repeating every nx cells in x (one turn of a disk)."""
    xi, yi = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = smooth(x - xi), smooth(y - yi)
    h = lambda a, b: hash01(np.mod(a, nx), b + 100000, seed)
    return (h(xi, yi) * (1 - fx) + h(xi + 1, yi) * fx) * (1 - fy) + (h(xi, yi + 1) * (1 - fx) + h(xi + 1, yi + 1) * fx) * fy


_LT = np.geomspace(800, 60000, 1024)
_WL = np.array([610e-9, 550e-9, 465e-9])


def planck(T):
    return 1 / (_WL ** 5 * (np.exp(1.4388e-2 / (_WL * np.asarray(T, float)[:, None])) - 1))


def chroma_fn(t_white, sat):
    """Temperature (K) -> linear RGB of unit luminance. t_white maps to white, sat exaggerates the hue (a look, not physics)."""
    ch = (planck(_LT) / planck(np.array([t_white]))) ** sat
    ch /= (ch @ [0.2126, 0.7152, 0.0722])[:, None]
    return lambda T: ch[np.clip(np.searchsorted(_LT, T), 0, _LT.size - 1)]


def aces(x):
    return np.clip(x * (2.51 * x + .03) / (x * (2.43 * x + .59) + .14), 0, 1)


def finish(lin, seed, size=None, expo=2.2):
    """Linear HDR (h, w, 3) -> uint8 sRGB: area downscale, multi-radius bloom (energy preserving), ACES, light film grain."""
    if size is not None and (lin.shape[1], lin.shape[0]) != tuple(size):
        lin = cv2.resize(lin, tuple(size), interpolation=cv2.INTER_AREA)
    k = lin.shape[1] / FW
    wsum = sum(w for _, w in BLOOM)
    glow = sum(w * cv2.GaussianBlur(lin, (0, 0), s * k) for s, w in BLOOM)
    out = aces(expo * ((1 - wsum) * lin + glow))
    out = np.where(out <= .0031308, 12.92 * out, 1.055 * out ** (1 / 2.4) - .055)
    out += np.random.default_rng(seed).normal(0, .008, out.shape[:2])[..., None]
    return (np.clip(out, 0, 1) * 255 + .5).astype(np.uint8)


# ---- equirectangular maps (Blender world convention: +X at the centre, +Z up) ----
def equirect_uv(S):
    return np.mod(.5 - np.arctan2(S[:, 1], S[:, 0]) / (2 * np.pi), 1), 1 - np.arccos(np.clip(S[:, 2], -1, 1)) / np.pi


def load_hdri(path, expo=1.0, blur=0.0):
    """Optional: any equirectangular .hdr/.exr you downloaded yourself (nothing is bundled)."""
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise SystemExit(f"cannot read HDRI '{path}' (see README: 'Optional HDRI background')")
    img = img[..., :3][..., ::-1].astype(np.float32) * expo
    return (cv2.GaussianBlur(img, (0, 0), blur) if blur else img).astype(np.float16)


def sample_equirect(img, S, yaw=0.0):
    c, s = np.cos(yaw), np.sin(yaw)
    S = np.stack([c * S[:, 0] - s * S[:, 1], s * S[:, 0] + c * S[:, 1], S[:, 2]], 1)
    u, v = equirect_uv(S)
    h, w = img.shape[:2]
    x, y = u * w - .5, (1 - v) * h - .5
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    g = lambda yy, xx: img[yy.clip(0, h - 1), xx % w]
    return (g(y0, x0) * (1 - fx) + g(y0, x0 + 1) * fx) * (1 - fy) + (g(y0 + 1, x0) * (1 - fx) + g(y0 + 1, x0 + 1) * fx) * fy


def room_background(w, h, hdri=None, dim=0.12, blur=9.0, fov=np.radians(42)):
    """Dim, blurred 'room' behind the pendulum / wave packet: procedural glow panels by default, or a perspective view of --hdri."""
    sw, sh = 640, 360
    if hdri is not None:
        f = 0.5 * sh / np.tan(fov / 2)
        x, y = np.meshgrid(np.arange(sw) - sw / 2 + .5, sh / 2 - np.arange(sh) - .5)
        S = np.stack([np.full(sw * sh, f), -x.ravel(), y.ravel()], 1)
        S /= np.linalg.norm(S, axis=1, keepdims=True)
        img = sample_equirect(load_hdri(hdri), S).reshape(sh, sw, 3).astype(np.float32)
    else:
        yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
        u, v = xx / sw, yy / sh
        img = (0.04 + 0.12 * v)[..., None] * np.array([0.9, 0.8, 0.7], np.float32)          # warm floor-to-ceiling gradient
        for cx, cy, r, a, col in ((.78, .30, .10, 0.7, (1.0, .85, .6)), (.22, .25, .08, 0.35, (.7, .8, 1.0)), (.50, .12, .20, 0.2, (1, 1, 1))):
            img = img + a * np.exp(-((u - cx) ** 2 + ((v - cy) * .56) ** 2) / (2 * r ** 2))[..., None] * np.array(col, np.float32)
    return cv2.resize(cv2.GaussianBlur(img, (0, 0), blur) * dim, (w, h), interpolation=cv2.INTER_CUBIC)


# ---- output ----
def video_writer(path, w, h, fps, crf=18):
    ff = shutil.which("ffmpeg")
    if not ff:
        raise SystemExit("ffmpeg not found on PATH (needed to write mp4/gif)")
    return subprocess.Popen([ff, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
                             "-i", "-", "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)


def require_torch():
    """Torch is optional: only lbm_tunnel and gpe_bucket need it (GPU if available, else CPU; PIM_CPU=1 forces CPU)."""
    try:
        import torch
    except ImportError:
        raise SystemExit("this module needs PyTorch: pip install torch (CPU build is enough for the checks)")
    return torch, "cuda" if torch.cuda.is_available() and not os.environ.get("PIM_CPU") else "cpu"
