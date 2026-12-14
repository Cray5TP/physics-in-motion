"""Black hole, "film look": same verified light-path table as blackhole_lens, different shading.

    python -m physics_in_motion.blackhole_film --still T OUT.png [--science] [--hdri ROOM.hdr] [--width 1280]
    python -m physics_in_motion.blackhole_film OUT.mp4 [--science] [--hdri ROOM.hdr]

- Background: a procedural star field read along the bent rays (default) or an optional equirectangular HDRI of your
  own (--hdri; nothing is bundled, see README) used as an infinitely distant sky.
- Disk: self-luminous HDR gas, white inside -> orange outside, ~40x stretched filaments along the orbit, soft edges.
  Translucent: every crossing of the disk plane adds light and lowers the transmittance (1st..4th order in turn).
- Default look drops Doppler/brightness asymmetry (like the DNGR paper, James et al. 2015). --science = g^4 brightness and g*T colour.
- Lens bloom = several Gaussian radii mixed energy-preserving, ACES tone map, light film grain (common.finish).
"""
import argparse
from multiprocessing import Pool

import cv2
import numpy as np

from . import blackhole_lens as bl
from .common import FH, FW, chroma_fn, finish, load_hdri, sample_equirect, smooth, video_writer, vnoise

D_FILM, FOV_FILM = 80.0, np.radians(36)           # camera far away: the whole hole fits with some sky around it
HDRI_YAW, HDRI_EXPO, HDRI_BLUR = 2.2, 0.22, 3.0
BG_LENS = {False: 0.35, True: 1.0}                # how much of the sky bending is kept (film look keeps a recognisable sky)
R_MIN, R_MAX = 5.6, 27.0
T_IN, T_SLOPE, T_WHITE, SAT = 8500.0, 0.8, 9000.0, 1.8
OPACITY = 4.0
BG_GAIN = 1.0                                     # procedural sky brightness
SS, FPS, NF = 1.5, 30, 360
chroma = chroma_fn(T_WHITE, SAT)


def scene(t):
    """t seconds -> (inclination, azimuth, disk rotation). Mass fixed at 1; the camera drifts slowly just above the disk plane."""
    c = smooth(t / 12)
    return np.radians(81 - 3 * c), -0.35 + 0.5 * c, bl.TS * t


def filaments(r, th):
    """6 octaves of value noise stretched ~40x along the orbit = thin threads of light."""
    n, amp = 0.0, 1.0
    for o in range(6):
        nt, kr = 4 * 2 ** o, 2.5 * 2 ** o
        n = n + amp * (vnoise(th / (2 * np.pi) * nt, r * kr, nt, 10 + o) - .5)
        amp *= 0.62
    return 0.72 + 0.28 * np.tanh(2.5 * n)


def emission(r, th, lam, science):
    inner = smooth((r - R_MIN) / 0.9)
    outer = 1 - smooth((r - 12) / (R_MAX - 12))
    dens = 1.6 * inner * outer * (bl.R_IN / r) ** 1.8 * filaments(r, th)
    T = T_IN * (bl.R_IN / r) ** T_SLOPE
    if science:
        g = bl.redshift(r, lam, 1.0)
        return chroma(g * T) * (dens * g ** 4)[:, None], dens
    return chroma(T) * dens[:, None], dens


def make_background(hdri=None):
    """Returns S (N, 3 unit vectors) -> linear RGB."""
    if hdri:
        img = load_hdri(hdri, HDRI_EXPO, HDRI_BLUR)
        return lambda S: sample_equirect(img, S, HDRI_YAW)
    sky = bl.make_sky()
    return lambda S: BG_GAIN * bl.sky_color(sky, S)


def render_rows(y0, y1, w, h, tab, bg, inc, az, rot, science):
    C, e, b = bl.rays(y0, y1, w, h, 1.0, inc, az, D_FILM, FOV_FILM)
    lam = -b * (C[0] * e[:, 1] - C[1] * e[:, 0])
    phi0 = np.mod(np.arctan2(e[:, 2], C[2]) + np.pi / 2, np.pi)
    i, tb = bl.lookup(tab, b)
    col = np.zeros((b.size, 3), np.float32)
    trans = np.ones(b.size, np.float32)
    for k in range(4):                                       # nearest image first: add light, lower transmittance
        ph = phi0 + k * np.pi
        r = 1 / np.maximum(bl.u_at(tab, i, tb, ph), 1e-9)
        hit = np.flatnonzero((r >= R_MIN) & (r <= R_MAX) & (trans > 1e-3))
        if hit.size:
            rh, phh = r[hit], ph[hit]
            P = rh[:, None] * (np.cos(phh)[:, None] * C + np.sin(phh)[:, None] * e[hit])
            th = np.arctan2(P[:, 1], P[:, 0]) - rot * rh ** -1.5
            em, dens = emission(rh, th, lam[hit], science)
            col[hit] += trans[hit, None] * em
            trans[hit] *= np.exp(-OPACITY * dens)
    S, capt = bl.escape(tab, i, tb, C, e)
    d = np.sqrt(np.maximum(1 - (b / D_FILM) ** 2, 0))[:, None] * -C + (b / D_FILM)[:, None] * e   # direction if light did not bend
    S = d + BG_LENS[science] * (S - d)
    S /= np.linalg.norm(S, axis=1, keepdims=True)
    col += trans[:, None] * np.where(capt[:, None], 0, bg(S))
    return col.reshape(y1 - y0, w, 3)


_CACHE = {}


def render_frame(t, size=(FW, FH), science=False, hdri=None, ss=SS):
    w, h = int(size[0] * ss), int(size[1] * ss)
    if "tab" not in _CACHE:
        _CACHE["tab"] = bl.bake_table(1.0, D_FILM)
    if _CACHE.get("hdri") != hdri or "bg" not in _CACHE:
        _CACHE["bg"], _CACHE["hdri"] = make_background(hdri), hdri
    inc, az, rot = scene(t)
    lin = np.concatenate([render_rows(y, min(y + 270, h), w, h, _CACHE["tab"], _CACHE["bg"], inc, az, rot, science)
                          for y in range(0, h, 270)])
    return finish(lin, int(t * 1000), size)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", nargs="?", help="OUT.mp4, or OUT.png with --still")
    ap.add_argument("--still", type=float, metavar="T")
    ap.add_argument("--science", action="store_true")
    ap.add_argument("--hdri", help="optional equirectangular .hdr/.exr (not bundled)")
    ap.add_argument("--width", type=int, default=FW)
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args(argv)
    size = (a.width, a.width * 9 // 16)
    if a.out is None:
        ap.error("give OUT")
    if a.still is not None:
        cv2.imwrite(a.out, render_frame(a.still, size, a.science, a.hdri)[..., ::-1])
        return
    ff = video_writer(a.out, *size, FPS)
    with Pool(a.procs) as pool:
        for fr in pool.starmap(render_frame, [(i / FPS, size, a.science, a.hdri) for i in range(NF)], chunksize=1):
            ff.stdin.write(fr.tobytes())
    ff.stdin.close(); ff.wait()
    print("wrote", a.out)


if __name__ == "__main__":
    main()
