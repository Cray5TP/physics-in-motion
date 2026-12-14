"""Schwarzschild black hole: integrate light paths and watch the disk and the stars bend.

    python -m physics_in_motion.blackhole_lens --check
    python -m physics_in_motion.blackhole_lens OUT.mp4 [--width 1280]
    python -m physics_in_motion.blackhole_lens --still T OUT.png
    python -m physics_in_motion.blackhole_lens --stmap T OUT.png     (lens UV map for compositing + camera .json)

Units G = c = 1, final mass M = 1 (rs = 2). Light stays in the plane through the hole, so for every impact parameter b
the Binet equation u'' = -u + 3 M u^2 (u = 1/r, variable = angle phi in the orbital plane) is baked once with RK4 and
each pixel reads the (b, phi) table. Walking the camera ray back, it meets the disk plane at phi0 + k*pi (k = 0..3):
the 1st..4th order images. Disk: thin, r 6..18 (ISCO = 6M), Kepler Omega = sqrt(M/r^3), T ~ r^-3/4 (1 - sqrt(r_in/r))^(1/4).
Frequency ratio g = 1 / (u^t (1 - Omega*lambda)), u^t = 1/sqrt(1 - 3M/r): colour = blackbody(g*T), brightness g^4.
Scene: mass ramps 0 -> 1 over the first 7 s (the same disk warps up behind the hole), then the camera rises. Light travel time is ignored.
"""
import argparse
import json

from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageFilter

from .common import FH, FW, chroma_fn, equirect_uv, hash01, smooth, video_writer

D = 34.0                                  # camera distance
FOV_V = np.radians(34)
R_IN, R_OUT = 6.0, 18.0
DPHI, STORE = 0.004, 4                    # integration step; the table keeps every 4th step
PHI_MAX = 5 * np.pi                       # rays still winding after this (right at the photon sphere) are painted black
T_PEAK, T_WHITE, SAT = 5000.0, 6500.0, 2.0   # look values: peak disk temperature, white balance, colour exaggeration
TS = 30.0                                 # 1 s of video = 30 M of time -> inner edge turns once in ~5 s
FPS, NF, SS, EXPO = 30, 600, 1.5, 1.0
chroma = chroma_fn(T_WHITE, SAT)


def scene(t):
    """t seconds -> (mass, inclination, azimuth, disk rotation)."""
    mass = lambda s: smooth((s - 1.5) / 5.5)
    c = smooth((t - 9) / 10.5)
    ts = np.linspace(0, t, 2001)
    rot = TS * np.trapezoid(np.sqrt(mass(ts)), ts) if t > 0 else 0.0
    return float(mass(t)), np.radians(84 + (22 - 84) * c), -0.25 + 0.6 * c, rot


# ---- light path table ----
def b_grid(m, d=D):
    g = [np.linspace(1e-3, d, 3000)]
    if m > 0:                                             # very dense around the shadow edge b_c = 3 sqrt(3) M
        bc, e = 3 * np.sqrt(3) * m, np.logspace(-7, -0.3, 1500)
        g += [bc * (1 - e), bc * (1 + e)]
    return np.unique(np.concatenate(g))


def bake_table(m, d=D):
    """Per b: u(phi) (0 once escaped, 1e3 once captured), end angle, captured flag."""
    b = b_grid(m, d)
    u0 = 1 / d
    u = np.full_like(b, u0)
    w = np.sqrt(np.maximum(1 / b ** 2 - u0 ** 2 * (1 - 2 * m * u0), 0))   # du/dphi > 0: starts inward
    f = lambda u: -u + 3 * m * u * u
    u_hor = 1 / (2 * m) if m > 0 else np.inf
    nstep = int(PHI_MAX / DPHI)
    out = np.full((nstep // STORE + 1, b.size), np.nan, np.float32)
    end, cap, alive = np.full(b.size, PHI_MAX), np.zeros(b.size, bool), np.ones(b.size, bool)
    for n in range(nstep):
        if n % STORE == 0:
            out[n // STORE] = np.where(alive, u, np.nan)
        k1u, k1w = w, f(u)
        k2u, k2w = w + .5 * DPHI * k1w, f(u + .5 * DPHI * k1u)
        k3u, k3w = w + .5 * DPHI * k2w, f(u + .5 * DPHI * k2u)
        k4u, k4w = w + DPHI * k3w, f(u + DPHI * k3u)
        un = u + DPHI / 6 * (k1u + 2 * k2u + 2 * k3u + k4u)
        wn = w + DPHI / 6 * (k1w + 2 * k2w + 2 * k3w + k4w)
        esc, hor = alive & (un <= 0), alive & (un >= u_hor)
        end[esc] = (n + u[esc] / (u[esc] - un[esc])) * DPHI
        end[hor] = (n + (u_hor - u[hor]) / (un[hor] - u[hor])) * DPHI
        cap |= hor
        alive &= ~(esc | hor)
        u, w = np.where(alive, un, u), np.where(alive, wn, 0)
        if not alive.any():
            break
    cap |= alive
    out = np.where(np.isnan(out), np.where(cap, 1e3, 0).astype(np.float32), out)
    return b, out, end, cap


def lookup(tab, b):
    bg = tab[0]
    i = np.clip(np.searchsorted(bg, b) - 1, 0, bg.size - 2)
    return i, np.clip((b - bg[i]) / (bg[i + 1] - bg[i]), 0, 1)


def u_at(tab, i, tb, phi):
    U = tab[1]
    x = phi / (DPHI * STORE)
    j = np.clip(x.astype(np.int64), 0, U.shape[0] - 2)
    tp = np.clip(x - j, 0, 1)
    return ((U[j, i] * (1 - tb) + U[j, i + 1] * tb) * (1 - tp) + (U[j + 1, i] * (1 - tb) + U[j + 1, i + 1] * tb) * tp)


# ---- disk and sky ----
def temp_profile(r):
    p = lambda r: r ** -0.75 * np.clip(1 - np.sqrt(R_IN / r), 0, None) ** 0.25
    return p(r) / p(49 / 36 * R_IN)


def texture(r, th):
    """5 octaves of noise stretched 4x along the orbit; Kepler shear draws them into threads over time."""
    from .common import vnoise
    lr = np.log(r)
    n, amp = 0.0, 1.0
    for o in range(5):
        nt = 20 * 2 ** o
        n = n + amp * (vnoise(th / (2 * np.pi) * nt, lr * nt / (2 * np.pi) * 4, nt, o) - .5)
        amp *= 0.55
    return (0.5 + 0.5 * np.tanh(3.0 * n)) ** 1.5 * smooth((R_OUT - r) / 3.0)


def redshift(r, lam, m):
    return np.sqrt(1 - 3 * m / r) / (1 - np.sqrt(m / r ** 3) * lam)


SKY_W, SKY_H = 2048, 1024


def make_sky():
    """Procedural Milky-Way band on an equatorial map (low frequency only; stars come from stars())."""
    rng = np.random.default_rng(3)
    lat = ((np.arange(SKY_H) + .5) / SKY_H - .5) * np.pi
    lon = ((np.arange(SKY_W) + .5) / SKY_W - .5) * 2 * np.pi
    LON, LAT = np.meshgrid(lon, lat)
    v = np.stack([np.cos(LAT) * np.cos(LON), np.cos(LAT) * np.sin(LON), np.sin(LAT)], -1).astype(np.float32)
    n = np.array([0.3, -0.5, 0.81]); n /= np.linalg.norm(n)
    band = np.exp(-(v @ n) ** 2 / 0.025)
    cl = sum(np.cos(v @ rng.normal(0, k, 3) + rng.uniform(0, 6.3)) for k in (3, 7, 15, 31)) / 4
    return (band[..., None] * (0.5 + 0.5 * cl[..., None]) * np.array([0.05, 0.045, 0.042], np.float32)).astype(np.float32)


STAR_G, STAR_P, STAR_SIG = 600, 0.0075, 0.12     # cube face of 600x600 cells, star probability per cell, star radius (cells)
_star_col = chroma_fn(6500, 1.0)


def stars(S):
    """Direction S -> starlight: one hashed Gaussian star per cell, not tied to a map resolution, so lensing stretches it smoothly."""
    a = np.abs(S)
    ax = a.argmax(1)
    rows = np.arange(len(S))
    major = S[rows, ax]
    u = S[rows, (ax + 1) % 3] / np.abs(major)
    v = S[rows, (ax + 2) % 3] / np.abs(major)
    face = ax * 2 + (major > 0)
    cu, cv = (u + 1) / 2 * STAR_G, (v + 1) / 2 * STAR_G
    iu, iv = np.floor(cu).astype(np.int64), np.floor(cv).astype(np.int64)
    cid = (face * STAR_G + iv) * STAR_G + iu
    on = hash01(cid, 1) < STAR_P
    ox, oy = 0.3 + 0.4 * hash01(cid, 2), 0.3 + 0.4 * hash01(cid, 3)
    br = np.minimum(0.6 * ((1 - hash01(cid, 4)) ** (-1 / 1.5) - 1) + 0.15, 10)
    sig = STAR_SIG * (1 + 0.25 * np.log1p(br))
    d2 = (cu - iu - ox) ** 2 + (cv - iv - oy) ** 2
    inten = np.where(on, br * np.exp(-d2 / (2 * sig ** 2)), 0)
    return chroma(3200 + 7800 * hash01(cid, 5)) * inten[:, None]


def sample_sky(sky, S):
    lon, lat = np.arctan2(S[:, 1], S[:, 0]), np.arcsin(np.clip(S[:, 2], -1, 1))
    x, y = (lon / (2 * np.pi) + .5) * SKY_W - .5, (lat / np.pi + .5) * SKY_H - .5
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    g = lambda yy, xx: sky[yy.clip(0, SKY_H - 1), xx % SKY_W]
    return (g(y0, x0) * (1 - fx) + g(y0, x0 + 1) * fx) * (1 - fy) + (g(y0 + 1, x0) * (1 - fx) + g(y0 + 1, x0 + 1) * fx) * fy


def sky_color(sky, S):
    return sample_sky(sky, S) + stars(S)


# ---- one frame ----
def camera(inc, az):
    C = np.array([np.sin(inc) * np.cos(az), np.sin(inc) * np.sin(az), np.cos(inc)])
    f = -C
    right = np.cross(f, [0, 0, 1.0]); right /= np.linalg.norm(right)
    return C, f, right, np.cross(right, f)


def rays(y0, y1, w, h, m, inc, az, d=D, fov=FOV_V):
    """Screen rows y0..y1 of a w x h image -> camera direction C, in-plane perpendicular e, impact parameter b."""
    C, f, right, up = camera(inc, az)
    k = np.tan(fov / 2) / (h / 2)
    SX, SY = np.meshgrid((np.arange(w) - w / 2 + .5) * k, -(np.arange(y0, y1) - h / 2 + .5) * k)
    dr = f + SX.ravel()[:, None] * right + SY.ravel()[:, None] * up
    dr /= np.linalg.norm(dr, axis=1, keepdims=True)
    dp = dr - (dr @ f)[:, None] * f
    sa = np.maximum(np.linalg.norm(dp, axis=1), 1e-9)
    return C, dp / sa[:, None], np.maximum(d * sa / np.sqrt(1 - 2 * m / d), 1e-3)


def escape(tab, i, tb, C, e):
    """Sky direction S of the escaping ray and whether it fell into the horizon."""
    endp = tab[2][i] * (1 - tb) + tab[2][i + 1] * tb
    capt = (tab[3][i] * (1 - tb) + tab[3][i + 1] * tb) > 0.5
    return np.cos(endp)[:, None] * C + np.sin(endp)[:, None] * e, capt


def render_rows(y0, y1, w, h, tab, sky, m, inc, az, rot):
    C, e, b = rays(y0, y1, w, h, m, inc, az)
    lam = -b * (C[0] * e[:, 1] - C[1] * e[:, 0])          # -b (C x e)_z
    phi0 = np.mod(np.arctan2(e[:, 2], C[2]) + np.pi / 2, np.pi)
    i, tb = lookup(tab, b)
    rgb = np.zeros((b.size, 3), np.float32)
    done = np.zeros(b.size, bool)
    for kk in range(4):
        ph = phi0 + kk * np.pi
        r = 1 / np.maximum(u_at(tab, i, tb, ph), 1e-9)
        hit = np.flatnonzero(~done & (r >= R_IN) & (r <= R_OUT))
        if hit.size:
            rh, phh = r[hit], ph[hit]
            P = rh[:, None] * (np.cos(phh)[:, None] * C + np.sin(phh)[:, None] * e[hit])
            th = np.arctan2(P[:, 1], P[:, 0]) - rot * rh ** -1.5
            g = redshift(rh, lam[hit], m)
            Tem = T_PEAK * temp_profile(rh)
            rgb[hit] = chroma(g * Tem) * ((g * Tem / T_PEAK) ** 4 * texture(rh, th))[:, None]
            done[hit] = True
    rest = np.flatnonzero(~done)
    S, capt = escape(tab, i[rest], tb[rest], C, e[rest])
    rgb[rest[~capt]] = sky_color(sky, S[~capt])
    return rgb.reshape(y1 - y0, w, 3)


_CACHE = {}


def render_frame(t, size=(FW, FH), ss=SS):
    w, h = int(size[0] * ss), int(size[1] * ss)
    m, inc, az, rot = scene(t)
    if "sky" not in _CACHE:
        _CACHE["sky"] = make_sky()
    if m >= 1 - 1e-9:
        tab = _CACHE.setdefault("tab", bake_table(1.0))
    else:
        tab = bake_table(m)
    lin = np.concatenate([render_rows(y, min(y + 270, h), w, h, tab, _CACHE["sky"], m, inc, az, rot) for y in range(0, h, 270)])
    lum = np.maximum(lin @ np.array([0.2126, 0.7152, 0.0722], np.float32), 1e-6)
    out = lin * ((1 - np.exp(-EXPO * lum)) / lum)[..., None]          # tone map luminance only, so hue does not wash out
    out = out + np.maximum(out.max(-1, keepdims=True) - 1, 0) * 0.5
    img = Image.fromarray((np.clip(out, 0, 1) ** (1 / 2.2) * 255 + .5).astype(np.uint8)).resize(tuple(size), Image.LANCZOS)
    hi = Image.fromarray((np.clip(np.asarray(img, np.float32) - 170, 0, None) * 3).clip(0, 255).astype(np.uint8))
    glow = np.asarray(hi.filter(ImageFilter.GaussianBlur(14 * size[0] / FW)), np.float32) * 0.45
    return np.clip(np.asarray(img, np.float32) + glow, 0, 255).astype(np.uint8)


# ---- lens UV map for compositing ----
def export_stmap(t, out_png, w=FW, h=FH):
    """16-bit PNG: per pixel the sky direction the ray finally sees as equirect UV (R = U, G = V, B = 1 sky / 0 shadow).
    Disk is not included (sky lens only). A .json next to it carries the camera numbers."""
    import cv2
    m, inc, az, _ = scene(t)
    tab = bake_table(m) if m < 1 - 1e-9 else bake_table(1.0)
    C, e, b = rays(0, h, w, h, m, inc, az)
    S, capt = escape(tab, *lookup(tab, b), C, e)
    u, v = equirect_uv(S)
    img = np.stack([u, v, (~capt).astype(float)], -1).reshape(h, w, 3)
    cv2.imwrite(out_png, (img[..., ::-1] * 65535 + .5).astype(np.uint16))
    cam = {"t": t, "M": m, "units": "1 = M (rs = 2)", "camera_location": (C * D).tolist(), "look_at": [0, 0, 0], "up": [0, 0, 1],
           "sensor_fit": "VERTICAL", "fov_vertical_deg": float(np.degrees(FOV_V)), "resolution": [w, h],
           "disk_r_in_out": [R_IN, R_OUT], "shadow_edge_b": 3 * np.sqrt(3) * m}
    with open(out_png.rsplit(".", 1)[0] + ".json", "w", encoding="utf-8") as fp:
        json.dump(cam, fp, indent=1)


# ---- check against analytic values ----
def _u_peri(bb):
    """Root of 1/b^2 = u^2 (1 - 2u) inside (0, 1/3): the closest approach u of a ray with impact parameter b."""
    lo, hi = 0.0, 1 / 3
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if mid * mid * (1 - 2 * mid) < 1 / bb ** 2 else (lo, mid)
    return lo


def _deflection(bb, h=1e-4):
    """Weak-field bending: start at closest approach, integrate to u = 0, bending = 2 phi_half - pi."""
    u, w, ph = _u_peri(bb), 0.0, 0.0
    f = lambda u: -u + 3 * u * u
    while True:
        k1u, k1w = w, f(u); k2u, k2w = w + h / 2 * k1w, f(u + h / 2 * k1u)
        k3u, k3w = w + h / 2 * k2w, f(u + h / 2 * k2u); k4u, k4w = w + h * k3w, f(u + h * k3u)
        un, w = u + h / 6 * (k1u + 2 * k2u + 2 * k3u + k4u), w + h / 6 * (k1w + 2 * k2w + 2 * k3w + k4w)
        if un <= 0:
            return 2 * (ph + h * u / (u - un)) - np.pi
        u, ph = un, ph + h


def check(verbose=True):
    """Compare against closed forms; asserts and returns the measured errors."""
    p = print if verbose else (lambda *a: None)
    res = {}
    tab = bake_table(1.0)
    bg, U, end, cap = tab
    bc = bg[np.flatnonzero(cap).max()]
    res["shadow_b_c"], res["shadow_b_c_theory"] = float(bc), float(3 * np.sqrt(3))
    res["shadow_rel_err"] = float(abs(bc / (3 * np.sqrt(3)) - 1))
    p(f"shadow edge b_c = {bc:.5f}, theory 3*sqrt(3) M = {3 * np.sqrt(3):.5f} (rel. diff {res['shadow_rel_err']:.1e})")
    j = np.searchsorted(bg, 3 * np.sqrt(3) * (1 + 1e-4))
    rmin, rth = 1 / U[:, j][U[:, j] < 1].max(), 1 / _u_peri(bg[j])
    res["peri_rel_err"], res["peri_r"] = float(abs(rmin / rth - 1)), float(rmin)
    p(f"b = b_c (1+1e-4): closest approach {rmin:.4f}, theory {rth:.4f} (just outside the photon sphere at 3M)")
    # theory (Keeton & Petters 2005, expansion in M/b): 4M/b + (15 pi/4)(M/b)^2 + (128/3)(M/b)^3 + (3465 pi/64)(M/b)^4
    for bb in (50.0, 200.0):
        x = 1 / bb
        dfl, th = _deflection(bb), 4 * x + 15 * np.pi / 4 * x ** 2 + 128 / 3 * x ** 3 + 3465 * np.pi / 64 * x ** 4
        res[f"deflection_b{bb:.0f}_rel_err"] = float(abs(dfl / th - 1))
        p(f"b = {bb:.0f}: bending {dfl:.6f} rad, series {th:.6f} (rel. diff {abs(dfl / th - 1):.1e})")
        assert abs(dfl / th - 1) < 1e-4, "weak-field bending differs from the series"
    t0 = bake_table(0.0)                                  # M = 0: straight line r sin(phi + asin(b/D)) = b
    jj = np.searchsorted(t0[0], 10.0)
    phs = np.arange(t0[1].shape[0]) * DPHI * STORE
    exact = np.sin(phs + np.arcsin(t0[0][jj] / D)) / t0[0][jj]
    ok = phs < np.pi - np.arcsin(t0[0][jj] / D)
    err = np.abs(t0[1][ok, jj] - exact[ok]).max() * D
    res["flat_line_err"] = float(err)
    p(f"M = 0 straight-line check: max error {err:.1e} (in u*D)")
    g_face, g_ap, g_re = redshift(10.0, 0.0, 1.0), redshift(10.0, 10.0, 1.0), redshift(10.0, -10.0, 1.0)
    res["g_face_err"] = float(abs(g_face - np.sqrt(0.7)))
    p(f"r = 10 g: face-on {g_face:.4f} (= sqrt(1-3M/r) {np.sqrt(0.7):.4f}), approaching side {g_ap:.3f}, receding side {g_re:.3f}")
    assert abs(bc / (3 * np.sqrt(3)) - 1) < 1e-3, "shadow edge differs from 3 sqrt(3) M"
    assert abs(rmin / rth - 1) < 1e-3 and abs(rmin - 3) < 0.03, "closest approach near the photon sphere differs from theory"
    assert err < 1e-4, "M = 0 rays are not straight"
    assert res["g_face_err"] < 1e-12 and g_ap > 1 > g_re
    inc, az = np.radians(70), 0.4                         # M = 0: the sky direction must equal the screen direction
    C, e, b = rays(0, 90, 160, 90, 0.0, inc, az)
    S, capt = escape(t0, *lookup(t0, b), C, e)
    _, f, right, up = camera(inc, az)
    k = np.tan(FOV_V / 2) / 45
    SX, SY = np.meshgrid((np.arange(160) - 80 + .5) * k, -(np.arange(90) - 45 + .5) * k)
    d = f + SX.ravel()[:, None] * right + SY.ravel()[:, None] * up
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    ang = np.degrees(np.arccos(np.clip((S * d).sum(1), -1, 1))).max()
    res["stmap_m0_deg"] = float(ang)
    p(f"STMap M = 0 check: sky vs screen direction max {ang:.2e} deg, captured rays {capt.sum()}")
    uv = np.array(equirect_uv(np.array([[1., 0, 0], [0, -1, 0], [0, 0, 1]]))).T
    assert ang < 1e-3 and not capt.any(), "M = 0 but light bends"
    assert np.allclose(uv, [[.5, .5], [.75, .5], [.5, 1]]), "equirect convention differs"
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", nargs="?", help="output .mp4")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--still", type=float, metavar="T")
    ap.add_argument("--stmap", type=float, metavar="T")
    ap.add_argument("--width", type=int, default=FW)
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args(argv)
    size = (a.width, a.width * 9 // 16)
    if a.check:
        check()
    elif a.still is not None:
        Image.fromarray(render_frame(a.still, size)).save(a.out)
    elif a.stmap is not None:
        export_stmap(a.stmap, a.out, *size)
    elif a.out:
        ff = video_writer(a.out, *size, FPS)
        with Pool(a.procs) as pool:
            for n, fr in enumerate(pool.starmap(render_frame, [(i / FPS, size) for i in range(NF)], chunksize=1)):
                ff.stdin.write(fr.tobytes())
        ff.stdin.close(); ff.wait()
        print("wrote", a.out)
    else:
        ap.error("give OUT.mp4 or --check")


if __name__ == "__main__":
    main()
