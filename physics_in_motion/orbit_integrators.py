"""Same planet, same time step: Euler (left, red) vs leapfrog (right, blue), with the energy error plotted below.

    python -m physics_in_motion.orbit_integrators OUT.mp4 [--width 1280]
    python -m physics_in_motion.orbit_integrators --check

Units GM = 1, semi-major axis a = 1, eccentricity E_CC, period T = 2 pi a^1.5, start at perihelion (r = a(1-e), v = sqrt((1+e)/(1-e))).
- Euler:    x <- x + v dt, v <- v + a(x_old) dt   (energy grows every orbit, the orbit unwinds)
- Leapfrog: v <- v + a dt/2, x <- x + v dt, v <- v + a dt/2   (symplectic: the energy error oscillates, it does not accumulate)
Physics is baked first; frames only read the stored states.
"""
import argparse

import numpy as np
from PIL import Image, ImageDraw

from .common import video_writer

E_CC, ORBITS, STEPS_PER_ORBIT = 0.5, 6, 1600
T = 2 * np.pi
DT = T / STEPS_PER_ORBIT
NSTEP = ORBITS * STEPS_PER_ORBIT


def acc(x):
    return -x / np.linalg.norm(x) ** 3


def bake(e=E_CC, orbits=ORBITS, spo=STEPS_PER_ORBIT):
    dt, nstep = T / spo, orbits * spo
    x0, v0 = np.array([1 - e, 0.0]), np.array([0.0, np.sqrt((1 + e) / (1 - e))])
    out = {k: np.empty((nstep + 1, 2)) for k in ("xe", "ve", "xl", "vl")}
    xe, ve, xl, vl = x0.copy(), v0.copy(), x0.copy(), v0.copy()
    for n in range(nstep + 1):
        out["xe"][n], out["ve"][n], out["xl"][n], out["vl"][n] = xe, ve, xl, vl
        xe, ve = xe + ve * dt, ve + acc(xe) * dt
        vl = vl + acc(xl) * dt / 2
        xl = xl + vl * dt
        vl = vl + acc(xl) * dt / 2
    energy = lambda x, v: 0.5 * (v ** 2).sum(1) - 1 / np.linalg.norm(x, axis=1)
    e0 = energy(out["xl"][:1], out["vl"][:1])[0]
    out["de"] = (energy(out["xe"], out["ve"]) - e0) / abs(e0)          # relative energy error
    out["dl"] = (energy(out["xl"], out["vl"]) - e0) / abs(e0)
    out["L"] = out["xl"][:, 0] * out["vl"][:, 1] - out["xl"][:, 1] * out["vl"][:, 0]   # angular momentum (leapfrog)
    return out


def check(b=None, verbose=True):
    p = print if verbose else (lambda *a: None)
    b = bake() if b is None else b
    spo = (len(b["xl"]) - 1) // ORBITS
    dt = T / spo
    xl = b["xl"]
    y = xl[:, 1]
    up = np.where((y[:-1] < 0) & (y[1:] >= 0) & (xl[:-1, 0] > 0))[0]    # crossings of the x axis near perihelion, going up
    tz = (up + y[up] / (y[up] - y[up + 1])) * dt
    period = np.diff(tz).mean()
    res = {"period": float(period), "period_theory": float(T), "period_rel_err": float(abs(period / T - 1)),
           "leapfrog_max_dE": float(np.abs(b["dl"]).max()), "leapfrog_first_orbit_max_dE": float(np.abs(b["dl"][:spo]).max()),
           "leapfrog_max_dL": float(np.abs(b["L"] / b["L"][0] - 1).max()),
           "euler_dE_per_orbit": [float(b["de"][k * spo]) for k in range(1, ORBITS + 1)]}
    p(f"leapfrog period {period:.5f}, Kepler 2 pi a^1.5 = {T:.5f} (diff {res['period_rel_err'] * 100:.3f}%)")
    p(f"leapfrog max |dE/E| {res['leapfrog_max_dE']:.2e} (does not accumulate: first orbit max {res['leapfrog_first_orbit_max_dE']:.2e})")
    p(f"leapfrog max |dL/L| {res['leapfrog_max_dL']:.1e}")
    p("Euler dE/|E| per orbit:", " ".join(f"{e:+.3f}" for e in res["euler_dE_per_orbit"]))
    assert res["period_rel_err"] < 0.005, "leapfrog period differs from Kepler"
    assert res["leapfrog_max_dE"] < 0.01, "leapfrog energy error above 1%"
    assert res["leapfrog_max_dE"] < 1.5 * res["leapfrog_first_orbit_max_dE"], "leapfrog energy error accumulates"
    assert res["leapfrog_max_dL"] < 1e-10, "central force but angular momentum not conserved"
    assert all(np.diff(res["euler_dE_per_orbit"]) > 0), "Euler energy should grow every orbit"
    return res


# ---- drawing (reference frame 1920x1080, drawn SS times larger then scaled) ----
FW, FH, FPS, NF = 1920, 1080, 30, 600
BG, RED, BLUE = (238, 236, 232), (214, 64, 48), (44, 98, 178)
REF, AXIS, STAR = (204, 201, 194), (214, 211, 205), (226, 150, 52)
SCALE = 280                                           # 1 AU in px; the unwound Euler orbit (x -2.30..0.60, y +-1.22) fits its panel
STAR_XY = [(480 + 0.85 * SCALE, 440), (1440 + 0.85 * SCALE, 440)]
GX0, GX1, GY0, GH = 140, 1780, 1010, 120              # energy graph: zero line at GY0, GH px upward


def _mix(c, k):
    return tuple(int(BG[j] + (c[j] - BG[j]) * k) for j in range(3))


def draw_frame(b, n, gscale, size=(FW, FH), ss=2):
    S = ss
    img = Image.new("RGB", (FW * S, FH * S), BG)
    d = ImageDraw.Draw(img)
    th = np.linspace(0, 2 * np.pi, 400)
    r = (1 - E_CC ** 2) / (1 + E_CC * np.cos(th))
    for (sx, sy), key, col in zip(STAR_XY, ("xe", "xl"), (RED, BLUE)):
        d.line([((sx + r[i] * np.cos(th[i]) * SCALE) * S, (sy - r[i] * np.sin(th[i]) * SCALE) * S) for i in range(len(th))],
               fill=REF, width=2 * S)                                         # the true Kepler orbit
        pts = b[key]
        to_px = lambda p: ((sx + p[0] * SCALE) * S, (sy - p[1] * SCALE) * S)
        for s in range(max(0, n - STEPS_PER_ORBIT), n, 8):                    # tail: last orbit, fading with age
            k = 1 - (n - s) / STEPS_PER_ORBIT
            d.line([to_px(p) for p in pts[s:min(s + 9, n + 1)]], fill=_mix(col, 0.15 + 0.85 * k), width=3 * S)
        d.ellipse([(sx - 16) * S, (sy - 16) * S, (sx + 16) * S, (sy + 16) * S], fill=STAR)
        px, py = to_px(pts[n])
        d.ellipse([px - 9 * S, py - 9 * S, px + 9 * S, py + 9 * S], fill=col)
    d.line([(GX0 * S, GY0 * S), (GX1 * S, GY0 * S)], fill=AXIS, width=2 * S)
    for key, col in (("de", RED), ("dl", BLUE)):
        idx = np.arange(0, n + 1, 4)
        gx = GX0 + (GX1 - GX0) * idx / NSTEP
        gy = GY0 - np.clip(b[key][idx] * gscale, -GH * 0.2, GH)
        if len(idx) > 1:
            d.line(list(zip(gx * S, gy * S)), fill=col, width=3 * S)
        d.ellipse([(gx[-1] - 5) * S, (gy[-1] - 5) * S, (gx[-1] + 5) * S, (gy[-1] + 5) * S], fill=col)
    return np.asarray(img.resize(tuple(size), Image.LANCZOS))


def render_frame(t, size=(FW, FH), b=None, ss=2):
    """t in seconds of a 20 s film."""
    b = bake() if b is None else b
    n = min(int(t * FPS), NF - 1) * NSTEP // NF
    return draw_frame(b, n, GH / b["de"].max(), size, ss)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", nargs="?")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--width", type=int, default=FW)
    a = ap.parse_args(argv)
    if a.check:
        check()
        return
    if not a.out:
        ap.error("give OUT.mp4 or --check")
    b, size = bake(), (a.width, a.width * 9 // 16)
    ff = video_writer(a.out, *size, FPS)
    for i in range(NF):
        ff.stdin.write(draw_frame(b, i * NSTEP // NF, GH / b["de"].max(), size).tobytes())
    ff.stdin.close(); ff.wait()
    print("wrote", a.out)


if __name__ == "__main__":
    main()
