"""Double pendulum butterfly effect: N identical pendulums, start angles differing by EPS rad -> one white light splits into a rainbow.

    python -m physics_in_motion.double_pendulum --check
    python -m physics_in_motion.double_pendulum --still T OUT.png [--width 1280] [--hdri ROOM.hdr]
    python -m physics_in_motion.double_pendulum OUT.mp4 [--hdri ROOM.hdr]     (24 s, 30 fps)

Equations of motion: the textbook Lagrangian form for equal masses and lengths, written from scratch.
Physics is baked with fixed-dt RK4 first; frames only read the stored angles. Each pendulum has one rainbow colour and is
drawn additively, so overlapping pendulums add up to white and the colours separate once they diverge.
"""
import argparse
from multiprocessing import Pool

import cv2
import numpy as np

from .common import FH, FW, finish, room_background, video_writer

G, L = 9.81, 1.0
TH0, EPS, N = 2.6, 1e-8, 200            # start angle (both, at rest), theta2 difference between neighbours, pendulum count
DT, SUB = 1 / 2400, 10                  # RK4 step (s), store every SUB steps (240 Hz)
DUR = 24.0


def deriv(s):
    t1, t2, w1, w2 = s
    d = t1 - t2
    den = 3 - np.cos(2 * d)             # 2 m1 + m2 - m2 cos(2 delta), m1 = m2 = 1
    a1 = (-3 * G * np.sin(t1) - G * np.sin(t1 - 2 * t2) - 2 * np.sin(d) * (w2 ** 2 * L + w1 ** 2 * L * np.cos(d))) / (L * den)
    a2 = 2 * np.sin(d) * (2 * w1 ** 2 * L + 2 * G * np.cos(t1) + w2 ** 2 * L * np.cos(d)) / (L * den)
    return np.stack([w1, w2, a1, a2])


def bake(s0, dur=DUR, dt=DT, sub=SUB):
    s, out = s0.astype(np.float64), []
    for n in range(int(round(dur / dt)) + 1):
        if n % sub == 0:
            out.append(s.copy())
        k1 = deriv(s)
        k2 = deriv(s + dt / 2 * k1)
        k3 = deriv(s + dt / 2 * k2)
        k4 = deriv(s + dt * k3)
        s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return np.array(out)                # (frames, 4, N)


def energy(s):
    t1, t2, w1, w2 = s[..., 0, :], s[..., 1, :], s[..., 2, :], s[..., 3, :]
    return L ** 2 * (w1 ** 2 + 0.5 * w2 ** 2 + w1 * w2 * np.cos(t1 - t2)) - G * L * (2 * np.cos(t1) + np.cos(t2))


def start_state(n=N):
    i = np.arange(n) - (n - 1) / 2
    return np.stack([np.full(n, TH0), TH0 + i * EPS, np.zeros(n), np.zeros(n)])


def bobs(s):
    t1, t2 = s[..., 0, :], s[..., 1, :]
    x1, y1 = L * np.sin(t1), -L * np.cos(t1)
    return x1, y1, x1 + L * np.sin(t2), y1 - L * np.cos(t2)


def check(verbose=True, n=N, dur=DUR, mode_dur=20.0):
    """Normal-mode periods, RK4 energy drift, dt convergence of the neighbour separation, Lyapunov exponent."""
    p = print if verbose else (lambda *a: None)
    res = {}
    for sign, name in ((1, "slow"), (-1, "fast")):          # small-angle normal modes: omega^2 = g/l (2 -/+ sqrt 2)
        a = 0.01
        b = bake(np.array([[a], [sign * np.sqrt(2) * a], [0.0], [0.0]]), dur=mode_dur, sub=1)
        th = b[:, 0, 0]
        dn = np.where((th[:-1] > 0) & (th[1:] <= 0))[0]
        tz = (dn + th[dn] / (th[dn] - th[dn + 1])) * DT
        per = np.diff(tz).mean()
        theory = 2 * np.pi / np.sqrt(G / L * (2 - sign * np.sqrt(2)))
        res[f"period_{name}_s"], res[f"period_{name}_theory_s"] = float(per), float(theory)
        res[f"period_{name}_rel_err"] = float(abs(per / theory - 1))
        p(f"{name} normal mode period {per:.5f} s, theory 2 pi/sqrt(g/l (2 -/+ sqrt2)) = {theory:.5f} s (diff {abs(per / theory - 1) * 100:.4f}%)")
        assert abs(per / theory - 1) < 1e-3, "normal mode period differs from theory"
    b = bake(start_state(n), dur=dur)
    e = energy(b)
    res["energy_max_rel_drift"] = de = float(np.abs(e / e[:1] - 1).max())
    p(f"energy max |dE/E| {de:.1e} ({dur:.0f} s, {n} pendulums)")
    assert de < 1e-6, "RK4 energy error too large: reduce DT"
    # chaos: absolute error (local 1e-10) grows thousands-fold in seconds; what the film shows is the neighbour separation, so test that vs dt
    tc = min(3.0, dur)
    b2 = bake(start_state(3), dur=tc, dt=DT / 2, sub=2 * SUB)
    sep = lambda s: s[:, 2] - s[:, 0]
    mid = n // 2
    rel = np.abs(sep(b2[-1]) - sep(b[int(tc / (DT * SUB)), :, mid - 1:mid + 2])).max() / np.abs(sep(b2[-1])).max()
    res["dt_halved_sep_rel_err"] = float(rel)
    p(f"rebake with dt/2: neighbour separation after {tc:.0f} s differs by {rel:.1e} (relative)")
    assert rel < 1e-3, "no dt convergence"
    t = np.arange(len(b)) * DT * SUB
    x2, y2 = bobs(b)[2:]
    spread = np.hypot(x2 - x2.mean(1, keepdims=True), y2 - y2.mean(1, keepdims=True)).max(1)
    d = np.hypot(b[:, 0, -1] - b[:, 0, 0], b[:, 1, -1] - b[:, 1, 0])        # angular distance between the two end pendulums
    win = (d > 1e-5) & (d < 1e-2) & (np.cumsum(d > 1e-2) == 0)
    if win.sum() > 10:
        res["lyapunov_per_s"] = lam = float(np.polyfit(t[win], np.log(d[win]), 1)[0])
        res["split_time_s"] = split = float(t[np.argmax(spread > 0.05)])
        p(f"divergence rate (Lyapunov estimate) lambda = {lam:.2f}/s: the gap grows e-fold every {1 / lam:.2f} s")
        p(f"spread passes 5 cm at t = {split:.2f} s (initial gap {EPS * (n - 1):.1e} rad)")
        if dur >= DUR and n == N:
            assert lam > 0.5 and 4 < split < 14, "chaotic split not visible, too early or too late: adjust TH0, EPS"
    return res


# ---- drawing (SS times oversampled, additive light, common.finish for the look) ----
SS = 1.5
PIVOT_Y, PX_FRAC = 0.47, 0.43                                   # 43% of the frame height is 2 l (fits up and down)
TRAIL, ROD, LINE, BOB = 0.9, 0.35, 0.9, 6.0                     # tail length s, rod/tail brightness per px, bob brightness
GAIN = 18.0 / N                                                 # one pendulum's brightness: all overlapped = 18 (burns white, blooms)
FPS, NF = 30, int(DUR * 30)


def palette(n):
    h = np.linspace(0, 0.8, n)[:, None]                         # red -> violet
    rgb = np.clip(np.abs((h * 6 + [0, 4, 2]) % 6 - 3) - 1, 0, 1)
    return rgb / rgb.mean(0)                                    # sums to white


def splat(acc, px, py, wgt, col, W, H):
    """Bilinear add of weight*colour at (px, py). px, py, wgt: (points, N); col: (N, 3)."""
    x0, y0 = np.floor(px).astype(np.int64), np.floor(py).astype(np.int64)
    fx, fy = px - x0, py - y0
    cid = np.broadcast_to(np.arange(px.shape[1]), px.shape)
    for dx, dy, k in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xx, yy = x0 + dx, y0 + dy
        ok = (xx >= 0) & (xx < W) & (yy >= 0) & (yy < H)
        idx, kw, c_ok = (yy * W + xx)[ok], (k * wgt)[ok], cid[ok]
        for c in range(3):
            acc[..., c] += np.bincount(idx, kw * col[c_ok, c], minlength=W * H).reshape(H, W).astype(np.float32)


def polyline(pts_x, pts_y, sub):
    """(points, N) polyline sampled sub times denser -> points and the length (px) each one carries."""
    t = np.linspace(0, 1, sub, endpoint=False)[None, :, None]
    x = (pts_x[:-1, None] * (1 - t) + pts_x[1:, None] * t).reshape(-1, pts_x.shape[1])
    y = (pts_y[:-1, None] * (1 - t) + pts_y[1:, None] * t).reshape(-1, pts_x.shape[1])
    ds = np.hypot(np.diff(pts_x, axis=0), np.diff(pts_y, axis=0))[:, None] / sub
    return x, y, np.broadcast_to(ds, (ds.shape[0], sub, ds.shape[2])).reshape(x.shape)


_G = {}


def init(b, size=(FW, FH), hdri=None):
    W, H = int(size[0] * SS), int(size[1] * SS)
    _G.update(b=b, col=palette(b.shape[2]), size=size, W=W, H=H, pivot=(W / 2, H * PIVOT_Y), px=PX_FRAC * H / (2 * L),
              bg=room_background(W, H, hdri))


def render_frame(t):
    b, col, W, H = _G["b"], _G["col"], _G["W"], _G["H"]
    pivot, pxs = _G["pivot"], _G["px"]
    to_px = lambda x, y: (pivot[0] + x * pxs, pivot[1] - y * pxs)
    n = int(round(t / (DT * SUB)))
    x1, y1, x2, y2 = bobs(b[max(0, n - int(TRAIL / (DT * SUB))):n + 1])
    (x1, y1), (x2, y2) = to_px(x1, y1), to_px(x2, y2)
    acc = np.zeros((H, W, 3), np.float32)
    if len(x2) > 1:                                              # tail of the lower bob, fading with age
        tx, ty, ds = polyline(x2, y2, 24)
        splat(acc, tx, ty, np.minimum(ds, 3) * LINE * GAIN * np.linspace(0, 1, len(tx))[:, None] ** 2, col, W, H)
    px0, py0 = np.full((1, b.shape[2]), pivot[0]), np.full((1, b.shape[2]), pivot[1])
    rx, ry, rds = polyline(np.concatenate([px0, x1[-1:], x2[-1:]]), np.concatenate([py0, y1[-1:], y2[-1:]]), 400)
    splat(acc, rx, ry, rds * ROD * GAIN, col, W, H)              # the two rods
    for bx, by in ((x1[-1:], y1[-1:]), (x2[-1:], y2[-1:])):
        splat(acc, bx, by, np.full(bx.shape, BOB * GAIN), col, W, H)
    acc = cv2.GaussianBlur(acc, (0, 0), 0.8 * SS)
    cv2.circle(acc, (int(pivot[0]), int(pivot[1])), int(3 * SS), (0.25, 0.25, 0.25), -1, cv2.LINE_AA)
    return finish(_G["bg"] + acc, int(t * 1000), _G["size"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", nargs="?")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--still", type=float, metavar="T")
    ap.add_argument("--hdri")
    ap.add_argument("--width", type=int, default=FW)
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args(argv)
    if a.check:
        check()
        return
    if not a.out:
        ap.error("give OUT or --check")
    size = (a.width, a.width * 9 // 16)
    b = bake(start_state())
    if a.still is not None:
        init(b, size, a.hdri)
        cv2.imwrite(a.out, render_frame(a.still)[..., ::-1])
        return
    ff = video_writer(a.out, *size, FPS)
    with Pool(a.procs, initializer=init, initargs=(b, size, a.hdri)) as pool:
        for fr in pool.imap(render_frame, [i / FPS for i in range(NF)]):
            ff.stdin.write(fr.tobytes())
    ff.stdin.close(); ff.wait()
    print("wrote", a.out)


if __name__ == "__main__":
    main()
