"""Lattice Boltzmann (D2Q9, BGK) wind tunnel: Karman vortex street (top) vs a spinning cylinder, the Magnus effect (bottom).

    python -m physics_in_motion.lbm_tunnel --check [--r 12]
    python -m physics_in_motion.lbm_tunnel OUT.mp4 [--seconds 12] [--fps 30] [--r 20]

Needs PyTorch (optional dependency; GPU if available, else CPU; PIM_CPU=1 forces CPU).
- Reynolds number Re = u0 D / nu, nu = (tau - 1/2)/3 in lattice units. Top and bottom share Re; only the bottom cylinder surface rotates
  (tangential speed = alpha u0).
- Moving-wall bounce back: f_ibar = f_i - 6 w_i rho (e_i . u_w)  (Ladd correction, c_s^2 = 1/3)
- Colour = vorticity w = dv/dx - du/dy (red counter-clockwise, blue clockwise), grey = cylinder. Fixed dt and a fixed initial
  perturbation: the same input gives the same film.
The default grid is 1280 x 320 with R = 20; --r scales the whole tunnel (grid = 64 R by 16 R).
"""
import argparse

import numpy as np

from .common import require_torch, video_writer

E_NP = [[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]]
OPP = [0, 3, 4, 1, 2, 7, 8, 5, 6]
U0, RE, ALPHA = 0.05, 100.0, 2.0     # inflow speed; wall speed alpha*u0 must stay <= 0.1 (diverged at 0.16); Re=100: alpha>1.9 stops the street (Mittal & Kumar 2003)
BG, RED, BLUE, CYL, DOT = (238, 236, 232), (214, 64, 48), (44, 98, 178), (70, 70, 72), (200, 198, 192)


class Tunnel:
    def __init__(self, r=20, scale=1.5):
        self.torch, self.dev = require_torch()
        T, dev = self.torch, self.dev
        self.R, self.nx, self.ny = r, 64 * r, 16 * r
        self.cx, self.cy = self.nx // 6, self.ny // 2
        self.nu = U0 * 2 * r / RE
        self.tau = 3 * self.nu + 0.5
        self.warm = int(self.nx / U0)                        # about one flow-through time
        self.scale = scale
        f32 = dict(dtype=T.float32, device=dev)
        self.E = T.tensor(E_NP, **f32)
        self.W = T.tensor([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4, **f32)
        yy, xx = T.meshgrid(T.arange(self.ny, **f32), T.arange(self.nx, **f32), indexing="ij")
        self.xx, self.yy = xx, yy
        self.solid = (xx - self.cx) ** 2 + (yy - self.cy) ** 2 <= r * r
        nb = T.zeros_like(self.solid)
        for dx, dy in E_NP[1:]:
            nb |= T.roll(~self.solid, shifts=(dy, dx), dims=(0, 1))
        self.bound, self.inner = self.solid & nb, self.solid & ~nb    # wall = solid cells touching fluid; inner cells reset to rest each step
        self.inlet = self.feq(T.ones((self.ny, 1), **f32), T.full((self.ny, 1), U0, **f32), T.zeros((self.ny, 1), **f32))

    def feq(self, rho, ux, uy):
        E, W = self.E, self.W
        eu = E[:, 0, None, None] * ux + E[:, 1, None, None] * uy
        return W[:, None, None] * rho * (1 + 3 * eu + 4.5 * eu * eu - 1.5 * (ux * ux + uy * uy))

    def make_case(self, alpha):
        T, E, W, R = self.torch, self.E, self.W, self.R
        om = alpha * U0 / R                                  # counter-clockwise for alpha > 0
        uwx, uwy = -om * (self.yy - self.cy) * self.solid, om * (self.xx - self.cx) * self.solid
        corr = 6 * W[:, None, None] * (E[:, 0, None, None] * uwx + E[:, 1, None, None] * uwy)
        ux = T.full((self.ny, self.nx), U0, device=self.dev)
        uy = 1e-3 * T.sin(2 * T.pi * self.xx / self.nx)      # fixed symmetry-breaking perturbation
        return {"f": self.feq(T.ones((self.ny, self.nx), device=self.dev), ux, uy), "corr": corr[:, self.bound][OPP], "alpha": alpha}

    def step(self, c):
        T, E, W = self.torch, self.E, self.W
        f = c["f"]
        rho = f.sum(0)
        ux = (f * E[:, 0, None, None]).sum(0) / rho
        uy = (f * E[:, 1, None, None]).sum(0) / rho
        f += (self.feq(rho, ux, uy) - f) / self.tau          # BGK collision
        for i in range(9):                                    # streaming
            f[i] = T.roll(f[i], shifts=(E_NP[i][1], E_NP[i][0]), dims=(0, 1))
        for up, dn in ((2, 4), (5, 8), (6, 7)):               # free-slip top/bottom (mirror): undo roll's wrap-around and flip y
            a, b = f[up, 0].clone(), f[dn, -1].clone()
            f[up, 0], f[dn, -1] = b, a
        fb = f[:, self.bound]
        f[:, self.bound] = fb[OPP] - c["corr"]               # bounce back + moving wall correction (rho ~ 1)
        f[:, self.inner] = W[:, None]
        f[:, :, 0:1] = self.inlet                             # inlet: equilibrium
        f[:, :, -1] = f[:, :, -2]                             # outlet: zero gradient
        return ux, uy

    # ---- drawing ----
    def vort_rgb(self, ux, uy, angle):
        T = self.torch
        ph, pw = int(self.ny * self.scale), int(self.nx * self.scale)
        w = (T.roll(uy, -1, 1) - T.roll(uy, 1, 1)) - (T.roll(ux, -1, 0) - T.roll(ux, 1, 0))
        w[:, :2] = w[:, -2:] = 0                              # roll glued the far side on: fake vorticity at the ends
        w[:1] = w[-1:] = 0
        w[self.solid] = 0
        w = T.nn.functional.avg_pool2d(w[None, None], 3, stride=1, padding=1, count_include_pad=False)[0, 0]   # tame stair-step noise at the wall
        big = T.nn.functional.interpolate(w.flip(0)[None, None], size=(ph, pw), mode="bilinear", align_corners=False)[0, 0]
        k = (big / (0.25 * U0)).clamp(-1, 1)[..., None]
        bg, red, blue, cyl, dot = (T.tensor(c, dtype=T.float32, device=self.dev) for c in (BG, RED, BLUE, CYL, DOT))
        img = T.where(k > 0, bg + (red - bg) * k, bg + (blue - bg) * -k)
        py, px = T.meshgrid(T.arange(ph, device=self.dev, dtype=T.float32), T.arange(pw, device=self.dev, dtype=T.float32), indexing="ij")
        gx, gy = (px + 0.5) / self.scale - 0.5, (self.ny - 1) - ((py + 0.5) / self.scale - 0.5)
        disc = lambda cx, cy, r: ((r - T.sqrt((gx - cx) ** 2 + (gy - cy) ** 2)) * self.scale + 0.5).clamp(0, 1)[..., None]
        img = img + (cyl - img) * disc(self.cx, self.cy, self.R + 1.0)
        img = img + (dot - img) * disc(self.cx + 0.62 * self.R * np.cos(angle), self.cy + 0.62 * self.R * np.sin(angle), 0.2 * self.R)
        return img.round().clamp(0, 255).to(T.uint8).cpu().numpy()

    def run_cases(self, alphas, steps, record=None):
        cases = [self.make_case(a) for a in alphas]
        for _ in range(steps):
            for c in cases:
                self.step(c)
        return cases


def check(r=12, verbose=True, periods=4):
    """Strouhal number of the still-cylinder wake vs the literature (St ~ 0.164 at Re = 100 unbounded; blockage raises it)."""
    p = print if verbose else (lambda *a: None)
    tun = Tunnel(r)
    c = tun.make_case(0.0)
    for _ in range(tun.warm):
        tun.step(c)
    px, n = tun.cx + 3 * 2 * r, int(periods * 2 * r / (0.17 * U0))
    sig = np.empty(n)
    for k in range(n):                                       # uy at a point 3 D behind the cylinder
        _, uy = tun.step(c)
        sig[k] = float(uy[tun.cy, px])
    s = sig - sig.mean()
    up = np.where((s[:-1] < 0) & (s[1:] >= 0))[0]
    tz = up + s[up] / (s[up] - s[up + 1])                    # interpolated upward zero crossings
    period = (tz[-1] - tz[0]) / (len(tz) - 1)
    st = 2 * r / (U0 * period)
    blockage = 2 * r / tun.ny
    p(f"grid {tun.nx}x{tun.ny} on {tun.dev}, Re={RE:g}, tau={tun.tau:.4f}: {len(tz)} crossings, period {period:.1f} steps")
    p(f"Strouhal St = {st:.3f} (literature 0.164 unbounded, blockage D/H = {blockage:.3f} raises it)")
    assert 0.15 < st < 0.21, "St outside range: check boundaries and tau"
    return {"r": r, "grid": [tun.nx, tun.ny], "device": tun.dev, "crossings": int(len(tz)), "period_steps": float(period),
            "strouhal": float(st), "strouhal_literature": 0.164, "blockage": blockage, "steps": tun.warm + n}


def render_frame(tun, cases, fr, steps_per_frame=25):
    """Advance every case by one frame and return the stacked 2-panel image (uint8)."""
    for _ in range(steps_per_frame):
        fields = [tun.step(c) for c in cases]
    assert all(bool(tun.torch.isfinite(u).all()) for u, _ in fields), "diverged: lower u0 or raise tau"
    n = tun.warm + (fr + 1) * steps_per_frame
    panels = [tun.vort_rgb(ux, uy, np.pi / 2 + c["alpha"] * U0 / tun.R * n) for c, (ux, uy) in zip(cases, fields)]
    h, w = panels[0].shape[:2]
    gap = h // 12
    canvas = np.empty((2 * h + 3 * gap, w, 3), np.uint8)
    canvas[:] = BG
    for k, pn in enumerate(panels):
        canvas[gap + k * (h + gap):gap + k * (h + gap) + h] = pn
    return canvas


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", nargs="?")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--seconds", type=float, default=12)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--r", type=int, default=20, help="cylinder radius in cells; grid = 64 R x 16 R")
    a = ap.parse_args(argv)
    if a.check:
        check(a.r)
        return
    if not a.out:
        ap.error("give OUT.mp4 or --check")
    tun = Tunnel(a.r)
    print(f"Re={RE} tau={tun.tau:.4f} nu={tun.nu:.5f} grid={tun.nx}x{tun.ny} device={tun.dev}", flush=True)
    cases = tun.run_cases([0.0, ALPHA], tun.warm)
    ff = None
    for fr in range(int(a.seconds * a.fps)):
        img = render_frame(tun, cases, fr)
        ff = ff or video_writer(a.out, img.shape[1], img.shape[0], a.fps)
        ff.stdin.write(img.tobytes())
    ff.stdin.close(); ff.wait()
    print("wrote", a.out)


if __name__ == "__main__":
    main()
