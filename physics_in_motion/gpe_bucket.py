"""Newton's bucket: an ordinary fluid (left) vs a superfluid (right). Same colour language as lbm_tunnel (red = counter-clockwise vorticity).

    python -m physics_in_motion.gpe_bucket --check [--n 192]            (fast checks, a few minutes at most on CPU)
    python -m physics_in_motion.gpe_bucket --lattice [--n 512] [T]      (the long run: vortex lattice vs the Feynman rule, GPU recommended)
    python -m physics_in_motion.gpe_bucket OUT.mp4 [--seconds 20] [--n 512] [--width 1920]

Needs PyTorch (optional dependency; GPU if available, else CPU; PIM_CPU=1 forces CPU).
Units hbar = m = 1 -> circulation quantum kappa = h/m = 2 pi. Bucket radius RB, wall angular speed Omega(t) ramps 0 -> OMEGA.
- Left: axisymmetric Navier-Stokes dv/dt = nu (v'' + v'/r - v/r^2), v(RB) = Omega RB (viscous spin-up, time constant RB^2/(nu 3.83^2)).
  Vorticity w = v' + v/r. Dye lines are rotated by integrating the angular velocity v/r (exact advection for axisymmetric flow).
- Right: rotating-frame damped Gross-Pitaevskii (i - gamma) dpsi/dt = [-1/2 lap + V + g|psi|^2 - Omega L_z] psi, atom number fixed to 1 every step.
  Split-step: V half -> x (1/2 kx^2 + Omega y kx) half -> y (1/2 ky^2 - Omega x ky) full -> x half -> V half (alternating-direction FFT for
  the rotation term, Bao & Wang 2006). The screen shows the lab frame: the rotating-frame field is turned by the accumulated angle.
- complex64 (enough to read phase windings).
"""
import argparse

import numpy as np

from .common import require_torch, video_writer

RB, OMEGA, T_RAMP, T_END = 8.0, 0.6, 15.0, 140.0
DT = 0.001
L = 20.0                                           # box side (-10..10)
G, GAMMA, V0, WALL_W = 4000.0, 0.08, 300.0, 0.15   # N = 1 -> rho = 1/(pi RB^2), mu ~ G/(pi RB^2) ~ 20, healing length ~ 0.16
NU, NR = 0.22, 200
BG, FLUID, RED, BLUE = (238, 236, 232), (214, 226, 238), (214, 64, 48), (44, 98, 178)
WALLC, DOTC, DYE = (70, 70, 72), (200, 198, 192), (58, 62, 74)
FW, FH = 1920, 1080


def omega_at(t):
    s = min(max(t / T_RAMP, 0.0), 1.0)
    return OMEGA * s * s * (3 - 2 * s)


class Bucket:
    def __init__(self, n=512, dt=DT, bump=0.5, pr=400, seed=5):
        T, dev = require_torch()
        self.T, self.dev, self.n, self.dt = T, dev, n, dt
        T.manual_seed(seed)
        f32 = dict(dtype=T.float32, device=dev)
        self.dx = L / n
        xs = (T.arange(n, **f32) - n / 2) * self.dx
        self.Y, self.X = T.meshgrid(xs, xs, indexing="ij")           # [iy, ix]
        k = (2 * T.pi * T.fft.fftfreq(n, d=self.dx)).to(dev).float()
        self.KX, self.KY = k[None, :], k[:, None]
        self.RR = T.sqrt(self.X ** 2 + self.Y ** 2)
        # Small bumps on the wall (m = 3..12, fixed random). A perfectly smooth wall never crosses the vortex-nucleation threshold:
        # zero vortices at t = 140. The bumps rotate with the wall, so they are static in the rotating frame.
        gen = T.Generator().manual_seed(11)
        m = T.arange(3, 13, dtype=T.float32)
        a, ph = T.rand(10, generator=gen), 2 * T.pi * T.rand(10, generator=gen)
        th = T.atan2(self.Y, self.X).cpu()
        b = (a[:, None, None] * T.cos(m[:, None, None] * th + ph[:, None, None])).sum(0)
        b = (b - b.min()) / (b.max() - b.min())
        self.RWALL = RB - bump * b.to(dev)
        self.V = V0 * 0.5 * (1 + T.tanh((self.RR - self.RWALL) / WALL_W))
        self.C = (1j + GAMMA) / (1 + GAMMA ** 2)                      # dpsi/dt = -C H psi
        self.noise_amp = 0.3 / np.sqrt(np.pi * RB * RB)
        self.edge = ((self.RR > RB - 2.0) & (self.RR < RB)).float()
        self.dr = RB / NR
        self.rr = T.arange(NR + 1, device=dev, dtype=T.float64) * self.dr
        self._painter(pr)

    # ---- superfluid ----
    def norm(self, psi):
        return psi / self.T.sqrt((psi.abs() ** 2).sum() * self.dx * self.dx)

    def init_psi(self):
        T = self.T
        inside = (self.RR < RB - 0.3).float()
        return self.norm((inside * (1 + 0.02 * T.randn(self.n, self.n, device=self.dev))).to(T.complex64))

    def step(self, psi, om, noise=0.0, dt=None):
        T, C, dt = self.T, self.C, dt or self.dt
        psi = psi * T.exp(-C * (self.V + G * psi.abs() ** 2) * (dt / 2))
        ex = T.exp(-C * (0.5 * self.KX ** 2 + om * self.Y * self.KX) * (dt / 2))      # x: y fixed per row -> exact in kx space
        ey = T.exp(-C * (0.5 * self.KY ** 2 - om * self.X * self.KY) * dt)            # y: x fixed per column
        psi = T.fft.ifft(T.fft.fft(psi, dim=1) * ex, dim=1)
        psi = T.fft.ifft(T.fft.fft(psi, dim=0) * ey, dim=0)
        psi = T.fft.ifft(T.fft.fft(psi, dim=1) * ex, dim=1)
        psi = psi * T.exp(-C * (self.V + G * psi.abs() ** 2) * (dt / 2))
        if noise > 0:       # weak thermal noise at the wall: bumps alone stalled at 13 vortices (metastable, 0.6 of the Feynman value)
            psi = psi + noise * self.edge * T.randn(self.n, self.n, 2, device=self.dev).mul(np.sqrt(dt)).view(T.complex64)[..., 0]
        return self.norm(psi)

    def windings(self, psi):
        """Phase winding per 2x2 cell (+1 counter-clockwise vortex, -1 clockwise), and the cell-centre radius."""
        T = self.T
        ph = T.angle(psi)
        wrap = lambda d: (d + T.pi) % (2 * T.pi) - T.pi
        a, b, c, d = ph[:-1, :-1], ph[:-1, 1:], ph[1:, 1:], ph[1:, :-1]
        w = T.round((wrap(b - a) + wrap(c - b) + wrap(d - c) + wrap(a - d)) / (2 * T.pi))
        rc = T.sqrt((self.X[:-1, :-1] + self.dx / 2) ** 2 + (self.Y[:-1, :-1] + self.dx / 2) ** 2)
        w[rc > RB - 0.85] = 0                                          # phase noise where the density is ~0 near the wall
        return w, rc

    def circulation(self, psi, r):
        """Winding of the phase along a circle of radius r = (1/2 pi) oint grad(phase).dl (must be an integer)."""
        T = self.T
        th = T.linspace(0, 2 * T.pi, 4001, device=self.dev)[:-1]
        grid = T.stack([r * T.cos(th) / (L / 2), r * T.sin(th) / (L / 2)], -1)[None, None]
        re = T.nn.functional.grid_sample(psi.real[None, None], grid, align_corners=False)[0, 0, 0]
        im = T.nn.functional.grid_sample(psi.imag[None, None], grid, align_corners=False)[0, 0, 0]
        ph = T.atan2(im, re)
        return float(((T.roll(ph, -1) - ph + T.pi) % (2 * T.pi) - T.pi).sum() / (2 * T.pi))

    # ---- ordinary fluid ----
    def fluid_init(self):
        z = lambda: self.T.zeros(NR + 1, device=self.dev, dtype=self.T.float64)
        return {"v": z(), "phi": z()}

    def fluid_step(self, s, om, dt=None):
        dt, dr, rr = dt or self.dt, self.dr, self.rr
        sub = int(np.ceil(NU * dt / dr ** 2 / 0.4))                    # explicit scheme: keep nu dt / dr^2 below 0.4 by sub-stepping
        if sub > 1:
            for _ in range(sub):
                self.fluid_step(s, om, dt / sub)
            return
        v = s["v"]
        lap = self.T.zeros_like(v)
        r = rr[1:-1]
        lap[1:-1] = (v[2:] - 2 * v[1:-1] + v[:-2]) / dr ** 2 + (v[2:] - v[:-2]) / (2 * dr * r) - v[1:-1] / r ** 2
        v = v + NU * dt * lap                                          # explicit: dt nu / dr^2 must stay < 0.5
        v[0], v[-1] = 0.0, om * RB
        s["v"] = v
        angv = self.T.empty_like(v)
        angv[1:] = v[1:] / rr[1:]
        angv[0] = angv[1]
        s["phi"] = s["phi"] + angv * dt

    def fluid_vort(self, v):
        w = self.T.empty_like(v)
        w[1:-1] = (v[2:] - v[:-2]) / (2 * self.dr) + v[1:-1] / self.rr[1:-1]
        w[0], w[-1] = 2 * v[1] / self.dr, w[-2]
        return w

    # ---- drawing ----
    def _painter(self, pr):
        T, dev = self.T, self.dev
        self.pr = pr
        self.S = 2 * (pr + int(0.075 * pr))
        py, px = T.meshgrid(T.arange(self.S, device=dev, dtype=T.float32), T.arange(self.S, device=dev, dtype=T.float32), indexing="ij")
        self.PX, self.PY = (px + 0.5 - self.S / 2) / pr * RB, -(py + 0.5 - self.S / 2) / pr * RB
        self.PR_ = T.sqrt(self.PX ** 2 + self.PY ** 2)
        self.PTH = T.atan2(self.PY, self.PX)
        self.wall_in = RB - 0.55
        self.wall_out = self.wall_in + 14 * RB / pr
        sm = lambda x: (x * pr / RB + 0.5).clamp(0, 1)
        self.inside = sm(self.wall_in - self.PR_)[..., None]
        self.ring = (sm(self.PR_ - self.wall_in) * sm(self.wall_out - self.PR_))[..., None]
        self.vort_full = 2 * OMEGA / 0.55                              # rigid-rotation vorticity 2 Omega = 55% red
        self.col = {k: T.tensor(v, dtype=T.float32, device=dev) for k, v in dict(bg=BG, fluid=FLUID, red=RED, blue=BLUE, wall=WALLC, dot=DOTC, dye=DYE).items()}
        g = T.exp(-(T.arange(-12, 13, device=dev, dtype=T.float32) * self.dx / 0.13) ** 2 / 2)
        self.gk = (g[:, None] * g[None, :])[None, None]

    def _disc(self, cx, cy, r):
        return ((r - self.T.sqrt((self.PX - cx) ** 2 + (self.PY - cy) ** 2)) * self.pr / RB + 0.5).clamp(0, 1)[..., None]

    def _wall(self, img, theta):
        c = self.col
        img = img + (c["wall"] - img) * self.ring
        rm = (self.wall_in + self.wall_out) / 2
        return img + (c["dot"] - img) * self._disc(rm * np.cos(theta), rm * np.sin(theta), (self.wall_out - self.wall_in) * 0.42)

    def _interp_r(self, f):
        idx = (self.PR_ / self.dr).clamp(0, NR - 1e-4)
        i0 = idx.floor().long()
        a = idx - i0
        f = f.float()
        return f[i0] * (1 - a) + f[i0 + 1] * a

    def draw_fluid(self, s, theta):
        T, c = self.T, self.col
        w = self._interp_r(self.fluid_vort(s["v"]))
        kk = (w / self.vort_full).clamp(-1, 1)[..., None]
        col = T.where(kk > 0, c["fluid"] + (c["red"] - c["fluid"]) * kk, c["fluid"] + (c["blue"] - c["fluid"]) * -kk)
        sec = 2 * np.pi / 6                                                # 6 dye lines: radial at first, wound by the integrated angular speed
        rel = (self.PTH - self._interp_r(s["phi"])) % sec
        dist = T.minimum(rel, sec - rel) * self.PR_ * self.pr / RB          # px
        phi = s["phi"]
        dphi = T.empty_like(phi)
        dphi[1:-1] = (phi[2:] - phi[:-2]) / (2 * self.dr)
        dphi[0], dphi[-1] = dphi[1], dphi[-2]
        gap = sec * self.PR_ / T.sqrt(1 + (self.PR_ * self._interp_r(dphi)) ** 2) * self.pr / RB   # neighbour spacing; moire below 8 px -> fade the lines out
        line = ((2.5 - dist).clamp(0, 1) * (self.PR_ > 0.4).float() * ((gap - 8) / 10).clamp(0, 1) * 0.6)[..., None]
        col = col + (c["dye"] - col) * line
        return self._wall(c["bg"] + (col - c["bg"]) * self.inside, theta)

    def vortex_map(self, psi):
        w = self.T.nn.functional.pad(self.windings(psi)[0], (0, 1, 0, 1))
        return (self.T.nn.functional.conv2d(w[None, None], self.gk, padding=12)[0, 0] * 0.85).clamp(-1, 1)

    def draw_super(self, psi, theta):
        T, c = self.T, self.col
        co, si = np.cos(theta), np.sin(theta)
        grid = T.stack([(co * self.PX + si * self.PY) / (L / 2), (-si * self.PX + co * self.PY) / (L / 2)], -1)[None]   # lab -> rotating frame
        rho0 = 1.0 / (np.pi * RB * RB)
        gs = lambda f: T.nn.functional.grid_sample(f[None, None], grid, align_corners=False)[0, 0]
        dens = gs(psi.abs() ** 2 / rho0).clamp(0, 1)[..., None]
        vm = gs(self.vortex_map(psi))[..., None]
        col = c["bg"] + (c["fluid"] - c["bg"]) * dens                      # density 0 = empty hole
        col = col + (c["red"] - col) * vm.clamp(0, 1) + (c["blue"] - col) * (-vm).clamp(0, 1)
        return self._wall(c["bg"] + (col - c["bg"]) * self.inside, theta)

    def frame(self, fl, psi, theta, size=(FW, FH)):
        T = self.T
        w, h = size
        canvas = self.col["bg"].expand(h, w, 3).clone()
        y0 = h // 2 - self.S // 2
        for cx, img in zip((w // 4, 3 * w // 4), (self.draw_fluid(fl, theta), self.draw_super(psi, theta))):
            canvas[max(y0, 0):y0 + self.S, cx - self.S // 2:cx + self.S // 2] = img[max(-y0, 0):h - y0]
        return canvas.round().clamp(0, 255).to(T.uint8).cpu().numpy()

    # ---- run ----
    def run(self, t_frames, on_frame, dt=None, noise_on=True):
        """Fixed-dt run to the end; calls on_frame(t, fluid, psi, theta) at each time in t_frames (ascending)."""
        dt = dt or self.dt
        psi, fl, t, theta, n = self.init_psi(), self.fluid_init(), 0.0, 0.0, 0
        for tf in t_frames:
            while t < tf - 1e-9:
                om = omega_at(t + dt / 2)
                nz = self.noise_amp * min(max((70 - t) / 10, 0.0), 1.0) if noise_on else 0.0      # noise ramps off between t = 60 and 70
                psi = self.step(psi, om, nz, dt)
                self.fluid_step(fl, om, dt)
                theta += om * dt
                t += dt
                n += 1
            assert bool(self.T.isfinite(psi.real).all()), "GPE diverged: check dt"
            on_frame(t, fl, psi, theta)
        return psi, fl


def check_lattice(b, psi, fl, verbose=True):
    """Long-run check: quantised circulation, circulation = vortices inside, Feynman vortex density 2 Omega/kappa."""
    p = print if verbose else (lambda *a: None)
    T = b.T
    w, rc = b.windings(psi)
    res = {"vortices_pos": int((w > 0).sum()), "vortices_neg": int((w < 0).sum())}
    p(f"vortices +{res['vortices_pos']} / -{res['vortices_neg']}")
    for r in (3.0, 5.0, 7.0):
        inside, circ = int(w[rc < r].sum()), b.circulation(psi, r)
        p(f"r={r}: circulation/kappa = {circ:.3f}, vortices inside = {inside}")
        assert abs(circ - round(circ)) < 0.05, "circulation is not an integer multiple of kappa"
        assert round(circ) == inside, "circulation != vortices inside"
    # Feynman: vortex density 2 Omega/kappa = Omega/pi. A cylindrical bucket keeps a vortex-free rim (Fetter, RMP 2009), so use the nearest
    # neighbour distance well inside. Triangular lattice: (sqrt3/2) b^2 = pi/Omega
    iy, ix = T.nonzero(w, as_tuple=True)
    pos = T.stack([b.X[iy, ix] + b.dx / 2, b.Y[iy, ix] + b.dx / 2], -1)
    d = T.cdist(pos, pos) + T.eye(len(pos), device=b.dev) * 1e9
    inner = pos.norm(dim=1) < 0.6 * RB
    nn, bth = float(d.min(1).values[inner].mean()), float(np.sqrt(2 * np.pi / (np.sqrt(3) * OMEGA)))
    res.update(nn_distance=nn, nn_theory=bth, nn_ratio=nn / bth, inner_vortices=int(inner.sum()))
    p(f"Feynman rule: {res['inner_vortices']} inner vortices, nearest-neighbour {nn:.2f}, triangular lattice theory {bth:.2f} (ratio {nn / bth:.2f})")
    assert 0.85 < nn / bth < 1.15, "away from the Feynman density"
    return res


def check_fast(n=192, verbose=True):
    """Quick checks that run in minutes on CPU: viscous spin-up to rigid rotation, TF ground state, quantised single vortex."""
    p = print if verbose else (lambda *a: None)
    b = Bucket(n, bump=0.0)
    T = b.T
    res = {"n": n, "device": b.dev}
    fl, dt = b.fluid_init(), 0.002
    for i in range(int(T_END / dt)):                               # ordinary fluid: the whole bucket ends in rigid rotation v = Omega r
        b.fluid_step(fl, omega_at(i * dt + dt / 2), dt)
    rig = float(fl["v"][NR // 2] / (OMEGA * b.rr[NR // 2]))
    res["rigid_rotation_ratio"] = rig
    p(f"ordinary fluid, r = RB/2: v / (Omega r) = {rig:.4f} (rigid rotation = 1)")
    assert abs(rig - 1) < 0.01
    psi = b.init_psi()                                             # ground state: relax the damped GPE with the bucket at rest
    for _ in range(int(3.0 / 0.002)):
        psi = b.step(psi, 0.0, 0.0, 0.002)
    ke = (T.fft.fft2(psi).abs() ** 2 * 0.5 * (b.KX ** 2 + b.KY ** 2)).sum() / (T.fft.fft2(psi).abs() ** 2).sum()
    rho = psi.abs() ** 2
    mu = float(ke + ((b.V + G * rho) * rho).sum() * b.dx ** 2)
    core = rho[b.RR < RB - 2.0]
    mu_tf = G / (np.pi * RB ** 2)                                  # hard-wall estimate; the soft wall (V rises over 0.15) shrinks the radius by ~0.3
    res.update(mu=mu, mu_hard_wall=float(mu_tf), mu_hard_wall_rel_diff=abs(mu / mu_tf - 1), mu_vs_g_rho_core=float(mu / (G * core.mean()) - 1),
               density_flatness=float(core.std() / core.mean()))
    p(f"ground state: mu = {mu:.2f}; Thomas-Fermi mu = g * rho_core = {G * float(core.mean()):.2f}; hard-wall G/(pi RB^2) = {mu_tf:.2f} ({res['mu_hard_wall_rel_diff'] * 100:.1f}% off: soft wall)")
    assert abs(res["mu_vs_g_rho_core"]) < 0.01 and res["mu_hard_wall_rel_diff"] < 0.15 and res["density_flatness"] < 0.05, "ground state is not Thomas-Fermi-like"
    ph = T.atan2(b.Y, b.X)                                         # imprint one vortex: circulation must be exactly 1
    pv = psi * T.exp(1j * ph).to(T.complex64)
    circ = [b.circulation(pv, r) for r in (2.0, 4.0, 6.0)]
    w, _ = b.windings(pv)
    res.update(imprinted_circulation=circ, imprinted_winding_sum=int(w.sum()))
    p(f"imprinted single vortex: circulation/kappa at r = 2, 4, 6: {', '.join(f'{c:.3f}' for c in circ)}; winding sum {int(w.sum())}")
    assert all(abs(c - 1) < 0.02 for c in circ) and int(w.sum()) == 1
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", nargs="?")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--lattice", nargs="?", const=T_END, type=float, metavar="T")
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--dt", type=float, default=DT)
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=FW)
    a = ap.parse_args(argv)
    if a.check:
        check_fast(a.n if a.n != 512 else 192)
    elif a.lattice is not None:
        b = Bucket(a.n, dt=a.dt)
        check_lattice(b, *b.run([a.lattice], lambda *x: None))
    elif a.out:
        size = (a.width, a.width * 9 // 16)
        b = Bucket(a.n, dt=a.dt, pr=int(400 * a.width / FW))
        ff = video_writer(a.out, *size, a.fps)
        nf = int(a.seconds * a.fps)
        b.run([T_END * (i + 1) / nf for i in range(nf)], lambda t, fl, psi, th: ff.stdin.write(b.frame(fl, psi, th, size).tobytes()))
        ff.stdin.close(); ff.wait()
        print("wrote", a.out)
    else:
        ap.error("give OUT.mp4, --check or --lattice")


if __name__ == "__main__":
    main()
