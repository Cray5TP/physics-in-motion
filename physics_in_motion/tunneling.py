"""Quantum tunnelling: a glowing wave packet hits a thin wall; part reflects (interference fringes), part goes through.

    python -m physics_in_motion.tunneling --check [--nx 1024]
    python -m physics_in_motion.tunneling --still T[,T2,..] OUT.png [--nx 1024] [--hdri ROOM.hdr]
    python -m physics_in_motion.tunneling OUT.mp4 [--nx 1024]          (20 s, 30 fps)

Units hbar = m = 1, i psi_t = -1/2 laplacian psi + V psi. Symmetric split-step FFT (half V, kinetic, half V); the edges absorb (cos^1/8 mask).
V(x) depends on x only, so x and y separate: the 2D transmission probability must equal the 1D problem's:
  plane wave T(E) = [1 + V0^2 sinh^2(kappa a) / (4 E (V0 - E))]^-1, kappa = sqrt(2 (V0 - E))   (E > V0: sinh -> sin)
averaged over the packet's Gaussian |phi(k)|^2 (width 1/(2 sigma)).  --nx sets the grid (default 2048; the wall is 1.25 thick and
must be a whole number of cells, so nx must be a multiple of 512).
"""
import argparse

import cv2
import numpy as np
from scipy import fft as sfft

from .common import FH, FW, finish, room_background, video_writer

LX, LY = 160.0, 45.0                                # box (x: -80..80, y: -22.5..22.5)
K0, SIG, X0 = 2.0, 4.0, -28.0                        # packet momentum (E = K0^2/2 = 2), width, start position
V0, A = 2.5, 1.25                                    # wall height and thickness: kappa a = 1.25, plane-wave T ~ 0.20
TEND, NSAVE = 30.0, 600
FPS = 30


class Sim:
    def __init__(self, nx=2048, dt=0.01):
        assert nx % 512 == 0, "nx must be a multiple of 512 (wall thickness = whole cells)"
        self.nx, self.ny = nx, nx * 9 // 32           # 2048 x 576
        self.dt = dt
        self.dx, self.dy = LX / self.nx, LY / self.ny
        self.x = (np.arange(self.nx) - self.nx / 2) * self.dx
        self.y = (np.arange(self.ny) - self.ny / 2) * self.dy
        self.X, self.Y = np.meshgrid(self.x, self.y)
        self.KX, self.KY = np.meshgrid(2 * np.pi * sfft.fftfreq(self.nx, self.dx), 2 * np.pi * sfft.fftfreq(self.ny, self.dy))
        assert abs(A / self.dx - round(A / self.dx)) < 1e-9

    def potential(self, wall=True):
        X, dx = self.X, self.dx
        return np.where((X >= -A / 2 - dx / 4) & (X < A / 2 - dx / 4), V0, 0.0) if wall else np.zeros_like(X)

    def absorber(self):
        m = np.ones_like(self.X)
        for c, L in ((np.abs(self.X), LX / 2), (np.abs(self.Y), LY / 2)):
            w = 0.12 * L
            m *= np.where(c > L - w, np.cos(np.pi / 2 * (c - (L - w)) / w).clip(0) ** 0.125, 1.0)
        return m

    def packet(self):
        p = np.exp(-((self.X - X0) ** 2 + self.Y ** 2) / (4 * SIG ** 2) + 1j * K0 * self.X)
        return (p / np.sqrt((np.abs(p) ** 2).sum() * self.dx * self.dy)).astype(np.complex64)

    def bake(self, wall=True, absorb=True, nsave=NSAVE, keep=np.copy):
        """keep(psi) = what to store. Default the whole psi (checks); the film keeps only the visible part."""
        psi, V, dt = self.packet(), self.potential(wall), self.dt
        half = np.exp(-0.5j * dt * V).astype(np.complex64)
        kin = np.exp(-0.5j * dt * (self.KX ** 2 + self.KY ** 2)).astype(np.complex64)
        mask = self.absorber().astype(np.float32) if absorb else 1.0
        nstep = int(round(TEND / dt))
        every = nstep // nsave
        frames = []
        for n in range(nstep + 1):
            if n % every == 0:
                frames.append(keep(psi))
            psi = half * sfft.ifft2(kin * sfft.fft2(half * psi, workers=-1), workers=-1)
            psi *= mask
        return frames if keep is not np.copy else np.array(frames)


def t_plane(E):
    E = np.asarray(E, float)
    out = np.empty_like(E)
    lo, hi = E < V0, E > V0
    k = np.sqrt(2 * np.abs(V0 - E))
    out[lo] = 1 / (1 + V0 ** 2 * np.sinh(k[lo] * A) ** 2 / (4 * E[lo] * (V0 - E[lo])))
    out[hi] = 1 / (1 + V0 ** 2 * np.sin(k[hi] * A) ** 2 / (4 * E[hi] * (E[hi] - V0)))
    return out


def check(sim=None, verbose=True):
    """2D transmission vs the averaged 1D closed form, norm conservation, free spreading width."""
    p = print if verbose else (lambda *a: None)
    sim = sim or Sim()
    res = {"nx": sim.nx, "dt": sim.dt}
    k = np.linspace(K0 - 6 / (2 * SIG), K0 + 6 / (2 * SIG), 4001)
    w = np.exp(-(k - K0) ** 2 * 2 * SIG ** 2)
    t_theory = (w * t_plane(k ** 2 / 2)).sum() / w.sum()
    res["T_theory_packet"], res["T_theory_plane_wave"] = float(t_theory), float(t_plane([K0 ** 2 / 2])[0])
    p(f"closed form: plane wave T(E = {K0 ** 2 / 2:.2f}) = {res['T_theory_plane_wave']:.4f}, packet-averaged T = {t_theory:.4f}")
    f = sim.bake(absorb=False, nsave=60)             # no absorber: norm conservation and transmission (probability right of the wall)
    rho = np.abs(f) ** 2 * sim.dx * sim.dy
    norm = rho.sum((1, 2))
    tsim = rho[-1][:, sim.x > A / 2].sum() / norm[-1]
    res["norm_max_dev"], res["T_sim"], res["T_abs_err"] = float(np.abs(norm / norm[0] - 1).max()), float(tsim), float(abs(tsim - t_theory))
    p(f"2D run: max norm deviation {res['norm_max_dev']:.1e}, transmission {tsim:.4f} (abs. diff to closed form {res['T_abs_err']:.4f})")
    assert res["norm_max_dev"] < 1e-3, "norm not conserved"
    assert (sim.potential() > 0).sum(1)[0] == round(A / sim.dx), "wall cell count differs from thickness"
    assert res["T_abs_err"] < (0.01 if sim.nx >= 1024 else 0.015), "transmission differs from closed form"
    f0 = sim.bake(wall=False, absorb=False, nsave=60)   # free spreading: sigma(t) = sigma sqrt(1 + (t / (2 sigma^2))^2)
    py = (np.abs(f0[-1]) ** 2).sum(1)
    sy = np.sqrt((py * sim.y ** 2).sum() / py.sum())
    th = SIG * np.sqrt(1 + (TEND / (2 * SIG ** 2)) ** 2)
    res["spread_rel_err"] = float(abs(sy / th - 1))
    p(f"no wall, y width after {TEND:.0f}: {sy:.3f}, theory {th:.3f} (diff {res['spread_rel_err'] * 100:.2f}%)")
    assert res["spread_rel_err"] < 0.01, "free spreading differs from theory"
    return res


# ---- drawing ----
VIEW = (-46.0, 46.0)
ZOOM = 0.78                                           # end view width = 78% of the start (slow push toward the wall)
RHO0 = 1 / (2 * np.pi * SIG ** 2)
GLOW, CREST = 1.1, 0.6
EDGE, CORE = np.array([0.30, 0.55, 1.35], np.float32), np.array([1.0, 1.0, 1.0], np.float32)   # thin: blue -> dense: white
WALL_COL = np.array([1.7, 0.80, 0.32], np.float32)


class View:
    def __init__(self, sim, size=(FW, FH), hdri=None):
        self.sim, self.size = sim, size
        self.c0, self.c1 = np.searchsorted(sim.x, VIEW[0]) - 2, np.searchsorted(sim.x, VIEW[1]) + 2
        self.bg = 0.45 * room_background(size[0], size[1], hdri)

    def keep(self, psi):
        p = psi[:, self.c0:self.c1]
        return (np.abs(p) ** 2).astype(np.float16), (255 * (p.real / (np.abs(p) + 1e-6)) ** 2).astype(np.uint8)   # density, crest pattern

    def grid(self, u):
        s, (fw, fh) = self.sim, self.size
        sm = u * u * (3 - 2 * u)
        half = 0.5 * (VIEW[1] - VIEW[0]) * (1 - (1 - ZOOM) * sm)
        cx = -6.0 * (1 - sm)
        sx = 2 * half / fw
        vx = cx - half + (np.arange(fw) + .5) * sx
        vy = (fh / 2 - np.arange(fh) - .5) * sx
        gx, gy = (vx - s.x[self.c0]) / s.dx, (vy - s.y[0]) / s.dy
        return np.meshgrid(gx.astype(np.float32), gy.astype(np.float32)), vx, sx

    def render(self, fr, seed, u):
        (mx, my), vx, sx = self.grid(u)
        fh = self.size[1]
        rho, crest = fr
        d = cv2.remap(rho.astype(np.float32) / RHO0, mx, my, cv2.INTER_LINEAR, borderValue=0)
        c = cv2.remap(crest.astype(np.float32) / 255, mx, my, cv2.INTER_LINEAR, borderValue=0)
        em = d * (1 - CREST + CREST * c ** 8)                               # thin threads of light on every crest
        k = np.clip(d, 0, 1)[..., None] ** 0.6
        lin = self.bg + GLOW * em[..., None] * (EDGE * (1 - k) + CORE * k)
        wall = np.exp(-((np.abs(vx) - A / 2) / (0.5 * sx)) ** 2) + 0.15 * (np.abs(vx) < A / 2 + sx)
        fade = np.exp(-(((np.arange(fh) - fh / 2) * sx) / 24) ** 4)[:, None]
        lin += 0.9 * (wall[None, :] * fade)[..., None] * WALL_COL
        return finish(lin, seed, self.size)


def bake_view(sim, view, nsave=NSAVE):
    return sim.bake(keep=view.keep, nsave=nsave)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", nargs="?")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--still", metavar="T[,T2..]")
    ap.add_argument("--nx", type=int, default=2048)
    ap.add_argument("--width", type=int, default=FW)
    ap.add_argument("--hdri")
    a = ap.parse_args(argv)
    sim = Sim(a.nx)
    if a.check:
        check(sim)
        return
    if not a.out:
        ap.error("give OUT or --check")
    size = (a.width, a.width * 9 // 16)
    view = View(sim, size, a.hdri)
    frames = bake_view(sim, view)
    last = len(frames) - 1
    if a.still:
        for ts in a.still.split(","):
            n = min(int(float(ts) * FPS), last)
            out = a.out if "," not in a.still else a.out.replace(".png", f"_{ts}.png")
            cv2.imwrite(out, view.render(frames[n], n, n / last)[..., ::-1])
        return
    ff = video_writer(a.out, *size, FPS)
    for n, psi in enumerate(frames):
        ff.stdin.write(view.render(psi, n, n / last).tobytes())
    ff.stdin.close(); ff.wait()
    print("wrote", a.out)


if __name__ == "__main__":
    main()
