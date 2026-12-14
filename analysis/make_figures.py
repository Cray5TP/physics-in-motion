"""Draws the README figures from analysis/results.json (and a cheap re-bake of the orbit/pendulum data) into assets/."""
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from physics_in_motion import double_pendulum as dp, orbit_integrators as oi

R = json.loads((ROOT / "analysis" / "results.json").read_text())
OUT = ROOT / "assets"
BG, PANEL, LINE, TXT, DIM = "#0b0c0e", "#191919", "#2c2c2c", "#efefef", "#9c9c9c"
BLUE, ORANGE, GREEN, GOLD = "#338ced", "#e76624", "#00a888", "#d28e05"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": PANEL, "axes.edgecolor": LINE, "axes.labelcolor": DIM,
                     "xtick.color": DIM, "ytick.color": DIM, "text.color": TXT, "font.family": "DejaVu Sans",
                     "axes.grid": True, "axes.axisbelow": True, "grid.color": "#2a2a2a", "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, facecolor=BG)
    plt.close(fig)
    print("wrote", name)


# 1 headline: error of every check against its closed form (log scale)
rows = [  # (label, value, colour, kind)
    ("Black hole: shadow edge 3*sqrt(3) M", R["lens"]["shadow_rel_err"], BLUE),
    ("Black hole: weak bending, b = 50 M", R["lens"]["deflection_b50_rel_err"], BLUE),
    ("Orbit: leapfrog period vs Kepler", R["orbit"]["period_rel_err"], GREEN),
    ("Orbit: leapfrog max energy error", R["orbit"]["leapfrog_max_dE"], GREEN),
    ("Double pendulum: slow-mode period", R["pendulum"]["period_slow_rel_err"], ORANGE),
    ("Double pendulum: fast-mode period", R["pendulum"]["period_fast_rel_err"], ORANGE),
    ("Double pendulum: RK4 energy drift, 24 s", R["pendulum"]["energy_max_rel_drift"], ORANGE),
    ("Tunnelling: free-spreading width", R["tunneling"]["nx1024"]["spread_rel_err"], GOLD),
    ("Tunnelling: norm over 30 time units", R["tunneling"]["nx1024"]["norm_max_dev"], GOLD),
    ("Tunnelling: transmission T (abs. diff)", R["tunneling"]["nx1024"]["T_abs_err"], GOLD),
]
if "rigid_rotation_ratio" in R.get("gpe", {}):
    rows += [("Superfluid: spin-up to rigid rotation", abs(R["gpe"]["rigid_rotation_ratio"] - 1), "#9c9c9c"),
             ("Superfluid: Thomas-Fermi mu = g rho", abs(R["gpe"]["mu_vs_g_rho_core"]), "#9c9c9c")]
rows.sort(key=lambda r: r[1])
fig, ax = plt.subplots(figsize=(12.8, 5.6))
ax.barh(range(len(rows)), [max(r[1], 1e-12) for r in rows], color=[r[2] for r in rows], height=.62)
ax.set_xscale("log"); ax.set_xlim(1e-11, 1e-1)
ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.invert_yaxis()
for i, r in enumerate(rows):
    ax.text(r[1] * 1.5, i, f"{r[1]:.1e}", va="center", fontsize=9.5, color=TXT)
ax.set_xlabel("relative error against the closed-form value (log scale; transmission row is an absolute difference)")
ax.set_title("Every simulation, checked against the textbook (all values simulated)", loc="left", fontsize=12.5, color=TXT)
ax.grid(axis="y", visible=False)
fig.tight_layout()
save(fig, "results.png")

# 2 Euler vs leapfrog energy error over 6 orbits
b = oi.bake()
t = np.arange(len(b["de"])) / oi.STEPS_PER_ORBIT
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.plot(t, b["de"] * 100, color="#d64030", lw=1.8, label="Euler")
ax.plot(t, b["dl"] * 100, color="#2c62b2", lw=1.8, label="leapfrog")
ax.set_xlabel("orbits"); ax.set_ylabel("energy error dE/|E| (%)")
ax.set_title(f"Same step ({oi.STEPS_PER_ORBIT}/orbit), simulated", loc="left", fontsize=11.5, color=TXT)
ax.legend(frameon=False)
ax.annotate(f"Euler +{b['de'][-1] * 100:.0f}%", (t[-1], b["de"][-1] * 100), xytext=(-110, -8), textcoords="offset points", color="#d64030")
ax.annotate(f"leapfrog ±{np.abs(b['dl']).max() * 100:.4f}%", (t[-1], 0), xytext=(-150, 14), textcoords="offset points", color="#2c62b2")
fig.tight_layout(); save(fig, "energy.png")

# 3 convergence: final Euler error vs leapfrog max error as the step shrinks
spo = [1600, 6400, 25600]
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.loglog(spo, [R["orbit"][f"euler_final_dE_spo{s}"] for s in spo], "o-", color="#d64030", lw=1.8, label="Euler, error after 6 orbits (~ 1/N)")
ax.loglog(spo, [R["orbit"][f"leapfrog_max_dE_spo{s}"] for s in spo], "o-", color="#2c62b2", lw=1.8, label="leapfrog, max error (~ 1/N^2)")
ax.set_xlabel("steps per orbit N"); ax.set_ylabel("relative energy error")
ax.set_title("Euler error ~ 1/N, leapfrog ~ 1/N^2 (simulated)", loc="left", fontsize=11.5, color=TXT)
ax.legend(frameon=False, fontsize=9)
fig.tight_layout(); save(fig, "convergence.png")

# 4 pendulum: gap between the two end pendulums grows exponentially, then saturates
bp = dp.bake(dp.start_state())
tt = np.arange(len(bp)) * dp.DT * dp.SUB
d = np.hypot(bp[:, 0, -1] - bp[:, 0, 0], bp[:, 1, -1] - bp[:, 1, 0])
lam = R["pendulum"]["lyapunov_per_s"]
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.semilogy(tt, d, color=ORANGE, lw=1.6, label="gap between pendulum 1 and 200")
win = (d > 1e-5) & (d < 1e-2) & (np.cumsum(d > 1e-2) == 0)
ax.semilogy(tt[win], np.exp(np.polyval(np.polyfit(tt[win], np.log(d[win]), 1), tt[win])), "--", color=TXT, lw=1.2, label=f"fit: e^({lam:.2f} t)")
ax.set_xlabel("time (s)"); ax.set_ylabel("angular gap (rad)")
ax.set_title(f"Butterfly effect: x{np.exp(lam):.1f} per second (simulated)", loc="left", fontsize=11.5, color=TXT)
ax.legend(frameon=False, fontsize=9, loc="lower right")
fig.tight_layout(); save(fig, "pendulum.png")

# 5 seconds per 720p frame
F = R["frames"]
items = [("black hole (film look)", F["blackhole_film"], BLUE), ("double pendulum", F["double_pendulum"], ORANGE),
         ("tunnelling (nx 1024)", F["tunneling"], GOLD), ("orbits", F["orbit_integrators"], GREEN)]
if "full_grid_seconds_per_frame_720p_equiv" in R.get("lbm", {}):
    items.insert(1, ("wind tunnel 1280x320", R["lbm"]["full_grid_seconds_per_frame_720p_equiv"], "#9c9c9c"))
if "ms_per_step_n512" in R.get("gpe", {}):   # one film frame = T_END / (20 s * 30 fps) / DT = 233 steps (derived, not timed end to end)
    items.insert(0, ("superfluid n=512 (derived)", 233 * R["gpe"]["ms_per_step_n512"] / 1000, "#9c9c9c"))
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.barh(range(len(items)), [i[1] for i in items], color=[i[2] for i in items], height=.6)
ax.set_yticks(range(len(items)), [i[0] for i in items]); ax.invert_yaxis()
for i, it in enumerate(items):
    ax.text(it[1] + max(x[1] for x in items) * .02, i, f"{it[1]:.2f} s", va="center", fontsize=10)
ax.set_xlim(0, max(x[1] for x in items) * 1.25)
ax.set_xlabel("seconds per frame, CPU (best of 3)")
ax.set_title("Render cost", loc="left", fontsize=11.5, color=TXT)
ax.grid(axis="y", visible=False)
fig.tight_layout(); save(fig, "fps.png")
