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
KO = "--ko" in sys.argv                      # python analysis/make_figures.py --ko -> writes *.ko.png only
T = (lambda en, ko: ko) if KO else (lambda en, ko: en)
BG, PANEL, LINE, TXT, DIM = "#0b0c0e", "#191919", "#2c2c2c", "#efefef", "#9c9c9c"
BLUE, ORANGE, GREEN, GOLD = "#338ced", "#e76624", "#00a888", "#d28e05"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": PANEL, "axes.edgecolor": LINE, "axes.labelcolor": DIM,
                     "xtick.color": DIM, "ytick.color": DIM, "text.color": TXT, "font.family": ["Noto Sans KR", "Malgun Gothic", "DejaVu Sans"] if KO else "DejaVu Sans",
                     "axes.grid": True, "axes.axisbelow": True, "grid.color": "#2a2a2a", "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    name = name.replace(".png", ".ko.png") if KO else name
    fig.savefig(OUT / name, dpi=150, facecolor=BG)
    plt.close(fig)
    print("wrote", name)


# 1 headline: error of every check against its closed form (log scale)
rows = [  # (label, value, colour, kind)
    (T("Black hole: shadow edge 3*sqrt(3) M", "블랙홀: 그림자 가장자리 3√3 M"), R["lens"]["shadow_rel_err"], BLUE),
    (T("Black hole: weak bending, b = 50 M", "블랙홀: 약한 휘어짐, b = 50 M"), R["lens"]["deflection_b50_rel_err"], BLUE),
    (T("Orbit: leapfrog period vs Kepler", "궤도: 립프로그 주기 vs 케플러"), R["orbit"]["period_rel_err"], GREEN),
    (T("Orbit: leapfrog max energy error", "궤도: 립프로그 최대 에너지 오차"), R["orbit"]["leapfrog_max_dE"], GREEN),
    (T("Double pendulum: slow-mode period", "이중진자: 느린 모드 주기"), R["pendulum"]["period_slow_rel_err"], ORANGE),
    (T("Double pendulum: fast-mode period", "이중진자: 빠른 모드 주기"), R["pendulum"]["period_fast_rel_err"], ORANGE),
    (T("Double pendulum: RK4 energy drift, 24 s", "이중진자: RK4 에너지 표류, 24초"), R["pendulum"]["energy_max_rel_drift"], ORANGE),
    (T("Tunnelling: free-spreading width", "터널링: 자유 퍼짐 폭"), R["tunneling"]["nx1024"]["spread_rel_err"], GOLD),
    (T("Tunnelling: norm over 30 time units", "터널링: 30 시간 단위 동안의 규격화"), R["tunneling"]["nx1024"]["norm_max_dev"], GOLD),
    (T("Tunnelling: transmission T (abs. diff)", "터널링: 투과율 T (절대 차이)"), R["tunneling"]["nx1024"]["T_abs_err"], GOLD),
]
if "rigid_rotation_ratio" in R.get("gpe", {}):
    rows += [(T("Superfluid: spin-up to rigid rotation", "초유체: 강체 회전으로 가속"), abs(R["gpe"]["rigid_rotation_ratio"] - 1), "#9c9c9c"),
             (T("Superfluid: Thomas-Fermi mu = g rho", "초유체: 토머스-페르미 μ = gρ"), abs(R["gpe"]["mu_vs_g_rho_core"]), "#9c9c9c")]
rows.sort(key=lambda r: r[1])
fig, ax = plt.subplots(figsize=(12.8, 5.6))
ax.barh(range(len(rows)), [max(r[1], 1e-12) for r in rows], color=[r[2] for r in rows], height=.62)
ax.set_xscale("log"); ax.set_xlim(1e-11, 1e-1)
ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.invert_yaxis()
for i, r in enumerate(rows):
    ax.text(r[1] * 1.5, i, f"{r[1]:.1e}", va="center", fontsize=9.5, color=TXT)
ax.set_xlabel(T("relative error against the closed-form value (log scale; transmission row is an absolute difference)", "닫힌 꼴 값에 대한 상대 오차 (로그 눈금, 투과율 줄은 절대 차이)"))
ax.set_title(T("Every simulation, checked against the textbook (all values simulated)", "모든 시뮬레이션을 교과서 값과 대조 (모두 시뮬레이션 값)"), loc="left", fontsize=12.5, color=TXT)
ax.grid(axis="y", visible=False)
fig.tight_layout()
save(fig, "results.png")

# 2 Euler vs leapfrog energy error over 6 orbits
b = oi.bake()
t = np.arange(len(b["de"])) / oi.STEPS_PER_ORBIT
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.plot(t, b["de"] * 100, color="#d64030", lw=1.8, label=T("Euler", "오일러"))
ax.plot(t, b["dl"] * 100, color="#2c62b2", lw=1.8, label=T("leapfrog", "립프로그"))
ax.set_xlabel(T(T("orbits", "궤도"), "공전 횟수")); ax.set_ylabel(T("energy error dE/|E| (%)", "에너지 오차 dE/|E| (%)"))
ax.set_title(T(f"Same step ({oi.STEPS_PER_ORBIT}/orbit), simulated", f"같은 스텝 (궤도당 {oi.STEPS_PER_ORBIT}), 시뮬레이션"), loc="left", fontsize=11.5, color=TXT)
ax.legend(frameon=False)
ax.annotate(T(f"Euler +{b['de'][-1] * 100:.0f}%", f"오일러 +{b['de'][-1] * 100:.0f}%"), (t[-1], b["de"][-1] * 100), xytext=(-110, -8), textcoords="offset points", color="#d64030")
ax.annotate(T(f"leapfrog ±{np.abs(b['dl']).max() * 100:.4f}%", f"립프로그 ±{np.abs(b['dl']).max() * 100:.4f}%"), (t[-1], 0), xytext=(-150, 14), textcoords="offset points", color="#2c62b2")
fig.tight_layout(); save(fig, "energy.png")

# 3 convergence: final Euler error vs leapfrog max error as the step shrinks
spo = [1600, 6400, 25600]
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.loglog(spo, [R["orbit"][f"euler_final_dE_spo{s}"] for s in spo], "o-", color="#d64030", lw=1.8, label=T("Euler, error after 6 orbits (~ 1/N)", "오일러, 6바퀴 뒤 오차 (~ 1/N)"))
ax.loglog(spo, [R["orbit"][f"leapfrog_max_dE_spo{s}"] for s in spo], "o-", color="#2c62b2", lw=1.8, label=T("leapfrog, max error (~ 1/N^2)", "립프로그, 최대 오차 (~ 1/N^2)"))
ax.set_xlabel(T("steps per orbit N", "궤도당 스텝 수 N")); ax.set_ylabel(T("relative energy error", "상대 에너지 오차"))
ax.set_title(T("Euler error ~ 1/N, leapfrog ~ 1/N^2 (simulated)", "오일러 오차 ~ 1/N, 립프로그 ~ 1/N^2 (시뮬레이션)"), loc="left", fontsize=11.5, color=TXT)
ax.legend(frameon=False, fontsize=9)
fig.tight_layout(); save(fig, "convergence.png")

# 4 pendulum: gap between the two end pendulums grows exponentially, then saturates
bp = dp.bake(dp.start_state())
tt = np.arange(len(bp)) * dp.DT * dp.SUB
d = np.hypot(bp[:, 0, -1] - bp[:, 0, 0], bp[:, 1, -1] - bp[:, 1, 0])
lam = R["pendulum"]["lyapunov_per_s"]
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.semilogy(tt, d, color=ORANGE, lw=1.6, label=T("gap between pendulum 1 and 200", "1번과 200번 진자 사이 간격"))
win = (d > 1e-5) & (d < 1e-2) & (np.cumsum(d > 1e-2) == 0)
ax.semilogy(tt[win], np.exp(np.polyval(np.polyfit(tt[win], np.log(d[win]), 1), tt[win])), "--", color=TXT, lw=1.2, label=T(f"fit: e^({lam:.2f} t)", f"맞춤: e^({lam:.2f} t)"))
ax.set_xlabel(T("time (s)", "시간 (s)")); ax.set_ylabel(T("angular gap (rad)", "각도 차이 (rad)"))
ax.set_title(T(f"Butterfly effect: x{np.exp(lam):.1f} per second (simulated)", f"나비 효과: 초당 x{np.exp(lam):.1f} (시뮬레이션)"), loc="left", fontsize=11.5, color=TXT)
ax.legend(frameon=False, fontsize=9, loc="lower right")
fig.tight_layout(); save(fig, "pendulum.png")

# 5 seconds per 720p frame
F = R["frames"]
items = [(T("black hole (film look)", "블랙홀 (영화 느낌)"), F["blackhole_film"], BLUE), (T("double pendulum", "이중진자"), F["double_pendulum"], ORANGE),
         (T("tunnelling (nx 1024)", "터널링 (nx 1024)"), F["tunneling"], GOLD), (T("orbits", "궤도"), F["orbit_integrators"], GREEN)]
if "full_grid_seconds_per_frame_720p_equiv" in R.get("lbm", {}):
    items.insert(1, (T("wind tunnel 1280x320", "풍동 1280x320"), R["lbm"]["full_grid_seconds_per_frame_720p_equiv"], "#9c9c9c"))
if "ms_per_step_n512" in R.get("gpe", {}):   # one film frame = T_END / (20 s * 30 fps) / DT = 233 steps (derived, not timed end to end)
    items.insert(0, (T("superfluid n=512 (derived)", "초유체 n=512 (계산값)"), 233 * R["gpe"]["ms_per_step_n512"] / 1000, "#9c9c9c"))
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.barh(range(len(items)), [i[1] for i in items], color=[i[2] for i in items], height=.6)
ax.set_yticks(range(len(items)), [i[0] for i in items]); ax.invert_yaxis()
for i, it in enumerate(items):
    ax.text(it[1] + max(x[1] for x in items) * .02, i, f"{it[1]:.2f} s", va="center", fontsize=10)
ax.set_xlim(0, max(x[1] for x in items) * 1.25)
ax.set_xlabel(T("seconds per frame, CPU (best of 3)", "프레임당 초, CPU (3회 중 최고)"))
ax.set_title(T("Render cost", "렌더 비용"), loc="left", fontsize=11.5, color=TXT)
ax.grid(axis="y", visible=False)
fig.tight_layout(); save(fig, "fps.png")
