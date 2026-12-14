"""Runs every --check and times the frame renders; writes analysis/results.json (merged, so sections can be re-run alone).

    python analysis/run_checks.py                 # everything (~8 min on a CPU, torch sections skipped without torch)
    python analysis/run_checks.py orbit pendulum  # only some sections
Sections: lens orbit pendulum tunneling frames lbm gpe lattice
"""
import json
import pathlib
import platform
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import numpy as np

OUT = pathlib.Path(__file__).with_name("results.json")
SIZE = (1280, 720)


def timed(fn, *a, **k):
    t = time.perf_counter()
    r = fn(*a, **k)
    return r, time.perf_counter() - t


def best_of(fn, n=3):
    ts = []
    for _ in range(n):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return min(ts)


def sec_lens():
    from physics_in_motion import blackhole_lens as m
    r, s = timed(m.check, verbose=False)
    return {**r, "seconds": s}


def sec_orbit():
    from physics_in_motion import orbit_integrators as m
    r, s = timed(m.check, verbose=False)
    r["seconds"] = s
    # same dt, same orbit: Euler vs leapfrog over 6 orbits, plus how a smaller Euler step compares (cost vs accuracy)
    for spo in (1600, 6400, 25600):
        b = m.bake(orbits=6, spo=spo)
        r[f"euler_final_dE_spo{spo}"] = float(b["de"][-1])
        r[f"leapfrog_max_dE_spo{spo}"] = float(np.abs(b["dl"]).max())
    return r


def sec_pendulum():
    from physics_in_motion import double_pendulum as m
    r, s = timed(m.check, verbose=False)
    r["seconds"] = s
    return r


def sec_tunneling():
    from physics_in_motion import tunneling as m
    out = {}
    for nx, dt in ((512, 0.02), (1024, 0.01)):
        r, s = timed(m.check, m.Sim(nx, dt), verbose=False)
        out[f"nx{nx}"] = {**r, "seconds": s}
    return out


def sec_frames():
    """Seconds per 1280x720 frame, single process, best of 3 (bake/setup excluded)."""
    from physics_in_motion import blackhole_film, blackhole_lens, double_pendulum, orbit_integrators, tunneling
    out = {"size": SIZE}
    blackhole_film.render_frame(6.0, SIZE)
    out["blackhole_film"] = best_of(lambda: blackhole_film.render_frame(6.0, SIZE))
    blackhole_lens.render_frame(15.0, SIZE)
    out["blackhole_lens_full_mass"] = best_of(lambda: blackhole_lens.render_frame(15.0, SIZE))
    out["blackhole_lens_ramp_frame_with_table_bake"] = best_of(lambda: blackhole_lens.render_frame(4.0, SIZE), 2)
    b = orbit_integrators.bake()
    out["orbit_integrators"] = best_of(lambda: orbit_integrators.render_frame(10.0, SIZE, b))
    pb, ps = timed(double_pendulum.bake, double_pendulum.start_state())
    double_pendulum.init(pb, SIZE)
    out["double_pendulum"] = best_of(lambda: double_pendulum.render_frame(9.0))
    out["double_pendulum_bake_seconds"] = ps
    sim = tunneling.Sim(1024, 0.01)
    view = tunneling.View(sim, SIZE)
    frames, ts = timed(tunneling.bake_view, sim, view)
    out["tunneling_bake_600_frames_seconds_nx1024"] = ts
    out["tunneling"] = best_of(lambda: view.render(frames[350], 350, 0.58))
    return out


def sec_lbm():
    try:
        import torch  # noqa: F401
    except ImportError:
        return {"skipped": "no torch"}
    from physics_in_motion import lbm_tunnel as m
    r, s = timed(m.check, 12, verbose=False)
    out = {**r, "seconds": s}
    tun = m.Tunnel(20)                                   # full 1280 x 320 grid, two cases, 25 steps per frame
    cases = tun.run_cases([0.0, m.ALPHA], 200)
    out["full_grid_seconds_per_frame_720p_equiv"] = best_of(lambda: m.render_frame(tun, cases, 0))
    out["full_grid"] = [tun.nx, tun.ny]
    return out


def sec_gpe():
    try:
        import torch  # noqa: F401
    except ImportError:
        return {"skipped": "no torch"}
    from physics_in_motion import gpe_bucket as m
    r, s = timed(m.check_fast, 192, verbose=False)
    out = {**r, "seconds": s}
    for n in (256, 512):
        b = m.Bucket(n, dt=0.004 if n == 256 else 0.001)
        psi = b.init_psi()
        t = time.perf_counter()
        for _ in range(50):
            psi = b.step(psi, 0.3)
        out[f"ms_per_step_n{n}"] = (time.perf_counter() - t) / 50 * 1000
    return out


def sec_lattice():
    try:
        import torch  # noqa: F401
    except ImportError:
        return {"skipped": "no torch"}
    from physics_in_motion import gpe_bucket as m
    b = m.Bucket(256, dt=0.004)
    t = time.perf_counter()
    psi, fl = b.run([m.T_END], lambda *x: None)
    res = m.check_lattice(b, psi, fl, verbose=False)
    return {**res, "n": 256, "dt": 0.004, "t_end": m.T_END, "seconds": time.perf_counter() - t, "device": b.dev}


SECTIONS = dict(lens=sec_lens, orbit=sec_orbit, pendulum=sec_pendulum, tunneling=sec_tunneling, frames=sec_frames,
                lbm=sec_lbm, gpe=sec_gpe, lattice=sec_lattice)

if __name__ == "__main__":
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for name in sys.argv[1:] or SECTIONS:
        print("==", name, flush=True)
        res[name] = SECTIONS[name]()
        print(json.dumps(res[name])[:400], flush=True)
        try:
            import torch
            tv = torch.__version__
        except ImportError:
            tv = None
        res["machine"] = {"cpu": platform.processor(), "python": platform.python_version(), "numpy": np.__version__, "torch": tv,
                          "os": platform.platform(), "date": time.strftime("%Y-%m-%d")}
        OUT.write_text(json.dumps(res, indent=1))
