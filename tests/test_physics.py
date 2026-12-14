"""Every simulation's --check (closed-form comparison) wrapped in pytest, plus small render smoke tests. Offline; torch tests skip without torch."""
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from physics_in_motion import blackhole_film, blackhole_lens, common, double_pendulum, orbit_integrators, tunneling


def test_blackhole_lens_check():
    r = blackhole_lens.check(verbose=False)
    assert r["shadow_rel_err"] < 1e-3 and r["deflection_b50_rel_err"] < 1e-4 and r["flat_line_err"] < 1e-4


def test_blackhole_stmap_export(tmp_path):
    out = str(tmp_path / "st.png")
    blackhole_lens.export_stmap(0.0, out, 96, 54)        # t = 0: no mass yet, the map is the identity lens
    import cv2
    img = cv2.imread(out, cv2.IMREAD_UNCHANGED)
    assert img.dtype == np.uint16 and img.shape == (54, 96, 3)
    assert img[..., 0].min() > 0                         # blue channel (cv2 order) = "sees sky" = 1 everywhere with M = 0
    assert (tmp_path / "st.json").exists()


def test_blackhole_film_frame_is_deterministic():
    a = blackhole_film.render_frame(3.0, (160, 90), ss=1.0)
    b = blackhole_film.render_frame(3.0, (160, 90), ss=1.0)
    assert a.shape == (90, 160, 3) and a.dtype == np.uint8 and np.array_equal(a, b)
    assert a.mean() > 5                                  # not a black frame


def test_film_missing_hdri_message():
    with pytest.raises(SystemExit, match="cannot read HDRI"):
        common.load_hdri("does-not-exist.hdr")


def test_orbit_euler_vs_leapfrog():
    r = orbit_integrators.check(verbose=False)
    assert r["leapfrog_max_dE"] < 1e-3                   # measured ~4e-5
    assert r["euler_dE_per_orbit"][-1] > 0.3             # Euler gains > 30% energy in 6 orbits


def test_orbit_frame():
    b = orbit_integrators.bake()
    f = orbit_integrators.render_frame(10.0, (320, 180), b, ss=1)
    assert f.shape == (180, 320, 3)


def test_double_pendulum_check():
    r = double_pendulum.check(verbose=False, n=40, dur=12.0, mode_dur=10.0)
    assert r["period_slow_rel_err"] < 1e-4 and r["period_fast_rel_err"] < 1e-3
    assert r["energy_max_rel_drift"] < 1e-6 and r["lyapunov_per_s"] > 0.5


def test_double_pendulum_frame():
    b = double_pendulum.bake(double_pendulum.start_state(20), dur=2.0)
    double_pendulum.init(b, (160, 90))
    f = double_pendulum.render_frame(1.0)
    assert f.shape == (90, 160, 3)


def test_tunneling_check_coarse_grid():
    r = tunneling.check(tunneling.Sim(512, 0.02), verbose=False)
    assert r["T_abs_err"] < 0.015 and r["norm_max_dev"] < 1e-3 and r["spread_rel_err"] < 0.01


def test_tunneling_frame():
    sim = tunneling.Sim(512, 0.05)
    view = tunneling.View(sim, (160, 90))
    frames = tunneling.bake_view(sim, view, nsave=10)
    assert view.render(frames[5], 5, 0.5).shape == (90, 160, 3)


def test_lbm_strouhal():
    pytest.importorskip("torch", reason="lbm_tunnel needs PyTorch (pip install torch)")
    from physics_in_motion import lbm_tunnel
    r = lbm_tunnel.check(6, verbose=False)
    assert 0.15 < r["strouhal"] < 0.21


def test_gpe_bucket_fast_checks():
    pytest.importorskip("torch", reason="gpe_bucket needs PyTorch (pip install torch)")
    from physics_in_motion import gpe_bucket
    r = gpe_bucket.check_fast(128, verbose=False)
    assert abs(r["rigid_rotation_ratio"] - 1) < 0.01 and r["imprinted_winding_sum"] == 1


def test_gpe_short_run_with_bumps_and_noise():
    pytest.importorskip("torch", reason="gpe_bucket needs PyTorch (pip install torch)")
    from physics_in_motion import gpe_bucket
    b = gpe_bucket.Bucket(96, dt=0.004, pr=66)
    got = []
    b.run([0.5], lambda t, fl, psi, th: got.append(b.frame(fl, psi, th, (320, 180))))
    assert got[0].shape == (180, 320, 3)
