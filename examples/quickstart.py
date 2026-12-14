"""Writes one still from each film simulation to out/ (about a minute on CPU). Run from the repo root: python examples/quickstart.py"""
import pathlib
import sys

import cv2

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from physics_in_motion import blackhole_film, double_pendulum, orbit_integrators, tunneling

out = pathlib.Path("out")
out.mkdir(exist_ok=True)
size = (960, 540)
save = lambda name, img: cv2.imwrite(str(out / name), img[..., ::-1])

save("blackhole.png", blackhole_film.render_frame(6.0, size))
save("orbits.png", orbit_integrators.render_frame(19.9, size))
b = double_pendulum.bake(double_pendulum.start_state(), dur=10.0)
double_pendulum.init(b, size)
save("pendulum.png", double_pendulum.render_frame(9.0))
sim = tunneling.Sim(512, 0.02)
view = tunneling.View(sim, size)
frames = tunneling.bake_view(sim, view, nsave=100)
save("tunneling.png", view.render(frames[70], 70, 0.7))
print("wrote", *sorted(p.name for p in out.glob("*.png")))
