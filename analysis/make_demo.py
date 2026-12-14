"""Builds assets/demo.gif: four of the films side by side (black hole, Euler vs leapfrog, double pendulum, tunnelling), all simulated."""
import pathlib
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from physics_in_motion import blackhole_film, double_pendulum as dp, orbit_integrators as oi, tunneling as tn

TILE, NF, FPS = (480, 270), 36, 12
label = lambda img, text: cv2.putText(np.array(img), text, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)

b_orb = oi.bake()
b_dp = dp.bake(dp.start_state(), dur=14.0)
dp.init(b_dp, TILE)
sim = tn.Sim(1024, 0.01)
view = tn.View(sim, TILE)
frames = tn.bake_view(sim, view)
last = len(frames) - 1
with tempfile.TemporaryDirectory() as tmp:
    for i in range(NF):
        u = i / (NF - 1)
        tiles = [label(blackhole_film.render_frame(2 + 8 * u, TILE, ss=1.0), "black hole, simulated"),
                 label(oi.render_frame(u * 19.9, TILE, b_orb, ss=1), "Euler (red) vs leapfrog (blue), simulated"),
                 label(dp.render_frame(3 + 8 * u), "double pendulum x200, simulated"),
                 label(view.render(frames[int(u * last)], i, u), "quantum tunnelling, simulated")]
        sheet = np.concatenate([np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:], 1)], 0)
        cv2.imwrite(f"{tmp}/f{i:04d}.png", sheet[..., ::-1])
    out = ROOT / "assets" / "demo.gif"
    subprocess.run([shutil.which("ffmpeg"), "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{tmp}/f%04d.png", "-vf",
                    "scale=720:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
                    "-loop", "0", str(out)], check=True)
    cv2.imwrite(str(ROOT / "assets" / "_demo_last.png"), sheet[..., ::-1])
print("wrote", out, out.stat().st_size // 1024, "KB")
