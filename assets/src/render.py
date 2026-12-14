"""Renders assets/hero.png from hero.html (numbers from analysis/results.json). Needs playwright + a black-hole still."""
import json
import pathlib
import sys

from playwright.sync_api import sync_playwright

HERE = pathlib.Path(__file__).parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
R = json.loads((ROOT / "analysis" / "results.json").read_text())

import cv2
from physics_in_motion import blackhole_film
cv2.imwrite(str(HERE / "_hero_bh.png"), blackhole_film.render_frame(6.0, (960, 540))[..., ::-1])

sci = lambda x: f"{x:.0e}".replace("e-0", "e-").replace("e+0", "e")
vals = dict(SHADOW=sci(R["lens"]["shadow_rel_err"]), LEAP=sci(R["orbit"]["leapfrog_max_dE"]),
            EULER=f"+{R['orbit']['euler_dE_per_orbit'][-1] * 100:.0f}%", SPF=f"{R['frames']['blackhole_film']:.1f}")
html = (HERE / "hero.html").read_text(encoding="utf-8")
for k, v in vals.items():
    html = html.replace(f"@@{k}@@", v)
tmp = HERE / "_hero_filled.html"
tmp.write_text(html, encoding="utf-8")
with sync_playwright() as p:
    b = p.chromium.launch()
    page = b.new_page(viewport={"width": 1280, "height": 640}, device_scale_factor=2)
    page.goto(tmp.as_uri()); page.wait_for_load_state("networkidle"); page.evaluate("document.fonts.ready")
    page.screenshot(path=str(HERE.parent / "hero.png"), clip={"x": 0, "y": 0, "width": 1280, "height": 640})
    b.close()
tmp.unlink()
(HERE / "_hero_bh.png").unlink()
print("wrote hero.png", vals)
