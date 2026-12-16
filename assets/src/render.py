"""Renders assets/hero.png from hero.html (numbers from analysis/results.json). Needs playwright + a black-hole still.
   python assets/src/render.py --ko   -> assets/hero.ko.png (Korean text, same numbers)"""
import json
import pathlib
import sys

from playwright.sync_api import sync_playwright

HERE = pathlib.Path(__file__).parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import ko_util
KO = "--ko" in sys.argv
R = json.loads((ROOT / "analysis" / "results.json").read_text())

import cv2
from physics_in_motion import blackhole_film
cv2.imwrite(str(HERE / "_hero_bh.png"), blackhole_film.render_frame(6.0, (960, 540))[..., ::-1])

sci = lambda x: f"{x:.0e}".replace("e-0", "e-").replace("e+0", "e")
vals = dict(SHADOW=sci(R["lens"]["shadow_rel_err"]), LEAP=sci(R["orbit"]["leapfrog_max_dE"]),
            EULER=f"+{R['orbit']['euler_dE_per_orbit'][-1] * 100:.0f}%", SPF=f"{R['frames']['blackhole_film']:.1f}")
html = (HERE / "hero.html").read_text(encoding="utf-8")
if KO:
    html = ko_util.localize(html, [
        ("physics-in-motion · simulated, then compared with the textbook", "physics-in-motion · 시뮬레이션한 뒤 교과서 값과 비교"),
        ("Six physics films.<br><em>Every one checked.</em>", "물리 영상 여섯 편.<br><em>하나하나 검증했어요.</em>"),
        ("Black-hole lensing, a wind tunnel, a superfluid bucket, orbits, chaos and quantum tunnelling. Each has a", "블랙홀 렌즈 효과, 풍동, 초유체 양동이, 궤도, 혼돈, 양자 터널링. 모두"),
        ("</span> against a closed form, wrapped in pytest.", "</span>로 닫힌 꼴 값과 대조하고, pytest로 묶었어요."),
        ("class=\"mono\" style=\"color:var(--text-primary)\">--check", "class=\"mono\" style=\"color:var(--text-primary);white-space:nowrap\">--check"), ("black hole</span>", "블랙홀</span>"), ("orbits</span>", "궤도</span>"), ("double pendulum</span>", "이중진자</span>"),
        ("tunnelling</span>", "터널링</span>"), ("LBM tunnel</span>", "LBM 풍동</span>"), ("superfluid</span>", "초유체</span>"),
        ("shadow edge vs 3&radic;3 M", "그림자 가장자리 vs 3&radic;3 M"), ("@@SHADOW@@ off", "@@SHADOW@@ 차이"),
        ("leapfrog vs Euler energy error", "립프로그 vs 오일러 에너지 오차"),
        ("black hole frame, 720p, CPU", "블랙홀 프레임, 720p, CPU"), ("Reproduce: python", "재현: python")])
for k, v in vals.items():
    html = html.replace(f"@@{k}@@", v)
tmp = HERE / "_hero_filled.html"
out = HERE.parent / ("hero.ko.png" if KO else "hero.png")
tmp.write_text(html, encoding="utf-8")
with sync_playwright() as p:
    b = p.chromium.launch()
    page = b.new_page(viewport={"width": 1280, "height": 640}, device_scale_factor=2)
    page.goto(tmp.as_uri()); page.wait_for_load_state("networkidle"); page.evaluate("document.fonts.ready")
    page.screenshot(path=str(out), clip={"x": 0, "y": 0, "width": 1280, "height": 640})
    b.close()
tmp.unlink()
(HERE / "_hero_bh.png").unlink()
if KO:
    (HERE / ko_util.CSS).unlink()
print("wrote hero.png", vals)
