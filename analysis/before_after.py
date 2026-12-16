"""Builds assets/before-after.png: the last frame of the orbit film, Euler (left half) vs leapfrog (right half), same planet, same step.
Run: python analysis/before_after.py"""
import os
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from physics_in_motion import orbit_integrators as oi

KO = "--ko" in sys.argv   # python analysis/before_after.py --ko -> writes before-after.ko.png only
T = lambda en, ko: ko if KO else en
KO_FONT = "C:/Windows/Fonts/NotoSansKR-VF.ttf"   # any Korean TTF; pass its path in env KO_FONT to override


def _ko(size, path=None, bold=False):
    f = ImageFont.truetype(path or os.environ.get("KO_FONT", KO_FONT), size)
    try:  # 가변 글꼴은 기본이 Thin이라 굵기를 지정한다
        f.set_variation_by_name("Bold" if bold else "Medium" if size >= 24 else "Regular")
    except (OSError, AttributeError):
        pass  # 가변 글꼴이 아님
    return f


def compose(before, after, cap_b, cap_a, out, W=1600, pad=30):
    """Two labelled panels (Before / After) with a wrapped caption under each, dark background."""
    pw = (W - 3 * pad) // 2
    f = (lambda s: _ko(s)) if KO else (lambda s: ImageFont.load_default(s))
    def wrap(t, font):
        lines, cur = [], ""
        for w in t.split():
            if font.getlength((cur + " " + w).strip()) > pw: lines.append(cur); cur = w
            else: cur = (cur + " " + w).strip()
        return "\n".join(lines + [cur])
    ims = []
    for im in (before, after):
        im = im.convert("RGB"); ims.append(im.resize((pw, round(im.height * pw / im.width)), Image.Resampling.LANCZOS))
    ph = max(i.height for i in ims)
    caps = [wrap(c, f(22)) for c in (cap_b, cap_a)]
    ch = max(c.count("\n") + 1 for c in caps) * 30
    can = Image.new("RGB", (W, pad + 56 + ph + 18 + ch + pad), (28, 30, 34)); d = ImageDraw.Draw(can)
    for i, (im, label, cap) in enumerate(zip(ims, ("이전", "이후") if KO else ("Before", "After"), caps)):
        x = pad + i * (pw + pad)
        d.text((x, pad), label, font=f(34), fill=(240, 240, 240))
        can.paste(im, (x, pad + 56))
        d.multiline_text((x, pad + 56 + ph + 18), cap, font=f(22), fill=(175, 180, 190), spacing=6)
    can.save(out.with_suffix(".ko.png") if KO else out)


b = oi.bake()
frame = Image.fromarray(oi.render_frame(19.9, b=b))                   # end of the 20 s film, six orbits done
half, top = oi.FW // 2, 840                                            # keep the orbit panels, drop the shared energy graph
euler, leap = frame.crop((0, 0, half, top)), frame.crop((half, 0, oi.FW, top))
compose(euler, leap,
        T(f"Euler, the textbook update, after 6 orbits at 1600 steps per orbit: the orbit unwinds and the energy error has grown to +{b['de'][-1] * 100:.0f}%.",
          f"교과서식 오일러 갱신, 궤도당 1600 스텝으로 6바퀴 뒤: 궤도가 풀려 버리고 에너지 오차가 +{b['de'][-1] * 100:.0f}%까지 커졌어요."),
        T(f"Leapfrog, same planet and same step: the orbit stays on the true ellipse and the energy error stays at {abs(b['dl']).max():.0e}.",
          f"립프로그, 같은 행성과 같은 스텝: 궤도가 진짜 타원에 머물고 에너지 오차는 {abs(b['dl']).max():.0e}에 머물러요."),
        ROOT / "assets" / "before-after.png")
