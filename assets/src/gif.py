"""Renders animated HTML (a page that defines render(t)) to an optimized GIF via ffmpeg."""
import pathlib, shutil, subprocess, sys, tempfile
from playwright.sync_api import sync_playwright

HERE = pathlib.Path(__file__).parent
GIFS = {"terminal": (960, 600, 22.0)}
FPS = 15
FFMPEG = shutil.which("ffmpeg")

def make(name):
    w, h, dur = GIFS[name]
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as p:
        b = p.chromium.launch(); page = b.new_page(viewport={"width": w, "height": h}, device_scale_factor=1)
        page.goto((HERE / f"{name}.html").as_uri()); page.wait_for_load_state("networkidle"); page.evaluate("document.fonts.ready")
        for i in range(int(dur * FPS)):
            page.evaluate(f"render({i / FPS})")
            page.screenshot(path=f"{tmp}/f{i:04d}.png")
        b.close()
        out = HERE.parent / f"{name}.gif"
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{tmp}/f%04d.png",
                        "-vf", "split[a][b];[a]palettegen=max_colors=192:stats_mode=diff[p];[b][p]paletteuse=dither=sierra2_4a:diff_mode=rectangle",
                        "-loop", "0", str(out)], check=True)
        print("wrote", out, out.stat().st_size // 1024, "KB")

if __name__ == "__main__":
    for n in sys.argv[1:] or GIFS:
        make(n)
