"""Korean twins of the README HTML images: applies (English, Korean) text pairs to a page and swaps the font to Pretendard.
Used by render.py when run with --ko; the English page and numbers stay the single source."""
import pathlib
import re

HERE = pathlib.Path(__file__).parent
PRETENDARD = "https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/variable/pretendardvariable-dynamic-subset.min.css"
CSS = "_common.ko.css"


def fonts(text):
    text = text.replace("'Inter'", "Pretendard,'Inter'")
    text = re.sub(r"(?<![\w',])Inter(?=[;,}\s])", "Pretendard,Inter", text)
    return text.replace("'JetBrains Mono'", "'JetBrains Mono',Pretendard")


def write_css():
    css = (HERE / "common.css").read_text(encoding="utf-8")
    (HERE / CSS).write_text(f"@import url('{PRETENDARD}');\n" + fonts(css) + "\nbody{word-break:keep-all}\nh1,h2{letter-spacing:-.01em!important}\n", encoding="utf-8")


def localize(html, pairs):
    """pairs = [(english, korean)]; every English snippet must be on the page (so a typo cannot slip through silently)."""
    for en, ko in pairs:
        assert en in html, f"missing on page: {en[:60]!r}"
        html = html.replace(en, ko)
    write_css()
    return fonts(html).replace('href="common.css"', f'href="{CSS}"')
