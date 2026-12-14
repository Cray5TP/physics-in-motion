"""Runs the README demo commands for real and stores their output for assets/src/terminal.html (-> terminal.gif)."""
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
CMDS = [["-m", "physics_in_motion.orbit_integrators", "--check"], ["-m", "physics_in_motion.blackhole_lens", "--check"],
        ["-m", "pytest", "-q", "tests"]]
lines = []
for c in CMDS:
    r = subprocess.run([sys.executable, *c], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    out = (r.stdout + r.stderr).strip().replace("<", "&lt;")
    out = re.sub(r"(\d+ passed)", r"<span class='o'>\1</span>", out)
    lines.append(["cmd", "python " + " ".join(c)])
    lines.append(["out", out])
(ROOT / "assets" / "src" / "terminal_lines.js").write_text("const L=" + json.dumps(lines, indent=1) + ";\n", encoding="utf-8")
print("wrote terminal_lines.js")
