<p align="center"><img src="assets/hero.png" alt="Six physics films, every one checked. Black hole shadow edge 2e-6 off the textbook value, measured." width="100%"></p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-191919?style=flat-square" alt="MIT"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-338ced?style=flat-square" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/tests-13_passing-00a888?style=flat-square" alt="13 tests passing">
  <img src="https://img.shields.io/badge/measured-2e--6_shadow_edge_error-e76624?style=flat-square" alt="measured 2e-6 shadow edge error">
</p>

<h1 align="center">🌑 A black hole's shadow lands 2e-6 from the textbook 3√3 M,<br>and five more simulations check out too.</h1>

<h3 align="center">Black-hole lensing, orbits, a double pendulum, quantum tunnelling, a lattice-Boltzmann wind tunnel and a superfluid bucket: NumPy and PyTorch code that renders short films.<br>Each one has a <code>--check</code> against a closed-form value, and every check is wrapped in pytest. All numbers below are simulated and measured on one CPU.</h3>

<br>

<table align="center"><tr>
<td align="center" width="33%"><h2>🌑 2e-6</h2><b>shadow edge vs 3√3 M</b><br><sub>b<sub>c</sub> = 5.19616 against 5.19615, from RK4 light paths</sub></td>
<td align="center" width="33%"><h2>🪐 +37% vs 4e-5</h2><b>energy error after 6 orbits</b><br><sub>Euler vs leapfrog, same step (1600 per orbit)</sub></td>
<td align="center" width="33%"><h2>⏱️ 2.4 s</h2><b>per 1280x720 black-hole frame</b><br><sub>one CPU process, no GPU</sub></td>
</tr></table>

<p align="center"><a href="#-install">🚀 Install</a> · <a href="#-results">📊 Results</a> · <a href="#%EF%B8%8F-how-it-works">⚙️ How it works</a> · <a href="#%EF%B8%8F-limits">⚠️ Limits</a> · <a href="README.ko.md">🇰🇷 한국어</a></p>

<p align="center"><img src="assets/results.png" alt="Relative error of every check against its closed form, log scale" width="100%"></p>

<p align="center"><img src="assets/demo.gif" alt="Four of the films: black hole, Euler vs leapfrog orbits, 200 double pendulums, a wave packet hitting a wall; all simulated" width="70%"></p>

## 🙋 New here?

Physics videos can look beautiful and still be wrong: a planet that slowly gains speed because of a rounding habit, light that bends slightly too much around a black hole. `physics-in-motion` makes six short simulated films (a black hole bending light, planets in orbit, a double pendulum, a quantum particle passing through a wall, air flowing around a cylinder, and a spinning bucket of superfluid) and proves each one against a known textbook answer, so the pictures are not just pretty. It is for students, teachers and science video makers who want simulations they can trust and reproduce. The headline "2e-6" means the black hole's shadow size comes out within two millionths of the value you can calculate by hand (3√3 M). A smaller number means closer to the textbook answer.

### 📖 Words used here

- **Simulation / bake**: the computer calculates how things move step by step; "baking" means doing the whole calculation first and saving it, then drawing the pictures from it.
- **Closed-form value / reference**: an exact answer from a formula, used as the "right answer" to compare with the simulation.
- **`--check`**: a command option that runs the comparison with the right answer and prints the error.
- **Relative error / 2e-6**: how far off the result is, as a fraction of the right answer. 2e-6 means 0.000002, or 0.0002%.
- **Black hole shadow / photon sphere / `3√3 M`**: the dark circle you see where light cannot escape; its size is known exactly as 3√3 times the black hole's mass M (in natural units).
- **Schwarzschild / ray bending / impact parameter (b)**: the simplest black hole, how it bends light rays, and how far off-centre a ray passes.
- **RK4 (Runge-Kutta)**: a very accurate step-by-step method to calculate motion.
- **Euler / leapfrog (integrator)**: two step-by-step methods. Euler is simple but slowly adds energy; leapfrog is just as cheap and keeps energy steady. This is the "before and after" picture.
- **Kepler orbit / perihelion / energy error**: the elliptical path of a planet; the closest point to the sun; how much the total energy drifts, which should stay at zero.
- **Double pendulum / butterfly effect / mode**: two pendulums joined end to end; tiny differences growing into big ones; a basic way the system swings.
- **Quantum tunnelling / wave packet / Schrödinger equation**: a quantum particle can pass through a thin barrier; the particle is drawn as a small wave; the equation that describes it.
- **FFT / split-step / absorber**: a fast maths tool used to advance the wave; the method of alternating two steps; a soft edge that swallows waves so they do not bounce back.
- **Lattice Boltzmann (LBM, D2Q9, BGK) / Kármán street / Strouhal number / Reynolds number (Re)**: a way of simulating air or water flow on a grid; the pattern of swirls behind a cylinder; a number for how fast they shed; a number for how smooth or turbulent the flow is.
- **Superfluid / Gross-Pitaevskii / vortex / circulation / Thomas-Fermi**: a fluid with no friction; the equation for it; a tiny whirlpool; how much it spins around a loop; a known form of its stable state.
- **Newton's bucket**: the old thought experiment of water in a spinning bucket.
- **Bloom / ACES tone map / film grain / HDRI / equirectangular**: glow around bright spots, a movie-style way of mapping brightness to a screen, fake film noise, a 360-degree photo used as a background, and the flat layout of such a photo.
- **NumPy / PyTorch / CPU / GPU / process**: Python libraries for numbers and for machine learning; the normal processor and the graphics processor; one running program.
- **ffmpeg / mp4**: a free tool that writes video files, and the common video format.
- **pytest**: a tool that runs the automatic checks.

## Before → After

<p align="center"><img src="assets/before-after.png" alt="Before and after" width="100%"></p>

Left: Euler after 6 orbits, the orbit has unwound and the energy error is +37%. Right: leapfrog with the same planet and the same time step, still on the true ellipse with an energy error of 4e-5. Both come from `physics_in_motion.orbit_integrators`; made with `python analysis/before_after.py`.

## 🤔 Why

Pretty physics demos are easy to get wrong without noticing: a light path that bends slightly too much, an integrator that quietly gains energy, a wave packet that leaks probability. Here every film is backed by a number you can reproduce. Each module bakes the physics first (fixed step, fixed seed), compares it with a known answer, and only then draws frames, so the same input gives the same film.

| Module | What it shows | Checked against | Torch |
|---|---|---|:-:|
| `blackhole_lens.py` | Schwarzschild ray bending, accretion disk, `--stmap` UV export | shadow edge 3√3 M, photon-sphere approach, weak-field bending series, flat-space limit | no |
| `blackhole_film.py` | same light-path table, film look, optional `--hdri` sky | (shares the lens table) | no |
| `orbit_integrators.py` | Euler vs leapfrog on one Kepler orbit | Kepler period, energy and angular momentum | no |
| `double_pendulum.py` | 200 pendulums, 1e-8 rad apart, split into a rainbow | normal-mode periods, energy, dt convergence | no |
| `tunneling.py` | wave packet vs a thin barrier (split-step FFT) | 1D transmission formula, norm, free spreading | no |
| `lbm_tunnel.py` | D2Q9 wind tunnel: Karman street vs a spinning cylinder | Strouhal number | optional |
| `gpe_bucket.py` | Newton's bucket: ordinary fluid vs superfluid vortices | rigid rotation, Thomas-Fermi state, quantised circulation, Feynman rule | optional |

Shared helpers (noise, bloom + ACES tone map, equirect sampling, ffmpeg pipe, torch guard) live in `common.py`.

## 🚀 Install

<p align="center"><img src="assets/terminal.gif" alt="orbit and black-hole checks printing their errors, then pytest passing" width="88%"></p>

```sh
git clone https://github.com/Cray5TP/physics-in-motion
cd physics-in-motion
pip install -r requirements.txt      # numpy, scipy, opencv-python, pillow  (ffmpeg on PATH only for mp4 output)
pip install pytest
python -m pytest -q tests            # 13 tests, offline, about 35 s
```

```sh
python -m physics_in_motion.orbit_integrators --check
python -m physics_in_motion.blackhole_film --still 6 hole.png --width 1280      # about 3 s
python -m physics_in_motion.blackhole_film hole.mp4 --width 1280                # 12 s film, 8 processes
python -m physics_in_motion.blackhole_lens --stmap 20 stmap.png                 # lens UV map + camera .json for compositing
python examples/quickstart.py                                                    # one still of four films into out/
```

`lbm_tunnel` and `gpe_bucket` need PyTorch (`pip install torch`, a CPU build is enough; a GPU is used automatically, `PIM_CPU=1` forces CPU). Without torch their tests skip with a message and the other five modules are unaffected.

**Optional HDRI background.** Nothing is bundled. The default sky is a procedural star field and Milky-Way band, and the pendulum / tunnelling backgrounds are procedural soft light panels. To use a real room or sky instead, download any equirectangular `.hdr` (for example a CC0 one from [Poly Haven](https://polyhaven.com/hdris)) and pass `--hdri path/to/file.hdr` to `blackhole_film`, `double_pendulum` or `tunneling`. Check the file's own license before you publish the result.

## 📊 Results

Every number comes from `python analysis/run_checks.py` (raw output: [analysis/results.json](analysis/results.json)); figures are drawn by `analysis/make_figures.py`. All physics is **simulated** (the closed forms are the reference, there is no experimental data here).

| Check | Measured | Reference | Difference |
|---|--:|--:|--:|
| Black hole shadow edge b<sub>c</sub> | 5.19616 | 3√3 = 5.19615 | 2.0e-6 |
| Closest approach at b = b<sub>c</sub>(1+1e-4) | 3.0249 | 3.0249 (root of 1/b² = u²(1−2u)) | 1.2e-7 |
| Weak bending, b = 50 M / 200 M (rad) | 0.085083 / 0.020300 | series 0.085081 / 0.020300 | 3.0e-5 / 1.1e-7 |
| Leapfrog period | 6.28358 | Kepler 2π = 6.28319 | 6.4e-5 |
| Leapfrog max energy error, 6 orbits | 4.2e-5 | Euler after each orbit: +6, +15, +24, +30, +31, +37% | n/a |
| Double pendulum slow / fast mode period (s) | 2.62107 / 1.08588 | 2.62105 / 1.08568 | 8.5e-6 / 1.9e-4 |
| RK4 energy drift, 200 pendulums, 24 s | 3.9e-10 | 0 | 3.9e-10 |
| Neighbour gap after halving dt (3 s) | – | – | 3.9e-6 (relative) |
| Tunnelling transmission, grid 1024 / 512 | 0.2049 / 0.1978 | packet-averaged 1D formula 0.2072 | 0.0023 / 0.0094 (absolute) |
| Free-spreading width after 30 time units | – | σ√(1+(t/2σ²)²) | 6e-5 (relative) |
| Wind tunnel Strouhal number, Re = 100 | 0.173 | 0.164 unbounded (blockage 12.5% raises it) | +5.8%, inside the 0.15 to 0.21 test band |
| Ordinary fluid, v / (Ωr) after spin-up | 0.9981 | 1 (rigid rotation) | 1.9e-3 |
| Superfluid ground state: μ vs g·ρ | 21.7145 | Thomas-Fermi relation | 4e-5 |
| One imprinted vortex: circulation / κ at r = 2, 4, 6 | 1.0000, 1.0000, 1.0000 | 1 | < 1e-6 |
| Vortex lattice, 15 vortices, nearest-neighbour distance | 2.24 | 2.46 (triangular lattice at the Feynman density) | ratio 0.91 |

<table><tr>
<td width="50%"><img src="assets/energy.png" alt="Fig. 1 energy error, Euler vs leapfrog"><br><sub><b>Fig. 1</b> Euler gains energy at every perihelion (+37% after 6 orbits); leapfrog stays within ±0.004% with the same step. Simulated.</sub></td>
<td width="50%"><img src="assets/convergence.png" alt="Fig. 2 convergence with step size"><br><sub><b>Fig. 2</b> Shrinking the step 16x cuts leapfrog's error by 256x (4.2e-5 to 1.6e-7); Euler goes from 0.37 to 0.038. Simulated.</sub></td>
</tr><tr>
<td><img src="assets/pendulum.png" alt="Fig. 3 butterfly effect"><br><sub><b>Fig. 3</b> The gap between the two end pendulums (2e-6 rad at t = 0) grows e<sup>1.41 t</sup>, about x4.1 per second, until it saturates near t = 10 s. Simulated.</sub></td>
<td><img src="assets/fps.png" alt="Fig. 4 seconds per frame"><br><sub><b>Fig. 4</b> Seconds per frame on this CPU (1280x720 where the film is 16:9, the LBM panel is 1280x320). The superfluid bar is derived: 233 steps of 6.6 ms, not an end-to-end frame.</sub></td>
</tr></table>

What the numbers say, without spin:

- **The lensing table is the strongest result.** The shadow edge, the closest approach and the weak-field bending all match closed forms to 1e-5 or better, and a mass-0 run reproduces straight rays to 1e-7.
- **Leapfrog beats Euler by four orders of magnitude at equal step, and by more as the step shrinks** (error ∝ 1/N² against roughly 1/N). The cost is the same single force evaluation per step.
- **Tunnelling accuracy is grid-limited.** The transmission error falls from 0.0094 (512 wide) to 0.0023 (1024 wide). I did not run the default 2048 grid here.
- **The Strouhal check is loose on purpose.** 0.173 is 5.8% above the unbounded literature value; the channel blockage explains the direction, but I did not separate that effect from lattice error (R = 12 gives 0.173; a smaller R = 6 run gave 0.172 and is not stored in results.json).
- **The vortex lattice needs help to form.** With a perfectly smooth wall no vortices appear in 140 time units; the code adds small wall bumps and light thermal noise, and the result (15 vortices, ratio 0.91) is inside the 0.85 to 1.15 band the check allows.

**How to read the numbers.** Every "Difference" in the table is how far the simulation is from the textbook answer, and smaller is better. Values like 1e-6 to 1e-4 (a millionth to a ten-thousandth) mean "matches", while a value like +37% for Euler means "visibly wrong". The Strouhal check is deliberately loose, so its +5.8% is acceptable. Seconds per frame: lower is faster, and the several-second frames here mean a film takes minutes to hours on one CPU, not real time. Ratios (0.91 for the vortex lattice) are good when close to 1.

Measured on one PC: AMD Ryzen (Family 25 Model 97, 32 threads), Python 3.12.8, NumPy 2.4.6, OpenCV 5.1.0, PyTorch 2.15.0 (CPU build), Windows 11, 2026-12-14. Frame times are single process, best of 3, setup (table or physics bake) excluded: bakes take 6.3 s (pendulum, 24 s of physics) and 15.8 s (tunnelling, 600 frames at grid 1024); the whole lensing check takes 0.4 s.

## ⚙️ How it works

1. **Bake, then draw.** Every module first integrates the physics with a fixed step and a fixed seed, stores the states, then renders frames that only read them. `--check` runs the bake and compares it with a closed form.
2. **Black hole.** Light stays in a plane through the hole, so for each impact parameter b the Binet equation `u'' = −u + 3Mu²` is integrated once with RK4 into a table over the orbital angle. A pixel reads its (b, φ) cell; the camera ray meets the disk plane at φ₀ + kπ (the 1st to 4th order images). Disk colour is a blackbody at g·T with brightness g⁴ (`--science`), or the symmetric film look.
3. **Orbits and pendulum.** Euler vs kick-drift-kick leapfrog on the same planet; the double pendulum uses the equal-mass Lagrangian equations with fixed-step RK4 on 200 states at once.
4. **Tunnelling.** Symmetric split-step FFT of the 2D Schrödinger equation with a cos<sup>1/8</sup> absorber at the edges. The barrier depends on x only, so the 2D transmission must equal the 1D formula averaged over the packet's momentum spread.
5. **Wind tunnel.** D2Q9 BGK lattice Boltzmann, moving-wall bounce back, vorticity coloured red/blue. Top and bottom share Re = 100; only the bottom cylinder spins.
6. **Superfluid bucket.** Rotating-frame damped Gross-Pitaevskii equation with split-step alternating-direction FFT, next to axisymmetric viscous spin-up. Vortices are counted from phase windings on 2x2 cells.
7. **Look.** `common.finish` downsamples, blooms with four Gaussian radii (energy preserving), applies an ACES curve and a little film grain.

```sh
python -m pytest -q tests                       # 13 tests; torch tests skip without torch
python analysis/run_checks.py                   # every check + frame timings -> analysis/results.json (about 8 min on a CPU)
python analysis/make_figures.py                 # needs matplotlib
python -m physics_in_motion.gpe_bucket --lattice --n 256 --dt 0.004    # the 140-unit vortex run, about 2 min on a CPU
```

## ⚠️ Limits

- **Analytic checks only.** Nothing is compared with experiments or with other simulation codes, and the checks cover a few quantities each (for example, nothing tests the accretion-disk shading or the order of the higher-order images).
- **Black-hole look is partly art.** The disk is a thin, translucent, noise-textured layer with an invented temperature and colour exaggeration, and the default film look bends the sky background only 35% as much as the real path (`--science` uses the full bending and Doppler brightness). Light travel time is ignored.
- **Default backgrounds differ from the HDRI originals.** The procedural star field and room panels are my replacement; I did not match them to the earlier look.
- **CPU only here.** The installed PyTorch was a CPU build, so the GPU path was not exercised. The full-size runs (superfluid n = 512 with dt = 0.001 for 140 time units, about 15 minutes by the 6.6 ms step time, derived rather than run) were not done; the lattice check ran at n = 256 with dt = 0.004.
- **Mp4 rendering was smoke-tested at small sizes**, not as full 1080p films (those take tens of minutes on one CPU).
- Tunnelling is only checked at two grid sizes, 512 and 1024; the Strouhal band is wide (0.15 to 0.21).
- Tested on Python 3.12 only (`pyproject.toml` says 3.10+ because NumPy 2 needs it).

## ⭐ If this helped

Star the repo, and open an issue with a physical check you would like added.

## 📄 License

MIT. No third-party images, footage, HDRIs or fonts are bundled; see [CREDITS.md](CREDITS.md).
