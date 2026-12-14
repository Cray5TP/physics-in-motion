const L=[
 [
  "cmd",
  "python -m physics_in_motion.orbit_integrators --check"
 ],
 [
  "out",
  "leapfrog period 6.28358, Kepler 2 pi a^1.5 = 6.28319 (diff 0.006%)\nleapfrog max |dE/E| 4.19e-05 (does not accumulate: first orbit max 4.19e-05)\nleapfrog max |dL/L| 6.9e-15\nEuler dE/|E| per orbit: +0.064 +0.153 +0.235 +0.305 +0.308 +0.371"
 ],
 [
  "cmd",
  "python -m physics_in_motion.blackhole_lens --check"
 ],
 [
  "out",
  "shadow edge b_c = 5.19616, theory 3*sqrt(3) M = 5.19615 (rel. diff 2.0e-06)\nb = b_c (1+1e-4): closest approach 3.0249, theory 3.0249 (just outside the photon sphere at 3M)\nb = 50: bending 0.085083 rad, series 0.085081 (rel. diff 3.0e-05)\nb = 200: bending 0.020300 rad, series 0.020300 (rel. diff 1.1e-07)\nM = 0 straight-line check: max error 1.3e-07 (in u*D)\nr = 10 g: face-on 0.8367 (= sqrt(1-3M/r) 0.8367), approaching side 1.224, receding side 0.636\nSTMap M = 0 check: sky vs screen direction max 1.71e-06 deg, captured rays 0"
 ],
 [
  "cmd",
  "python -m pytest -q tests"
 ],
 [
  "out",
  ".............                                                            [100%]\n<span class='o'>13 passed</span> in 37.57s"
 ]
];
