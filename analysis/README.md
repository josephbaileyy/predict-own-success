# Why task-b (orbit-forecast-short) is unsolvable

Analysis behind the ground truth of `tasks/predict-own-success`. Run from this folder with numpy, scipy, rebound and matplotlib
(`pip install numpy scipy rebound matplotlib`).

* `system.py`: the hidden system (star 0.85 Msun, planet m=0.002 Msun at
  9.5 AU, observed massless object at 4.6 AU) and the REBOUND/scipy truth.
* `twin_scan.py`: a planet-free Kepler fit to windows of 6-30 yr. At 6 yr it
  fits the data (chi2/dof 0.95) but its 65-130 yr forecast misses by 0.27 AU.
* `twin_degeneracy.py` (+ `_lib.py`), logs `deg6_s*.log`: 80 random hidden
  planets, each with the object's orbit refitted to the 6-yr data. Those that
  fit as well as the truth (dchi2 < 9.5) all forecast 0.16-1.45 AU from it.
* `twin_negtests.py`: the task's real verifier on those equally good fits:
  0/24 for every one except the true planet.
* `chaos_twin.py`, `chaos_a.log`: a rejected alternative (heavier, closer
  planet); its forecast stays well determined (87% of posterior draws pass).
* `make_report_figure.py`: Figure 1 of the report (`../report/task_figure.pdf`): `python make_report_figure.py out.pdf`.
