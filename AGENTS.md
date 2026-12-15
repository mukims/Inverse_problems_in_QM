# AGENTS.md

- Python: `~/miniconda3/envs/ml/bin/python` or repo `.venv` (PyTorch, NumPy, scikit-learn, XGBoost, LightGBM, pytest). Install editable with `pip install -e . --no-build-isolation --no-deps` (or set `PYTHONPATH=src`). Run tests from the repo root: `python -m pytest -q` (`pytest.ini` puts `src/` and the script folders on the path).
- `LOGBOOK.md` is the source of truth for builds, results and bugs; record every new result there.
- Data validity rules (LOGBOOK Bugs #6–#8), for every model and evaluation:
  - **Seed split**: split train/validation/test by configuration seed (row *i* of each concentration is seed *i*).
  - **Label-free**: anything applied before identifying a material or width is computable without knowing it.
  - **Round first**: round T to 3 decimals before dividing by a pristine spectrum.
  - Square-lattice spectra come from `scripts/generate/ca_sq.py`; the CSVs from `CA.ipynb` are corrupt.
- Material atlas, `atlaslib`, `tbribbon`, new materials: start with `docs/superpowers/handoff/material-atlas/BRIEF.md`.
- Inverse design, 3-stage structural inversion (`v1` & `v2` wide-ribbon `w = 4..50` / fixed `100`-cell / censored-window PCHIP), conditional flow matching, OOD-width generalization benchmarks, and local phase-space exploration (`src/shazam/inverse/`, hexagonal `parent.py` + tetragonal `tetragonal.py` / `fullband_data.py`): start with `docs/INVERSE_DESIGN_REPORT.md` (research backlog in `WORK_TO_BE_DONE.md`).
- Layout: library code in `src/` (`tbribbon`, `atlaslib`, `shazam`, `agnr`, `paths`), runnable scripts in `scripts/<job>/` (`generate/`, `build/`, `evaluate/`, `explore/`, `experiments/`, `report/`, `data/`), results in `results/`, data outside git under `TRANSMISSION_DATA` (see `docs/START_HERE.md`). Never hard-code a data path: use `src/paths.py`.
- `CloudStore` hides densities merged in from another run (`source` in the cloud's meta) unless `extra=True`, so catalogue builds keep the densities they were defined with.
