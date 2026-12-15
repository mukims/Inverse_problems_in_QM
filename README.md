# Inverse Problems in Quantum Transport

We simulate electron transmission T(E) through nanoribbons of 2-D materials, then solve the inverse problem: from one transmission spectrum, read the ribbon's **material, edge, width and impurity density**, and say when a spectrum is unlike anything known.

<table>
<tr><td><img src="docs/materials/graphene/figures/structure.png" width="400"></td>
<td><img src="docs/materials/graphene/figures/disorder.png" width="400"></td></tr>
<tr><td><sub>Graphene ribbons (armchair, zigzag) with example impurities</sub></td>
<td><sub>Transmission of a graphene ribbon at 0.5–4% impurities</sub></td></tr>
</table>

## Materials

Ribbons are built from geometry with a tight-binding engine. Transmission is computed with recursive Green's functions between clean leads, and impurities are random on-site shifts. Each material has its own page, covering the model, how its data is generated, and figures:

| Material | Model | README |
|---|---|---|
| Graphene | nearest-neighbour p_z, t = 2.7 eV | [graphene](docs/materials/graphene/README.md) |
| hBN | honeycomb with ±Δ on-site (Galvani 2016) | [hbn](docs/materials/hbn/README.md) |
| Phosphorene | 5-hopping model (Rudenko & Katsnelson 2014) | [phosphorene](docs/materials/phosphorene/README.md) |
| MoS₂ | 3-band d-orbital model (Liu et al. 2013) | [mos2](docs/materials/mos2/README.md) |
| Triangular lattice | toy model, one orbital | [triangular](docs/materials/triangular/README.md) |
| Square strip | toy model, one orbital | [square](docs/materials/square/README.md) |

Eight further materials have no page of their own yet: WS₂, MoSe₂, WSe₂ (3-band model, Liu et al. 2013), silicene and germanene (Dirac), and the kagome, Lieb and checkerboard lattices (flat bands). The 12 non-graphene materials are simulated at widths N = 5–50, with devices of about 2,000 atoms.

The shared pipeline (transport, disorder, data stores) is described in [`docs/materials/README.md`](docs/materials/README.md).

## Shazam: identifying a spectrum

Shazam takes one transmission spectrum, on any energy window, and returns the closest known device: its material, edge and width, its impurity density with a 90% interval, or "no match" when the spectrum is unlike anything known. Its input is label-free: a shared 0–8.3 eV axis, spike removal and a log scale. It has two versions:

- **Fingerprint library** (`atlas_v4m`, production). A convolutional autoencoder embeds the input, the 15 nearest reference spectra vote, and a calibrated distance flags unseen spectra.
- **Ensemble lookup** (`lookup_v4`, candidate). No trained model: each device is stored as the median and spread of its disordered spectra, interpolated over 0–5% impurity density, and a spectrum is matched by a Bayesian posterior over device and density.

| Ensemble lookup, held-out configurations (339 devices, 13 materials) | Result |
|---|---|
| Right device (203,400 spectra) | 99.966% |
| Each material named as itself | 99.994–100% |
| Impurity density | median relative error 3.2%; 90% interval holds 88.9–92.5% per material |
| A whole material hidden from the catalogue | answered "no match" 98.3–100% |
| Unseen square lattice | answered "no match" 100% |
| Time per lookup | about 100 ms |

The lookup is weakest above 5% impurity density and in narrow energy windows, where many devices share the same zeros. For 7- and 9-AGNR, a per-width regressor gives the impurity count with MAE about 2 and 90% intervals. Code: [`results/material_atlas/`](results/material_atlas/).

## Inverse design

Beyond fixed material catalogues, `src/shazam/inverse/` solves the continuous inverse problem: given one disordered transmission spectrum $T(E)$, infer a tight-binding host Hamiltonian (lattice symmetry, edge, width, hoppings, on-site potentials, and defect concentration) and verify candidates with recursive Green's functions.

The codebase covers two parent-lattice families—hexagonal (`p6mm`, 7 site-type patterns) and tetragonal (`p4mm`, 5 site-type patterns)—and three solver generations:

- **Two-head inverse model & surrogate exploration** (`model.py`, `judge.py`, `explore.py`): a discrete state classifier paired with a continuous parameter flow, a fast `physconv` forward surrogate (`JudgeModel`), and RGF verification/refinement.
- **Three-stage physics-factored structural pipeline** (`deconvolver.py`, `geometry_model.py`, `hamiltonian_flow.py`, `unified_models.py`, `fullband_data.py`): clean-staircase deconvolution, gauge-free family + ordinal width classification (with optional pattern inverse-propensity weighting for multi-orbital enrichment), pure-Hamiltonian flow, and decoupled Mondrian-conformal concentration estimation across hexagonal half-band spectra, unified full-band spectra (`v1` `w = 4..22` and `v2` `w = 4..50` at fixed `100`-cell device length via accelerated exact Caroli RGF), fixed censored observation windows (`slice_unified_window.py`), and out-of-support ribbon widths (`w ∈ {2, 3} ∪ [51, 64]`).
- **Classifier-free conditional flow matching** (`joint_flow.py`, `universal_flow.py`, `ribbon_infer.py`): end-to-end continuous flow matching over joint device geometry, tight-binding parameters, and disorder density, plus a lattice-agnostic spectral-moment flow and out-of-support width benchmarks (`eval_ood_widths_flow_only.py`).
- **Local phase-space exploration & 2D misfit bowls** (`misfit_bowl.py`, `scripts/explore/misfit_bowl.py`): signed radial physical-eV coordinates, quadratic curvature fitting, water-level depth cutoffs, and seed-noise-calibrated Boltzmann material counts around candidate tight-binding hosts.

As a headline reference, the classifier-free joint flow model (`joint_flow_v3`) recovers exact integer ribbon width on 72.7% of held-out full-band hexagonal and tetragonal devices (95.0% within ±1 atom) in ~15 ms per query.

Architecture, scripts, run indices, and the research backlog live in [`docs/INVERSE_DESIGN_REPORT.md`](docs/INVERSE_DESIGN_REPORT.md), [`results/inverse_design/README.md`](results/inverse_design/README.md), and [`WORK_TO_BE_DONE.md`](WORK_TO_BE_DONE.md).

## Key findings

- **Concentration is recoverable to about 4–5%** of the impurity count from one spectrum, and using the whole spectrum helps more than changing the model.
- **Identification works without label leakage.** Earlier 100% results were circular, because they normalised by the true material's spectrum (Bug #8). Shazam's input is the same for every spectrum.
- **A larger catalogue costs only where information is missing.** With 339 devices and widths 5–50, the lookup still names 99.97% correctly and confuses a width 41 times in 203,400 spectra.
- **An autoencoder over all 339 devices** reconstructs spectra about 40% better than PCA at the same size and identifies devices as well as the full spectrum (99.87%). It does not read concentration better, and larger latent sizes (128) identify worse than 32 or 64.
- **The exact impurity arrangement is not recoverable** from one spectrum, only the count.
- **Checking T against the channel count is not enough.** New ribbon builders must also match the bulk band structure, which caught misplaced MoS₂ bonds (Bug #10).

## Data rules

1. Split train, validation and test **by configuration seed**: a seed's impurities are nested across concentrations (Bug #7).
2. Make everything before identification **label-free** (Bug #8).
3. **Round T to 3 decimals** before dividing by a clean spectrum (Bug #6).
4. Use square-lattice data from `ca_sq.py` only; the `CA.ipynb` CSVs are corrupt.

## Repository

```
src/tbribbon/       tight-binding engine: lattices, hexagonal & tetragonal parents, leads, transport, disorder, materials, data generation
src/atlaslib/       Shazam core: input spec, cloud store, atlas, ensemble lookup, conformal intervals
src/shazam/         autoencoder data, evaluation helpers, concentration (stage 3), meaning-embedding, and inverse/ (inverse design, structural pipeline, flow matching, misfit bowls)
src/agnr/           graphene armchair physics library (agnr_lib.py) and the Hamiltonian module
src/paths.py        the one place that knows where data, archives and results live
scripts/            runnable entry points, by job: generate/ build/ evaluate/ explore/ experiments/ report/ data/
notebooks/          Jupyter notebooks (agnr/, inverse_design/, ...)
results/            metrics, logs, figures and checkpoints the scripts write (same layout the old notebooks/ had)
docs/               START_HERE.md, INVERSE_DESIGN_REPORT.md, one README per material, the report, model write-ups
tests/              pytest suite
WORK_TO_BE_DONE.md  living roadmap for local phase-space exploration, physical realizability and future Hamiltonians
LOGBOOK.md          every build, result and bug (source of truth)
```

New here? Read [`docs/START_HERE.md`](docs/START_HERE.md). Old paths in `LOGBOOK.md` are translated by
[`docs/path_map.csv`](docs/path_map.csv).

## Getting started

```bash
pip install torch numpy scipy pandas matplotlib xgboost lightgbm scikit-learn
pip install -e . --no-build-isolation --no-deps        # editable install (or export PYTHONPATH=src)
export TRANSMISSION_DATA=/path/to/data                 # or put a symlink called data/ in the repo root

python -m pytest -q                                    # run the tests (pytest.ini sets the paths)
python scripts/generate/generate_clouds.py --help      # generate transmission data
python scripts/report/make_material_figures.py         # redraw the material figures
python scripts/build/build_lookup.py                   # build the ensemble lookup catalogue
python scripts/evaluate/eval_lookup.py                 # evaluate it
python scripts/build/train_ae.py --latent 64           # train the all-ribbons autoencoder
python scripts/explore/infer_ribbon_flow.py --help     # run classifier-free flow inference
python scripts/explore/misfit_bowl.py --help           # explore local 2D misfit bowls around a host
```

Generated data lives outside git, in the folder `TRANSMISSION_DATA` points to (about 11 GB). Its layout, file formats and
the list of 342 ribbons are in `data/README.md` and `data/INDEX.csv`; the generation settings per material are in
[`docs/materials/README.md`](docs/materials/README.md).

## More

- [`docs/INVERSE_DESIGN_REPORT.md`](docs/INVERSE_DESIGN_REPORT.md): inverse design architecture, modules, scripts and experiment index.
- [`WORK_TO_BE_DONE.md`](WORK_TO_BE_DONE.md): roadmap for phase-space exploration, intrinsic realizability and future physical degrees of freedom.
- [`LOGBOOK.md`](LOGBOOK.md): all builds, numbers and bug fixes.
- [`docs/report/`](docs/report/): the interactive report and its figure scripts.
- [`docs/agnr-models.md`](docs/agnr-models.md): the earlier 7/9-AGNR models (PINN, transformer, XGBoost), defect reconstruction, the inference agent and the benchmark tables.
- [`README_COMBINED.md`](README_COMBINED.md): the legacy dataset catalogue.

Energies in results before BUILD-21 are in units of the hopping t (graphene: t = 2.7 eV, so "0–3 eV" there means 0–8.1 eV).
