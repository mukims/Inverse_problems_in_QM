# Inverse Design Knowledge Base

**Last Updated:** December 15, 2026  
**Active Branch:** `feat/misfit-bowl`  
**Design Reference:** [`docs/superpowers/specs/2026-10-23-inverse-design-design.md`](superpowers/specs/2026-10-23-inverse-design-design.md)  
**Detailed Review:** [`docs/superpowers/plans/2026-10-28-model-v1-review.md`](superpowers/plans/2026-10-28-model-v1-review.md)  
**Interactive Explainer:** [`docs/inverse_design_explainer.html`](inverse_design_explainer.html)  
**Later Designs:** [`reward fine-tuning`](superpowers/specs/2026-11-04-reward-finetuning-design.md), [`active learning`](superpowers/specs/2026-11-04-active-learning-design.md), [`exploration & judge`](superpowers/specs/2026-11-13-exploration-judge-design.md), [`learning during exploration`](superpowers/specs/2026-11-14-learning-during-exploration-design.md)  
**Roadmap & Backlog:** [`WORK_TO_BE_DONE.md`](../WORK_TO_BE_DONE.md)  
**Outcomes of every run:** [`LOGBOOK.md`](../LOGBOOK.md) (entries `INV-*`, `REVIEW-1`, `BASENOCUT`, `JOINT-FLOW-*`, `GRAPHENE-100`, `DESIGN-*`, `CASE-OOD-100`, `MISFIT-BOWL`, `UNIFIED-FB-V2-*`, `UNIFIED-FULLBAND-V2`, `UNIFIED-WINDOW-PM2EV-32K`, `UNIFIED-OOD-WIDTHS-100PERFAM`, `JOINT-FLOW-OOD-WIDTHS-11800`)  

---

## 1. Executive Summary & Purpose

Earlier stages of the project (Shazam, `src/atlaslib/lookup.py`) matched an unknown transmission spectrum $T(E)$ to the nearest *catalogued* device. The catalogue covers graphene, silicene, germanene, hBN, MoS₂, phosphorene, square and triangular ribbons; lookup can only return one of its entries, so a spectrum from an uncatalogued material is necessarily assigned to a wrong one.

**Inverse Design** replaces "nearest catalogued device" with **"most probable tight-binding host"** across a continuous space of tight-binding Hamiltonians spanning both **hexagonal (`p6mm`)** and **tetragonal (`p4mm`)** parent lattices. The codebase implements three solver generations plus local phase-space exploration:

1. **Two-Head Inverse Model & Surrogate Exploration (`InverseModel`, `JudgeModel`)**:
   - Takes a target disordered transmission spectrum $T(E)$ on 416 energy channels ($E \in [0, 8.3]\,\text{eV}$, $\Delta E = 0.02\,\text{eV}$, InputSpec v4).
   - Predicts discrete lattice/edge state (156 states) and continuous tight-binding parameters (hoppings, on-site potentials, ribbon width $w \in [4, 22]$, defect concentration $c$).
   - Clusters 1,000 posterior samples into up to 5 candidate hosts (`candidates.py`), screens candidates with the fast forward surrogate (`judge.py`, `explore.py`), verifies with recursive Green's functions (`verify.py`, `refine.py`), and updates probabilities (`posterior.py`).
2. **Three-Stage Physics-Factored Structural Pipeline (`StructuralPipeline`, `unified_models.py`, `fullband_data.py`)**:
   - Exploits Landauer factorisation $T(E) = C(E) \cdot \bar{\tau}(E)$ in three stages: Stage 0 clean-staircase deconvolution (`deconvolver.py`), Stage 1 gauge-free family + heteroscedastic ordinal width classification (`geometry_model.py`), and Stages 2–3 pure-Hamiltonian flow + decoupled concentration regression (`hamiltonian_flow.py`).
   - Extended in `unified_models.py` / `unified_codec.py` / `fullband_data.py` to full-band (`[E_bot, E_top]`, 512-bin) spectra spanning all 12 patterns / 118 gauge-free families across hexagonal (`74` families) and tetragonal (`44` families) lattices, supporting both `v1` (`w ∈ [4, 22]`) and `v2` (`w ∈ [4, 50]`, fixed `L = 100` unit cells, `CAP_G0_V2 = 320.0`, exact realized defect concentration, conditional multi-orbital `train_only` enrichment with Stage-1 pattern inverse-propensity weighting), plus fixed censored experimental windows (`[-2.0, +2.0] eV` via anti-leakage PCHIP resampling).
3. **Classifier-Free Conditional Flow Matching (`joint_flow.py`, `universal_flow.py`, `ribbon_infer.py`)**:
   - Directly models the joint continuous distribution over crystal frame, Wyckoff pattern, ribbon width, tight-binding parameters, and disorder concentration (`joint_flow.py`, 40D/42D codec) without a discrete state bottleneck.
   - Companion lattice-agnostic 25D spectral-moment flow (`universal_flow.py`) covers multi-crystal and multi-orbital devices; `ribbon_infer.py` chains inference, candidate screening, and optional RGF verification.
4. **Local Phase-Space Exploration & 2D Misfit Bowls (`misfit_bowl.py`)**:
   - Around any candidate host $\theta^*$, samples neighboring tight-binding hosts, projects onto signed radial physical-eV coordinates $x_i$, fits local parabolic curvature $\kappa$ (and left/right wall asymmetry), and ranks viable fabrication menus via water-level depth cutoffs $\Delta M$ and seed-noise-calibrated Boltzmann material counts $N_{\text{eff}}(\tau)$.

---

## 2. Codebase Architecture & File Map

### Core Pipeline (`src/shazam/inverse/`)
| Module | Path | Key Functions & Responsibilities |
| :--- | :--- | :--- |
| **`model.py`** | [`src/shazam/inverse/model.py`](../src/shazam/inverse/model.py) | Defines `InverseModel`, `EnsembleInverseModel`, `make_encoder`, and `run_encoder`. Supports CNN (`avg13`, `conv52`, `multiscale`, `extrema26` pools + `amp_bypass`) and MLP backbones, discrete classifier head (156 states), and continuous flow head (14 slots, `direct` or `bandtop` scale). |
| **`encoding.py`** | [`src/shazam/inverse/encoding.py`](../src/shazam/inverse/encoding.py) | Encodes/decodes prior draws to `(state, z)` vectors. Handles 156 discrete states (pattern $\times$ lead gauge $\times$ switches), active slot masks, and canonical parameter bounds. |
| **`codec.py`** | [`src/shazam/inverse/codec.py`](../src/shazam/inverse/codec.py) | Single source of truth for static structural tables, lead-free physical families (74 hexagonal families), slot bounds, and differentiable `(state, z) -> physical_ev` decoding in PyTorch and NumPy. |
| **`judge.py`** | [`src/shazam/inverse/judge.py`](../src/shazam/inverse/judge.py) | Forward surrogate `JudgeModel` (`arch="mlp"` and physical-eV + 1D-Conv FiLM `arch="physconv"`, with optional `gauge_free_clean=True` lead-invariance). Predicts clean-channel envelope and disordered 10-point patch transmission without running RGF. |
| **`flow_features.py`** | [`src/shazam/inverse/flow_features.py`](../src/shazam/inverse/flow_features.py) | Batched Top-$K$ flow integration (`extract_top_k_flow`) yielding deterministic endpoints, posterior means/covariances, and candidate + spectrum features. |
| **`rerank.py`** | [`src/shazam/inverse/rerank.py`](../src/shazam/inverse/rerank.py) | Cross-candidate self-attention re-ranker (`FlowStateReranker`) adjusting Top-$K$ state logits from flow trajectory diagnostics. |
| **`explore.py`** | [`src/shazam/inverse/explore.py`](../src/shazam/inverse/explore.py) | Surrogate-guided candidate search (`answer`, `answer_flow_stratified`) combining stored-spectrum `Lookup`, flow-covariance Cholesky mutations (`mutate_cov`), and batched gradient ascent through `JudgeModel` (`refine_grad`). |
| **`devices.py`** | [`src/shazam/inverse/devices.py`](../src/shazam/inverse/devices.py) | Simulates proposed devices into the stored row format for exploration campaigns. |
| **`candidates.py`** | [`src/shazam/inverse/candidates.py`](../src/shazam/inverse/candidates.py) | Clusters 1,000 posterior samples into at most 5 `Candidate` objects (modal family/width medoids). Computes 90% marginal intervals, Mahalanobis distances, and probability shares. |
| **`verify.py`** | [`src/shazam/inverse/verify.py`](../src/shazam/inverse/verify.py) | RGF recreation check across 50 fresh seeds. Computes clean + disordered transmission envelopes, misfit ranks, and simulation log-likelihoods. |
| **`refine.py`** | [`src/shazam/inverse/refine.py`](../src/shazam/inverse/refine.py) | Posterior-guided trust-region optimization of candidate continuous parameters (with smoothed internal objective and $w \pm 1$ fallback) when initial simulation check marginally misses. |
| **`posterior.py`** | [`src/shazam/inverse/posterior.py`](../src/shazam/inverse/posterior.py) | Bayesian updating of candidate probabilities: combines prior weights, simulation likelihoods, and background mass ($p_0$). |
| **`design.py`** | [`src/shazam/inverse/design.py`](../src/shazam/inverse/design.py) | End-to-end `inverse_design(spectrum)` entry point. Generates final JSON report containing candidates, verification verdicts, and updated probabilities. |
| **`calibration.py`** | [`src/shazam/inverse/calibration.py`](../src/shazam/inverse/calibration.py) | Evaluation metrics: expected calibration error (ECE), 90% coverage gate, Simulation-Based Calibration (SBC) rank tests. |
| **`autoencoder.py`** | [`src/shazam/inverse/autoencoder.py`](../src/shazam/inverse/autoencoder.py) | Standalone `SpectrumAutoencoder` supporting clean pristine reconstruction from disordered spectra with identical encoder interfaces. |
| **`data.py`** | [`src/shazam/inverse/data.py`](../src/shazam/inverse/data.py) | Shard loading (`load_split`), the seed split (`split_mask`), draws from stored arrays, data provenance. |
| **`pattern.py`** | [`src/shazam/inverse/pattern.py`](../src/shazam/inverse/pattern.py) | `PatternModel`: lattice-type-only classifier (band-top CNN encoder and 7-way head over C, H, K, C+H, C+K, H+K, C+H+K), optional dropout; `pattern_labels` maps stored `on` rows to the 7 patterns. |
| **`reward.py`** | [`src/shazam/inverse/reward.py`](../src/shazam/inverse/reward.py) | Truth rewards for phase-1 fine-tuning: label and physics cost tables over the 156 states, flow rewards. |
| **`sim_reward.py`** | [`src/shazam/inverse/sim_reward.py`](../src/shazam/inverse/sim_reward.py) | Simulator reward for phase-2 fine-tuning: simulate a candidate with a fresh disorder seed and score how well it recreates the target. |
| **`active.py`** | [`src/shazam/inverse/active.py`](../src/shazam/inverse/active.py) | Active learning: cell assignment, empirical-Bayes shrinkage, expected gain, tilted proposal sampler, and pooled importance weights. Pure NumPy. |
| **`closeness.py`** | [`src/shazam/inverse/closeness.py`](../src/shazam/inverse/closeness.py) | Spectrum closeness in units of seed-to-seed noise (smoothed misfit / `m0` of the target), nearest-stored-spectrum lookup, and scoreboard summary. Pure NumPy. |
| **`realism.py`** | [`src/shazam/inverse/realism.py`](../src/shazam/inverse/realism.py) | Realistic-host criterion: near a known material of spec 4.3 (same site types, every energy and hopping in eV within `REL_TOL` or `ABS_TOL` eV). `candidates.is_realistic` applies it in `design()`. |
| **`runio.py`** | [`src/shazam/inverse/runio.py`](../src/shazam/inverse/runio.py) | Atomic checkpoint writes and the run's code version. |

### Structural Inversion, Conditional Flow Matching & Phase-Space Exploration (`src/shazam/inverse/`)
| Module | Path | Key Functions & Responsibilities |
| :--- | :--- | :--- |
| **`deconvolver.py`** | [`src/shazam/inverse/deconvolver.py`](../src/shazam/inverse/deconvolver.py) | Stage 0 Clean-Staircase Deconvolver (`StaircaseDeconvolver`): maps disordered 1D $T(E)$ to the clean open-channel staircase $\hat{C}(E)$. |
| **`geometry_model.py`** | [`src/shazam/inverse/geometry_model.py`](../src/shazam/inverse/geometry_model.py) | Stage 1 Gauge-Free Geometry & Heteroscedastic Ordinal Width Classifier (`GeometryModel`) over the 74 physical hexagonal families and discrete widths. |
| **`hamiltonian_flow.py`** | [`src/shazam/inverse/hamiltonian_flow.py`](../src/shazam/inverse/hamiltonian_flow.py) | Stages 2 & 3: AdaLN-Zero pure-Hamiltonian flow (`HamiltonianFlowModel`) and decoupled concentration regressor (`ConcentrationModel`) with conformal intervals. |
| **`structural_pipeline.py`** | [`src/shazam/inverse/structural_pipeline.py`](../src/shazam/inverse/structural_pipeline.py) | End-to-end 3-Stage Structural & Hamiltonian Inverse Pipeline (`StructuralPipeline`) and evaluation helpers. |
| **`unified_codec.py`** | [`src/shazam/inverse/unified_codec.py`](../src/shazam/inverse/unified_codec.py) | Unified gauge-free codec spanning 6-fold Hexagonal (`74` families) and 4-fold Tetragonal (`44` families) across 12 Wyckoff patterns. |
| **`unified_models.py`** | [`src/shazam/inverse/unified_models.py`](../src/shazam/inverse/unified_models.py) | Unified full-band & fixed-window (512-bin) 3-Stage Structural & Hamiltonian Inverse Models (`UnifiedGeometryModel` with configurable `width_min..width_max` and pattern IPW loss, `UnifiedHamiltonianFlowModel`, `UnifiedConcentrationModel`, `UnifiedJudgeModel`, `UnifiedStructuralPipeline` with `manifest.json` `v1`/`v2` auto-detection). |
| **`joint_codec.py`** | [`src/shazam/inverse/joint_codec.py`](../src/shazam/inverse/joint_codec.py) | Classifier-free 40D (and 42D dual log-linear width) joint device codec and window-aware spectral preprocessor. |
| **`joint_dataset.py`** | [`src/shazam/inverse/joint_dataset.py`](../src/shazam/inverse/joint_dataset.py) | Multi-source ribbon dataset unifier, memory-mapped cache builder, and stratified sampler. |
| **`joint_flow.py`** | [`src/shazam/inverse/joint_flow.py`](../src/shazam/inverse/joint_flow.py) | Classifier-free conditional flow matching (`JointDeviceFlow`: domain-agnostic Model A with 32-zone dilated context + deformable 1D spectral queries, and physics-informed Model B). |
| **`universal_codec.py`** | [`src/shazam/inverse/universal_codec.py`](../src/shazam/inverse/universal_codec.py) | Phase-2 universal lattice-agnostic 25D device codec and spectral-moment engine. |
| **`universal_dataset.py`** | [`src/shazam/inverse/universal_dataset.py`](../src/shazam/inverse/universal_dataset.py) | Phase-2 universal multi-crystal + multi-orbital dataset unifier and stratified memory-mapped cache. |
| **`universal_flow.py`** | [`src/shazam/inverse/universal_flow.py`](../src/shazam/inverse/universal_flow.py) | Phase-2 universal lattice-agnostic conditional flow matching (`Universal-A` vs. `Universal-B`). |
| **`ribbon_infer.py`** | [`src/shazam/inverse/ribbon_infer.py`](../src/shazam/inverse/ribbon_infer.py) | Unified end-to-end classifier-free ribbon flow inference engine (`univ_b` / `model_a` / `model_b`, channel screening, optional RGF verification). |
| **`misfit_bowl.py`** | [`src/shazam/inverse/misfit_bowl.py`](../src/shazam/inverse/misfit_bowl.py) | Local 2D misfit-bowl coordinate projection (`material_coordinates`), piecewise quadratic curvature fitting (`fit_parabola`), water-level selection (`select_by_depth`), and seed-noise-calibrated Boltzmann material counts (`boltzmann_weights`, `effective_material_count`). |

### Supporting Packages & Scripts
- **Physics Engine (`src/tbribbon/`)**:
  - `parent.py` & `parent_prior.py`: Hexagonal (`p6mm`) parent Hamiltonian builder and prior spanning site types C (centre), H (honeycomb A/B), and K (kagome midpoints).
  - `parent_data.py`: Half-band simulation and preprocessing transforms (`to_input_linear`, `to_input_bandtop`, `pristine_target_bandtop`).
  - `tetragonal.py` & `tetragonal_prior.py`: 4-fold tetragonal (`p4mm`) parent tight-binding ribbon engine and prior (`{S, L, P}` Wyckoff orbits, 5 patterns, 44 gauge-free families).
  - `fullband_data.py`: Full-band (`[E_bot, E_top]`, 512-bin) simulation, accelerated exact Caroli RGF (`fast_caroli_spectrum`: subspace Sancho–Rubio decimation, rank-$r$ Woodbury updates, Cholesky causality certificates, open-channel propagation, adaptive supercell Dyson condensation, and localization early-exit), `v1`/`v2` shard loaders (`train_only` shard routing), and strict label-free full-band & PCHIP fixed-window (`to_input_fixed_window`, `pristine_target_fixed_window`) preprocessing.
  - `bloch_torch.py`: Batched, differentiable 1D Bloch band solver for hexagonal parent ribbons in PyTorch.
  - `leads.py` & `transport.py`: Causal decimation with `LeadCache` energy-shift retries (`1j * 1e-9`) preventing Sancho-Rubio NaNs.
- **Execution Scripts (`scripts/`) & Notebooks (`notebooks/`)**:
  - **Build (`scripts/build/`)**:
    - `train_inverse.py`: Two-head inverse model trainer (`--encoder`, `--input`, `--extra-conv`, `--pool`, `--amp-bypass`, `--embed`, `--seed`, `--max-draws`, `--extra-data`, `--add-data`, `--drop-pattern`, `--scale bandtop`, `--teacher` distillation).
    - `train_pattern.py`, `train_autoencoder.py`, `train_judge.py`, `train_reranker.py`: Pattern classifier, denoising AE, forward `JudgeModel`, and flow-guided state re-ranker.
    - `finetune_inverse.py`, `finetune_simulator.py`, `reward_tables.py`, `estimate_m0.py`, `acquire_round.py`: Reward fine-tuning (phases 1 & 2), seed-noise floor estimation, and active-learning round acquisition.
    - `train_deconvolver.py`, `train_geometry.py`, `train_hamiltonian_flow.py`, `train_unified_fullband.py`: 3-stage structural pipeline (hexagonal half-band and unified full-band / fixed-window `v1` & `v2`, including `stage1_pattern_ipw` for enriched corpora).
    - `build_joint_cache.py`, `train_joint_flow.py`, `build_universal_cache.py`, `train_universal_flow.py`: Multi-source memory-mapped caches and classifier-free conditional flow matching trainers.
  - **Evaluate (`scripts/evaluate/`)**:
    - `compare_inverse.py`, `eval_inverse.py`, `eval_inverse_calibration.py`, `probe_latent.py`, `eval_pattern.py`, `eval_active_round.py`, `compare_reward.py`, `eval_closeness.py`, `eval_judge.py`, `eval_rule.py`, `design_from_spectrum.py`.
    - `eval_structural_pipeline.py` (`--split {val,test}`), `eval_unified_fullband.py` (`--split {val,test}`, spawn-isolated RGF verification): Statistical and fresh Caroli RGF evaluation for the 3-stage structural, unified full-band `v1`/`v2`, and fixed censored-window pipelines.
    - `eval_ood_widths_3models.py`, `eval_ood_widths_flow_only.py`: Out-of-support ribbon-width (`w ∈ {2, 3} ∪ [51, 64]`) benchmarks across 118 families for 3-stage structural models and classifier-free 40D joint device flows.
    - `eval_joint_flow.py`, `eval_universal_flow.py`, `design_test_unseen_devices.py`, `design_test_property_recovery.py`, `ood_chain_test.py`, `case_study_ood_100.py`, `eval_100_graphene_configs.py`, `test_new_graphene_model_a.py`: Evaluation and out-of-universe/design-test suites for conditional flow matching.
  - **Explore & Inference (`scripts/explore/`)**:
    - `answer.py`, `answer_structural.py`, `campaign.py`, `per_target.py`: Surrogate-guided exploration and answer list generation.
    - `infer_ribbon_flow.py`: Unified end-to-end classifier-free ribbon flow inference CLI.
    - `misfit_bowl.py`: Local 2D misfit-bowl explorer (`--val-row`, `--named`, `--random-mixed`, `--mode auto|judge|rgf`, `--tau-mult`, `--delta-m`).
  - **Generate & Data Processing (`scripts/generate/`, `scripts/data/`)**:
    - `generate_parent.py`, `check_parent.py`, `repair_parent.py`, `report_parent.py`: Multi-worker hexagonal parent dataset generator (`--proposal`, `--near`, `--index-start`), repair, and validation tools.
    - `generate_unified_fullband.py`: Unified full-band hexagonal + tetragonal dataset generator (`v1` and `v2`, supporting `--enrich-multiorb` conditional multi-orbital `train_only` shards and `--shard-ids`).
    - `generate_ood_widths_100perfam.py`: Out-of-support width generator (`100` devices per family across all `118` families at narrow `w ∈ {2, 3}` and wide `w ∈ [51, 64]`).
    - `scripts/data/slice_unified_window.py`: Slices `unified_fullband_v2` onto a fixed experimental energy window (`E ∈ [-2.0, +2.0] eV`) using anti-leakage shape-preserving PCHIP resampling and conducting-channel observability filtering.
  - **Report & Walkthroughs (`scripts/report/`, `notebooks/inverse_design/`)**:
    - `export_design_test_db.py`, `design_test_param_sensitivity.py`, `build_design_test_viewer_data.py`: SQLite/CSV database and sensitivity exports for the 100-unseen-device design test.
    - `fig5_unified_fullband.py`, `fig7_joint_flow.py`, `fig8_graphene_100_stats.py`, `fig_design_test.py`, `fig_design_wide_ribbons.py`, `fig_ood_chain_test.py`, `fig_case_study_ood_100.py`, `fig_kekule_explainer.py`, `fig_schematics_sec2.py`, `fig_stage1_schematic.py`: Figure generation scripts.
    - `notebooks/inverse_design/model_a_walkthrough.ipynb`: Interactive walkthrough notebook for classifier-free device flow inference.

---

## 3. Data Generation Pipelines

### Hexagonal Half-Band Parent (`hexagonal_parent_v1`)
Stored under `$TRANSMISSION_DATA/_generated/hexagonal_parent_v1/`:
- **Site Types**: C (triangular), H (honeycomb), K (kagome). 7 discrete patterns: `C`, `H`, `K`, `C+H`, `C+K`, `H+K`, `C+H+K` (156 lead-gauge states / 74 gauge-free physical families).
- **Hopping Shells**: Identified strictly by `(type pair, distance)`.
- **Edge & Width**: Zigzag and Armchair edges; ribbon widths $w \in [4, 22]$ cells; device lengths scaled to $\sim 2,000$ atoms.
- **Disorder**: Random on-site shifts on active atoms with $V = 0.5\,s$.
- **Rejection Rules**: (1) Invisible active type ($< 1\%$ bulk band weight in $[0, 8.3]\,\text{eV}$), (2) zero clean channels across the grid, (3) fewer than 10 non-zero disordered channels after rounding.
- **Milestone Steps**: Steps 1–8 completed (600,000 draws total; `full_step1_report.json` to `full_step8_report.json`).
- **Split Rule**: Strict seed split (`index % 20 < 18` train [540,000], `18` validation [30,000], `19` test [30,000]). **Never tune on test!**

### Unified Full-Band Hexagonal + Tetragonal (`v1`, `v2`), Censored Windows, OOD Widths & Flow Caches
- **Unified Full-Band `v1` (`unified_fullband_v1`)**: Full-band (`[E_bot, E_top]`, 512-bin) simulation spanning hexagonal (`p6mm`, 7 patterns, 74 families) and tetragonal (`p4mm`: `{S, L, P}`, 5 patterns, 44 families = 118 gauge-free families) at widths $w \in [4, 22]$ and $\sim 2,000$-atom variable cell lengths.
- **Unified Full-Band `v2` (`unified_fullband_v2`)**: Fixed `n_cells = 100` unit cells across all 118 families, extended widths $w \in [4, 50]$ (`5,546` `(family, width)` geometries), raised conductance ceiling `CAP_G0_V2 = 320.0`, optical-depth-calibrated log-uniform $c \in [0.001, 0.05]$ storing exact realized `density = n_imp / active_atoms`, accelerated exact Caroli RGF (`fast_caroli_spectrum`), orthogonal `index % 20` split with `50/50` Hex/Tet parity, and optional `--enrich-multiorb` conditional multi-orbital `train_only` shards (`HK, CK, CH, CHK, SL, SLP` excluded from `iid_train`, `val`, and locked `test`).
- **Fixed Censored Window (`unified_window_pm2ev_v2`)**: Derived from `unified_fullband_v2` via `scripts/data/slice_unified_window.py` onto $E \in [-2.0, +2.0]\,\text{eV}$ (`512` bins) using monotone shape-preserving PCHIP resampling (`to_input_fixed_window`) and active conducting-channel observability filtering.
- **Out-of-Support Width Suite (`unified_ood_widths_100perfam`)**: Generated via `scripts/generate/generate_ood_widths_100perfam.py` across all 118 families (`100` devices per family at unseen narrow widths $w \in \{2, 3\}$ and unseen wide widths $w \in [51, 64]$, strictly disjoint from both `v1` and `v2` width grids, with disorder seeds $\ge 8,000,000$).
- **Multi-Source Flow Caches**: `scripts/build/build_joint_cache.py` (`derived/joint_flow_v1_cache/`) and `scripts/build/build_universal_cache.py` (`derived/universal_flow_v2_cache/`) unify stored parent and material-cloud datasets into memory-mapped arrays with strict configuration-seed splits for conditional flow matching.

---

## 4. Model Progression

The models and studies in order; what each one scored is recorded in [`LOGBOOK.md`](../LOGBOOK.md) under the entry named.

| Model / Experiment | Encoder Backbone | Input Transformation | LOGBOOK | What changed |
| :--- | :--- | :--- | :--- | :--- |
| **`model_v1`** | CNN | Log-scaled (`v4`) | `INV-TRAIN`, `INV-CAL`, `INV-STEP1`, `INV-PROBE` | Initial model; calibration gate, step-1 baseline and latent probes |
| **`model_v1_linear`** | CNN | Linear $T$ (clipped/rounded) | `INV-LINEAR` | Linear spectrum instead of log |
| **`model_v2_depth`** | CNN + 1 conv | Linear $T$ | `INV-DEPTH` | One extra stride-1 conv block |
| **`model_v2_depth_bandtop`** | **CNN + 1 conv** | **Band-top resampled** | `INV-BANDTOP` | Spectrum resampled to its own band top, plus the band top as an extra value; the reference recipe |
| **MLP Suite** | MLP (base, deep, wide, ...) | Linear, Log, Band-top | `INV-MLP` | Fully connected encoder instead of the CNN |
| **Denoising AE** | Pretrained `ae_cnn` | Band-top | `INV-AE` | Encoder pretrained as a denoising autoencoder, fine-tuned or frozen |
| **Pooling Suite** | Global average vs spectral | Band-top | `INV-POOL` | Pooling before the encoder's Linear layer |
| Other early runs | CNN | Log | `INV-NOGN`, `INV-SCHED` | Encoder without GroupNorm; AdamW weight decay with a plateau schedule |

### Experiments Since the Table Above

Questions and where each run lives; outcomes are recorded in [`LOGBOOK.md`](../LOGBOOK.md) under the entry named.

| LOGBOOK entry | Question / Architecture | Runs |
| :--- | :--- | :--- |
| `INV-600K` | The reference recipe retrained on the full 600,000 draws. | `model_v2_depth_bandtop_600k` |
| `INV-REWARD-1` | Does fine-tuning with a truth reward (label or physics cost) improve the classifier and flow? | `model_v3_reward_*`, `model_v3_more_ce`, `reward_sweep/` |
| `INV-AL-0` | Set-up of the training-time active-learning loop: controls (training-seed spread, 450k learning-curve point) and the round-1 proposal. | `model_v2_depth_bandtop_600k_seed1`, `_450k`, `active/` |
| `INV-EMBED` | Does a wider encoder output (832 or 256 instead of 128) help both heads? | `..._600k_embed832`, `..._600k_embed256` |
| `INV-PATTERN-1`, `INV-PATTERN-2` | Lattice-type-only 7-way classifier and regularisation sweep (dropout, weight decay, label smoothing, input noise). | `pattern_v1`, `pattern_v2_*` |
| `INV-NOCHK` | Retraining without C+H+K lattices vs. masking C+H+K in the existing model. | `..._600k_nochk`, `nochk/` |
| `INV-GAP-CLOSE`, `INV-CLOSE`, `INV-REAL`, `INV-SCALE`, `INV-SCALE2`, `INV-NEAR`, `INV-NEAR-2` | Seed ensembling, modal medoid clustering, posterior-guided refinement, band-top scale coordinate, distillation, closeness scoreboards, realism criterion, and near-material data. | `ensemble_compare/`, `closeness/`, `closeness_known/`, `closeness_near/`, `scale/`, `near/` |
| `INV-EXPLORE-1`, `INV-JUDGE-1` | Lookup + proposer + forward surrogate Judge (`arch="mlp"`) and active exploration campaigns on benchmark and future targets. | `judge_plain_seed*`, `judge_clean_seed*`, `explore/` |
| `INV-FLOW-RR-1`, `INV-CONV52-1` | Flow-guided state re-ranker and `Conv52Pool1d` + `amp_bypass` encoder with 4-teacher distillation (`conv52distil`). | `flow_rerank/`, `model_v2_conv52_amp_600k_nochk_*`, `conv52_nochk/` |
| `REVIEW-1`, `BASENOCUT` | Critical deconfounding audit (`basenocut_benchmark`) of exploration cut-offs and schedules. | `review/`, `explore/answers_basenocut_benchmark.npz` |
| `INV-JUDGE-2` | Physical-eV + 1D-Conv FiLM forward surrogate (`JudgeModel(arch="physconv")`). | `judge_physconv_seed0`, `judge_physconv_seed1`, `judge_physconv/` |
| `INV-STRUCT-1`, `INV-STRUCT-2`, `INV-EXPLORE-3`, `INV-STRUCT-1-TEST` | Three-stage physics-factored structural pipeline (`StaircaseDeconvolver`, `GeometryModel` over 74 gauge-free families + ordinal width, `HamiltonianFlowModel`, `ConcentrationModel`), 1D Bloch unitarity / Hellmann-Feynman refinement (`bloch_torch.py`), and locked test-split evaluation on hexagonal half-band and square-strip spectra. | `structural_v1_120k/`, `structural_v1_600k/`, `legacy_conv52_all7_120k/` |
| `INV-STRUCT-3`, `INV-STRUCT-3b` | Unified full-band (`[E_bot, E_top]`, 512-bin) 3-stage pipeline across hexagonal (`74` families) + tetragonal (`44` families) lattices with Mondrian split-conformal calibration. | `unified_fullband_120k/` |
| `JOINT-FLOW-1`, `JOINT-FLOW-3`, `JOINT-FLOW-4` | Classifier-free 40D/42D conditional flow matching (`joint_flow.py`: Model A domain-agnostic with 32-zone dilated context, deformable 1D spectral queries, and dual log-linear widths vs. Model B physics-informed). | `joint_flow_pilot_20k/`, `joint_flow_v1/`, `joint_flow_v2/`, `joint_flow_v3/` |
| `JOINT-FLOW-2` | Phase-2 universal lattice-agnostic 25D conditional flow matching (`universal_flow.py`) across multi-crystal and multi-orbital datasets. | `universal_flow_v2/` |
| `GRAPHENE-100` | Single-trace mesoscopic tomography and statistical cohort benchmarks on graphene nanoribbons (`eval_100_graphene_configs.py`, `test_new_graphene_model_a.py`). | `new_graphene_model_a_test/` |
| `DESIGN-1`, `DESIGN-2`, `DESIGN-3`, `CASE-OOD-100` | Design-by-inversion and out-of-universe test suites for the classifier-free device flow (unseen 2D ribbons + SQLite/CSV database export, wide ribbons, 1D chains/ladders, and out-of-universe 2D nanoribbons). | `design_test_unseen_100/`, `design_test_wide_ribbons/`, `ood_chain_test/`, `case_study_ood_100/` |
| `MISFIT-BOWL` | Local 2D phase-space misfit bowls, piecewise parabolic curvature $\kappa$, water-level depth cutoffs, and seed-noise-calibrated Boltzmann material counts (`misfit_bowl.py`). | `misfit_bowl/` |
| `UNIFIED-FB-V2-PILOT-20K`, `UNIFIED-FB-V2-MULTIORB-32K`, `UNIFIED-FULLBAND-V2` | Fixed-length (`L = 100` cells), wide-ribbon (`w ∈ [4, 50]`, `CAP_G0_V2 = 320.0`), optical-depth-calibrated unified full-band `v2` dataset via accelerated exact Caroli RGF (`fast_caroli_spectrum`), targeted multi-orbital `train_only` enrichment shards, Stage-1 pattern inverse-propensity weighting (`stage1_pattern_ipw`), and single-touch locked `test` evaluation. | `unified_fullband_v2_pilot_20k/`, `unified_fullband_v2_multiorb_32k/` |
| `UNIFIED-WINDOW-PM2EV-32K` | Structural, Hamiltonian, and disorder identifiability under a fixed censored observation window (`E ∈ [-2.0, +2.0] eV`) using anti-leakage shape-preserving PCHIP resampling (`slice_unified_window.py`) and fresh `[-2, +2] eV` Caroli RGF verification. | `unified_window_pm2ev_v2_32k/` |
| `UNIFIED-OOD-WIDTHS-100PERFAM`, `JOINT-FLOW-OOD-WIDTHS-11800` | Out-of-support ribbon-width benchmark (`100` devices per family across all `118` families at `w ∈ {2, 3} ∪ [51, 64]`) comparing `v1`/`v2`/censored-window 3-stage structural pipelines (`eval_ood_widths_3models.py`) and pure classifier-free 40D joint device flows (`eval_ood_widths_flow_only.py`). | `ood_widths_100perfam_comparison/` |

---

## 5. Diagnostic Studies

### A. Candidate Clustering Review
- [`docs/superpowers/plans/2026-10-28-model-v1-review.md`](superpowers/plans/2026-10-28-model-v1-review.md) traces how much of the raw posterior samples' information reaches the candidate output of `candidates.py`, and lists the fixes.

### B. Ergodic Hypothesis & Spatial Disorder (`ERGO-1` in `LOGBOOK.md`)
- Correlation length and stationarity of spectrum fluctuations across atlas clouds (germanene, silicene, hBN, kagome), and how much of the parent data's variance the defects' spatial arrangement carries. Study files in `results/inverse_design/ergodic/`.

---

## 6. Quick-Start & Operations Cheat Sheet

### Environment Setup
```bash
pip install -e . --no-build-isolation --no-deps        # editable install (or export PYTHONPATH=src)
export TRANSMISSION_DATA=/path/to/data                 # or a symlink called data/ in the repo root
export OMP_NUM_THREADS=1
```

### Running Test Suite
```bash
# Run inverse design, structural pipeline, flow-matching, and misfit-bowl unit tests
python -m pytest tests/atlas/test_inverse_*.py tests/tbribbon/test_bloch_torch.py tests/tbribbon/test_tetragonal_and_fullband.py tests/test_joint_flow.py tests/test_universal_flow.py tests/test_ribbon_infer_cli.py tests/test_misfit_bowl.py -q
```

### Evaluating or Comparing Two-Head Models
```bash
# Statistical comparison on validation draws
python scripts/evaluate/compare_inverse.py \
    results/inverse_design/model_v2_depth \
    results/inverse_design/model_v2_depth_bandtop \
    --threads 8

# Lattice-type accuracy (add --drop-pattern CHK to exclude C+H+K)
python scripts/evaluate/eval_pattern.py --threads 16 --out results/inverse_design/pattern_v1/eval_pattern.json \
    results/inverse_design/model_v2_depth_bandtop_600k results/inverse_design/pattern_v1

# Spectrum-closeness scoreboard
python scripts/evaluate/eval_closeness.py results/inverse_design/model_v2_depth_bandtop_600k \
    results/inverse_design/model_v2_depth_bandtop_600k_distil --jobs 20 --threads 8
```

### Training Variants
```bash
# Two-head reference recipe
python scripts/build/train_inverse.py --input bandtop --extra-conv 1 --threads 16 --out results/inverse_design/<name>

# Unified full-band (v1 & v2) and censored-window 3-stage structural pipeline
python scripts/generate/generate_unified_fullband.py --help
python scripts/data/slice_unified_window.py --help
python scripts/build/train_unified_fullband.py --help
python scripts/evaluate/eval_unified_fullband.py --help

# Out-of-support ribbon-width generation and structural vs. flow benchmarks
python scripts/generate/generate_ood_widths_100perfam.py --help
python scripts/evaluate/eval_ood_widths_3models.py --help
python scripts/evaluate/eval_ood_widths_flow_only.py --help

# Classifier-free joint / universal conditional flow matching
python scripts/build/build_joint_cache.py --help
python scripts/build/train_joint_flow.py --help
python scripts/build/build_universal_cache.py --help
python scripts/build/train_universal_flow.py --help
```

### Running End-to-End Inference & Surrogate Exploration
```bash
# Full RGF-verified report for one target spectrum (two-head model + JudgeModel)
python scripts/evaluate/design_from_spectrum.py \
    --target /path/to/target_T.npy \
    --energies /path/to/energies_eV.npy \
    --model results/inverse_design/model_v2_depth_bandtop_600k_distil_scale/model.pt \
    --all-hosts \
    --judge results/inverse_design/judge_physconv_seed0 \
    --judge results/inverse_design/judge_physconv_seed1 \
    --out results/inverse_design/my_design_report.json

# Fast simulator-free 5-candidate search (--refine-mode cov|grad|hybrid)
python scripts/explore/answer.py \
    results/inverse_design/judge_physconv_seed0 \
    results/inverse_design/judge_physconv_seed1 \
    --proposer results/inverse_design/model_v2_conv52_amp_600k_nochk_distil_scale \
    --stratified --refine-mode hybrid --drop-pattern CHK \
    --set benchmark --out results/inverse_design/explore/answers_hybrid_benchmark.npz

# Unified classifier-free ribbon flow inference CLI
python scripts/explore/infer_ribbon_flow.py --help

# Local 2D misfit bowl & Boltzmann material count (fast JudgeModel or exact --mode rgf)
python scripts/explore/misfit_bowl.py \
    --val-row 0 \
    --judge results/inverse_design/judge_physconv_seed0 \
    --judge results/inverse_design/judge_physconv_seed1 \
    --out results/inverse_design/misfit_bowl/val0
python scripts/explore/misfit_bowl.py \
    --named hbn --mode rgf --n-materials 50 --rgf-seeds 4 \
    --out results/inverse_design/misfit_bowl/hbn_50_rgf
```

---

## 7. Architecture Milestones & Open Priorities

1. **Completed — Posterior-to-Recreation Gap Closure (`INV-GAP-CLOSE`)**:
   - Modal family/width medoid selection and active-slot 90% intervals (`candidates.py`), posterior-guided smoothed refinement with $w \pm 1$ fallback (`refine.py`, `design.py`), and `EnsembleInverseModel` seed ensembling (`model.py`).
2. **Completed — Dedicated Discrete Width Head & Decoupled Concentration (`INV-STRUCT-1..3b`, `INV-STRUCT-1-TEST`)**:
   - Ribbon width extracted into a family-conditioned heteroscedastic ordinal head (`GeometryModel`), and defect concentration decoupled into `ConcentrationModel` with Mondrian split-conformal intervals, extended to unified full-band hexagonal + tetragonal spectra.
3. **Completed — Classifier-Free Conditional Flow Matching (`JOINT-FLOW-1..4`)**:
   - Joint 40D/42D device flow (`joint_flow.py`) and lattice-agnostic 25D universal flow (`universal_flow.py`) trained on unified multi-source caches, with unified CLI (`scripts/explore/infer_ribbon_flow.py`).
4. **Completed — Local 2D Misfit Bowls & Boltzmann Material Selection (`MISFIT-BOWL`)**:
   - Signed radial physical-eV coordinates, piecewise parabolic curvature fitting, water-level cutoffs, and seed-noise-calibrated Boltzmann participation counts (`src/shazam/inverse/misfit_bowl.py`, `scripts/explore/misfit_bowl.py`).
5. **Completed — Wide-Ribbon `v2` Full-Band Pipeline, Censored-Window PCHIP Inversion & OOD-Width Benchmarks (`UNIFIED-FB-V2-*`, `UNIFIED-WINDOW-PM2EV-32K`, `UNIFIED-OOD-WIDTHS-100PERFAM`, `JOINT-FLOW-OOD-WIDTHS-11800`)**:
   - Accelerated exact Caroli RGF (`fast_caroli_spectrum`), fixed `L = 100`-cell wide-ribbon (`w ∈ [4, 50]`, `CAP_G0_V2 = 320.0`) schema with targeted multi-orbital `train_only` enrichment and Stage-1 pattern inverse-propensity weighting (`unified_models.py`), anti-leakage PCHIP fixed-window (`[-2, +2] eV`) pipeline (`slice_unified_window.py`), and out-of-support width (`w ∈ {2, 3} ∪ [51, 64]`) benchmarks across both 3-stage structural and classifier-free 40D joint flow pipelines.
6. **Open Roadmap (`WORK_TO_BE_DONE.md`) & Active Learning (On Hold)**:
   - Next phase-space, flow-unification, and realizability items—retraining classifier-free flows on wide `unified_fullband_v2` (`w ∈ [4, 50]`, `L = 100`), multi-window conditioning with censored-window isometry equivalence sets, local Jacobian $J^\top J$ sloppy-vs.-stiff analysis, weak-shell pruning, intrinsic Slater–Koster / thermal realizability filters, and Peierls flux / electrostatic gate knobs—are tracked in [`WORK_TO_BE_DONE.md`](../WORK_TO_BE_DONE.md).
   - The round-1 active-learning proposal is written (`results/inverse_design/active/cells_round1.json`); generating its 50,000 draws remains on hold (`results/inverse_design/active/run_round1.sh`).
