# Inverse Design Results & Model Index

This directory holds checkpoints, evaluation metrics, logs, and diagnostic studies for the continuous tight-binding inverse design project (`src/shazam/inverse/`).

For full technical details, refer to:
- [`docs/INVERSE_DESIGN_REPORT.md`](../../docs/INVERSE_DESIGN_REPORT.md): Knowledge base: architecture, data, models and how to run them.
- [`docs/superpowers/specs/2026-10-23-inverse-design-design.md`](../../docs/superpowers/specs/2026-10-23-inverse-design-design.md): System architecture specification.
- [`docs/superpowers/plans/2026-10-28-model-v1-review.md`](../../docs/superpowers/plans/2026-10-28-model-v1-review.md): Detailed Round-1 code review and action plan.
- [`docs/inverse_design_explainer.html`](../../docs/inverse_design_explainer.html): Interactive visual explainer page.
- [`docs/superpowers/specs/2026-11-04-reward-finetuning-design.md`](../../docs/superpowers/specs/2026-11-04-reward-finetuning-design.md): Reward fine-tuning design (phases 1 and 2).
- [`docs/superpowers/specs/2026-11-04-active-learning-design.md`](../../docs/superpowers/specs/2026-11-04-active-learning-design.md): Training-time active-learning loop design.
- [`WORK_TO_BE_DONE.md`](../../WORK_TO_BE_DONE.md): Living roadmap for local phase-space exploration, intrinsic realizability and future physical degrees of freedom.
- [`LOGBOOK.md`](../../LOGBOOK.md): The record of every run's setup and outcome (entries `INV-*`, `REVIEW-1`, `BASENOCUT`, `JOINT-FLOW-*`, `GRAPHENE-100`, `DESIGN-*`, `CASE-OOD-100`, `MISFIT-BOWL`, `UNIFIED-FB-V2-*`, `UNIFIED-FULLBAND-V2`, `UNIFIED-WINDOW-PM2EV-32K`, `UNIFIED-OOD-WIDTHS-100PERFAM`, `JOINT-FLOW-OOD-WIDTHS-11800`, named in the tables below).

---

## Directory Overview

| Folder / File | Type | Description |
| :--- | :--- | :--- |
| **`model_v2_depth_bandtop/`**, `model_v2_depth_bandtop_s1/` | Model | **Reference recipe** (300k draws, seeds 0 and 1). CNN + 1 conv, band-top input. Retrained on 600k draws in `model_v2_depth_bandtop_600k/`. |
| `model_v2_depth/` | Model | CNN + 1 conv, linear input (`INV-DEPTH`). |
| `model_v1_linear/` | Model | Baseline CNN, linear input (`INV-LINEAR`). |
| `model_v1_nogn/`, `model_v1_sched/` | Exploration | Baseline CNN without GroupNorm and with AdamW + plateau schedule (`INV-NOGN`, `INV-SCHED`). |
| `model_v1/` | Model | Initial baseline CNN, log input (`v4`) (`INV-TRAIN`). Includes `report.md` and `host_capture/`. |
| `ae_cnn/` | Pretraining | Standalone denoising CNN spectrum autoencoder (`INV-AE`). |
| `ae_mlp/` | Pretraining | Standalone denoising MLP spectrum autoencoder. |
| `model_v3_cnn_ae_ft_s0/` | Model | CNN fine-tuned from `ae_cnn` initialization (seed 0). |
| `model_v3_cnn_ae_ft_s1/` | Model | CNN fine-tuned from `ae_cnn` initialization (seed 1). |
| `model_v3_cnn_ae_frozen_s0/` | Model | Diagnostic run with frozen autoencoder encoder. |
| `model_v2_mlp_*/` | Exploration | MLP encoder variations (`base`, `deep`, `wide`, `drop`, `log`, `bandtop`). |
| `ergodic/` | Study | Ergodic hypothesis and correlation length study across the atlas clouds (`ERGO-1`). |
| `model_v2_depth_bandtop_gap/`, `model_v2_depth_bandtop_spectral/` | Exploration | Pooling variants of the band-top CNN (`INV-POOL`). |
| `full_step1_report.json` to `full_step8_report.json` | Dataset Reports | Step reports documenting the growth of `hexagonal_parent_v1` from 75k to 600k draws. |
| `smoke_report.json` | Dataset Report | Preliminary 2,000-draw feasibility report (`INV-SMOKE`). |

## Runs Since November 2026

Folders only; what each run found is recorded in [`LOGBOOK.md`](../../LOGBOOK.md) under the entry named.

| Folder / File | Type | Description | LOGBOOK |
| :--- | :--- | :--- | :--- |
| `model_v2_depth_bandtop_600k/` | Model | The band-top CNN + 1 conv recipe trained on 600,000 draws (540,000 train / 30,000 val). Reference model for the runs below. | `INV-600K` |
| `model_v2_depth_bandtop_600k_seed1/` | Control | Same as `600k`, training seed 1: the training-seed spread. | `INV-AL-0` |
| `model_v2_depth_bandtop_450k/` | Control | Same recipe on 450,000 draws: a point on the passive-data learning curve. | `INV-AL-0` |
| `model_v2_depth_bandtop_600k_embed832/`, `..._embed256/` | Model | Encoder output (embedding read by both heads) widened from 128 to 832 and 256 (`--embed`). | `INV-EMBED` |
| `model_v2_depth_bandtop_600k_nochk/` | Model | Retrained without any C+H+K draw in train or val (`--drop-pattern CHK`); C+H+K states get no probability. | `INV-NOCHK` |
| `model_v3_reward_label/`, `model_v3_reward_physics/` | Model | Truth-reward fine-tuning, phase 1, label-cost and physics-cost arms. | `INV-REWARD-1` |
| `model_v3_more_ce/` | Control | Phase-1 control: the original loss trained as long. | `INV-REWARD-1` |
| `model_v4_simreward_pilot/`, `model_v4_simreward/` | Model | Phase 2, simulator-reward fine-tuning (GRPO style). Stopped with its `STOP` file; `checkpoint.pt` resumes it. | `INV-AL-0` |
| `reward_tables/`, `reward_sweep/`, `reward_compare/` | Study | Band-weight and truth-cost tables, the phase-1 settings sweep, and the reward-run comparison tables. | `INV-REWARD-1` |
| `active/` | Study | Active learning: controls evaluation and the round-1 proposal (`cells_round1.json`, `run_round1.sh`). Round-1 generation not started. | `INV-AL-0` |
| `embed/` | Study | Runner and live loss page for the embedding-width runs. | `INV-EMBED` |
| `pattern_v1/` | Model | Lattice-type-only classifier (`shazam.inverse.pattern`): the band-top CNN with a 7-way head (C, H, K, C+H, C+K, H+K, C+H+K), no state head or flow. | `INV-PATTERN-1` |
| `pattern_v2_drop/`, `pattern_v2_noise/`, `pattern_v2_all/` | Model | `pattern_v1` with regularisation: dropout + weight decay + label smoothing, input noise, and both. | `INV-PATTERN-2` |
| `pattern_v2/` | Study | Runner, evaluation and plotting scripts for the lattice-type models (`plot_loss.py`, `plot_chk_spectra.py`, `plot_pattern_by_width.py`). | `INV-PATTERN-2` |
| `nochk/` | Study | Runner and evaluation of the no-C+H+K model (`eval_pattern.py --drop-pattern CHK`). | `INV-NOCHK` |
| `model_v2_depth_bandtop_600k_scale/` | Model | The 600k recipe with the band-top scale coordinate (`--scale bandtop`): the flow models the band top over the energy scale. | `INV-SCALE` |
| `model_v2_depth_bandtop_600k_distil_scale/` | Model | The distilled recipe (teachers seeds 0-3, student seed 4) with the band-top scale coordinate. | `INV-SCALE2` |
| `scale/` | Study | Runners of those two models (`run.sh`, `run_distil.sh`), `scale_error.py`: scale, width and density precision of the flow with the true state fixed (no simulation), and `paired.py`: per-target comparisons from the scoreboard logs. | `INV-SCALE`, `INV-SCALE2` |
| `closeness_known/` | Study | The closeness scoreboard on 300 val targets near a known material (`eval_closeness.py --targets known`). | `INV-SCALE` |
| `near/` | Data run | Runner and log of the 48,000 training ribbons drawn from the prior within two tolerances of the six known materials (`generate_parent.py --near`); the data is `_generated/hexagonal_parent_near_v1` under `TRANSMISSION_DATA`. Also `run_train.sh` (training and scoring chain), `paired.py` (per-target comparisons on the three scoreboards) and `flow_near.py` (classifier and flow precision on the near-material val rows, no simulation). | `INV-NEAR` |
| `model_v2_depth_bandtop_600k_distil_scale_near/` | Model | The distilled band-top-scale recipe with the near-material train rows added unweighted (`train_inverse.py --add-data`; runner `near/run_train.sh`). | `INV-NEAR` |
| `model_v2_depth_bandtop_600k_near_seed0/` to `..._near_seed3/`, `model_v2_depth_bandtop_600k_near_distil_scale/` | Model | Four teachers of the plain 600k recipe trained with the near-material rows added, and the student distilled from them (band-top scale, same added rows); runner `near/run_teachers.sh`. | `INV-NEAR-2` |
| `similarity/` | Study | How to compare two transmissions: every energy point against averages over patches of 5, 10 and 20 points, on 300 targets re-simulated with new impurity placements (`simulate_repeats.py`, `compare_measures.py`, `example_page.py`); the lookup and the model under the 90% rule (`score_rule.py`, `rule.txt`); `NOTEPAD.md` holds parked ideas. | `INV-SIM-1`, `INV-SIM-2` |
| `judge_plain_seed0/`, `judge_plain_seed1/`, `judge_clean_seed0/`, `judge_clean_seed1/` | Model | Judges: device settings -> transmission on patches of 10 energy points (`shazam.inverse.judge`, `scripts/build/train_judge.py`); `clean` adds a head on the clean channel count as a training aid. | `INV-JUDGE-1` |
| `judge_curve_300k_seed0/`, `judge_curve_450k_seed0/` | Control | The plain judge trained on draws below 300,000 / 450,000: the judge's learning curve. | `INV-JUDGE-1` |
| `judge/` | Study | Runner of the judges (`run_stage1.sh`) and their stage-1 checks (`stage1_plain.*`, `stage1_clean.*`, `scripts/evaluate/eval_judge.py`); learning-curve checks `curve_*.txt`. | `INV-JUDGE-1` |
| `explore/` | Study | Learning during exploration (`docs/superpowers/specs/2026-11-14-learning-during-exploration-design.md`): runners `run_baseline.sh`, `run_basenocut.sh` (`REVIEW-1` Item 1), `run_campaign.sh K`, `run_target.sh`; live page `live.html?round=K` (simulation progress and the retrained judges' loss and val pass against the previous judges, served from this folder); answer lists `answers_<arm>_<set>.npz` (`scripts/explore/answer.py`, `per_target.py`), scored files `<arm>_<set>.npz` and `board.{txt,json}` (`board_70.{txt,json}` for `--rule-level 0.70`, `scripts/evaluate/eval_rule.py`), campaign devices `campaign_r<K>_devices.npz`, the stop checks (`stop_check*.json`; round 2 on with C+H+K left out, `DROP=CHK`), the fine-tune check `finetune_check.py` (`finetune_check.{txt,json}`, `finetune_check_lr1e-4/`), per-target answers `target_answers/`. New ribbons live under `TRANSMISSION_DATA/_generated/hexagonal_explore_campaign_r<K>` and `hexagonal_explore_target`. | `INV-EXPLORE-1`, `REVIEW-1`, `BASENOCUT` |
| `judge_campaign_r<K>_seed<s>/`, `judge_target_final_seed<s>/` | Model | Judges retrained from scratch on the stored ribbons plus the campaign's rounds 1..K, or plus all of approach 2's ribbons (`train_judge.py --add-data`). | `INV-EXPLORE-1` |
| `closeness_near/` | Study | The closeness scoreboard on 300 val targets of the near-material data (hosts within two tolerances of a known material). | `INV-NEAR` |
| `ensemble_compare/` | Study | Full 30,000 validation draw benchmark comparing Seed 0, Seed 1, and the Seed 0 + Seed 1 Ensemble (`compare_reward_all.{txt,json}`). | `INV-GAP-CLOSE` |
| `model_v2_depth_bandtop_600k_seed2/`, `..._seed3/`, `ensemble_seeds/` | Model / Study | Additional 600k training seeds (seeds 2 and 3) and 2-, 3-, and 4-seed ensemble evaluation runners. | `INV-ENS` |
| `model_v2_depth_bandtop_600k_distil/`, `distil/` | Model / Study | Single-model student distilled from the 4-seed 600k teacher ensemble (`train_inverse.py --teacher`), plus regime breakdown scripts. | `INV-DISTIL` |
| `closeness/` | Study | Spectrum-closeness scoreboard (`scripts/evaluate/eval_closeness.py`): on 300 val targets, the misfit of each method's proposed hosts to the target in units of seed-to-seed noise, one fresh simulation per host; the true host (floor), the lookup baseline, the lookup over hosts near a known material, the 600k reference model and the distilled model (`closeness.{txt,json}`, `run.sh`). | `INV-CLOSE`, `INV-REAL` |
| `flow_rerank/` | Study / Model | Flow-guided cross-candidate re-ranker (`scripts/build/train_reranker.py`, `src/shazam/inverse/rerank.py`, `flow_features.py`) trained on 18,000 non-CHK validation rows (3,000 dev) using batched Top-K deterministic flow ODE latents and posterior covariances (`reranker.pt`, `report.{txt,json}`). | `INV-FLOW-RR-1` |
| `model_v2_conv52_amp_600k_nochk_scale/` | Model | Six-pattern (`CHK` dropped) `InverseModel` trained with `--input bandtop --scale bandtop --extra-conv 1 --pool conv52 --amp-bypass --schedule plateau --patience 12 --seed 0` (`model.pt`, `history.json`, `train.log`, `DONE`). | `INV-CONV52-1` |
| `model_v2_conv52_amp_600k_nochk_distil_scale/` | Model | Four-teacher distilled (`model_v2_depth_bandtop_600k{,_seed1..3}`, `alpha=0.7`, `T=2.0`, seed 4) six-pattern `conv52 + amp_bypass` `InverseModel` (`model.pt`, `history.json`, `train.log`, `DONE`). | `INV-CONV52-1` |
| `conv52_nochk/` | Study | Training/evaluation hub for six-pattern `conv52 + amp_bypass` (undistilled and 4-teacher distilled), flow re-rankers (`flow_rerank/`, `flow_rerank_distil/`), `eval_pattern*.txt`, `scale_error*.txt`, and 90% vs. 70% patch-10 simulation benchmarks (`run.sh`, `run_distil.sh`, `run_bench_90_70.sh`, `compare_90_70.py`, `benchmark_90_vs_70.{txt,json}`). | `INV-CONV52-1` |
| `review/` | Study | Checks behind the review of INV-ENS to INV-CONV52-1 (`review_checks.py` -> `review_checks.{txt,json}`; stored results only): noise ceiling at 0.90/0.80/0.70, lookup vs model passes, paired sign tests, equal-length lists, schedules. Report: `docs/reports/inverse_review_2026-11-16.html`. | `REVIEW-1` |
| `judge_physconv_seed0/`, `judge_physconv_seed1/` | Model | Physical-eV (`48` host features + `6` pattern/interface flags + `96` sinusoidal Fourier features) + FiLM-conditioned dilated 1D-Conv (`arch="physconv"`, `64` channels, dilations `(1, 2, 4, 8)`, MSE + `0.5 * L1` loss) forward `JudgeModel` checkpoints (`model.pt`, `history.json`, `DONE`). | `INV-JUDGE-2` |
| `judge_physconv/` | Study | Stage-1 evaluation (`stage1_seed0.{txt,json}`, `stage1_physconv.{txt,json}`) and pipeline orchestration (`run.sh`) for the `physconv` forward Judge and `physjudge` benchmark arm. | `INV-JUDGE-2` |
| `structural_v1_120k/`, `structural_v1_600k/`, `legacy_conv52_all7_120k/` | Model / Study | Three-stage physics-factored structural pipeline (`StaircaseDeconvolver`, `GeometryModel` over 74 gauge-free hexagonal families + ordinal width, `HamiltonianFlowModel`, `ConcentrationModel`), 1D Bloch unitarity refinement (`bloch_torch.py`), matched `conv52` 7-pattern control, and validation/test split evaluations (`scripts/build/train_{deconvolver,geometry,hamiltonian_flow}.py`, `scripts/evaluate/eval_structural_pipeline.py`). | `INV-STRUCT-1`, `INV-STRUCT-2`, `INV-EXPLORE-3`, `INV-STRUCT-1-TEST` |
| `unified_fullband_120k/` | Model / Study | Unified full-band (`[E_bot, E_top]`, 512-bin) 3-stage structural & Hamiltonian pipeline + Judge across hexagonal (`74` families) and tetragonal (`44` families) lattices with Mondrian conformal calibration (`scripts/build/train_unified_fullband.py`, `scripts/evaluate/eval_unified_fullband.py`). | `INV-STRUCT-3`, `INV-STRUCT-3b` |
| `joint_flow_pilot_20k/`, `joint_flow_v1/`, `joint_flow_v2/`, `joint_flow_v3/` | Model / Study | Classifier-free conditional flow matching (`src/shazam/inverse/joint_flow.py`, `scripts/build/train_joint_flow.py`, `scripts/evaluate/eval_joint_flow.py`) across Model A (domain-agnostic) and Model B (physics-informed) over the unified multi-source cache. | `JOINT-FLOW-1`, `JOINT-FLOW-3`, `JOINT-FLOW-4` |
| `universal_flow_v2/` | Model / Study | Phase-2 universal lattice-agnostic 25D conditional flow matching (`src/shazam/inverse/universal_flow.py`, `scripts/build/train_universal_flow.py`, `scripts/evaluate/eval_universal_flow.py`) across multi-crystal and multi-orbital datasets. | `JOINT-FLOW-2` |
| `design_test_unseen_100/`, `design_test_wide_ribbons/`, `ood_chain_test/`, `case_study_ood_100/`, `new_graphene_model_a_test/` | Study | Design-by-inversion, graphene tomography, and out-of-universe evaluation suites for the classifier-free device flow (`scripts/evaluate/design_test_*.py`, `ood_chain_test.py`, `case_study_ood_100.py`, `eval_100_graphene_configs.py`, `test_new_graphene_model_a.py`), including the SQLite/CSV database export in `design_test_unseen_100/database/`. | `GRAPHENE-100`, `DESIGN-1`–`DESIGN-3`, `CASE-OOD-100` |
| `misfit_bowl/` | Study | Local 2D phase-space misfit bowls, piecewise parabolic curvature fits, water-level depth cutoffs, and seed-noise-calibrated Boltzmann material counts around catalogued and mixed-Wyckoff hosts (`src/shazam/inverse/misfit_bowl.py`, `scripts/explore/misfit_bowl.py`). | `MISFIT-BOWL` |
| `unified_fullband_v2_pilot_20k/` | Model / Study | Fixed-length (`L = 100` unit cells), wide-ribbon (`w ∈ [4, 50]`, `CAP_G0_V2 = 320.0`), optical-depth-calibrated (`c ∈ [0.001, 0.05]`, exact realized density) unified full-band `v2` pilot pipeline across all 118 hexagonal and tetragonal families, generated with accelerated exact Caroli RGF (`fast_caroli_spectrum` in `src/tbribbon/fullband_data.py`). | `UNIFIED-FB-V2-PILOT-20K` |
| `unified_fullband_v2_multiorb_32k/` | Model / Study | Production unified full-band `v2` 3-stage structural & Hamiltonian pipeline + Judge trained with targeted multi-orbital `train_only` enrichment shards (`generate_unified_fullband.py --enrich-multiorb`) and Stage-1 pattern inverse-propensity weighting (`stage1_pattern_ipw` in `train_unified_fullband.py`), evaluated on validation and locked test splits (`eval_unified_fullband.py`). | `UNIFIED-FB-V2-MULTIORB-32K`, `UNIFIED-FULLBAND-V2` |
| `unified_window_pm2ev_v2_32k/` | Model / Study | Fixed censored observation window (`E ∈ [-2.0, +2.0] eV`, shape-preserving PCHIP resampling via `scripts/data/slice_unified_window.py`) 3-stage structural & Hamiltonian pipeline + Judge across all 118 families, with fresh `[-2, +2] eV` Caroli RGF verification (`eval_unified_fullband.py`). | `UNIFIED-WINDOW-PM2EV-32K` |
| `ood_widths_100perfam_comparison/` | Study | Out-of-support ribbon-width benchmark (`100` devices per family across all `118` families at `w ∈ {2, 3} ∪ [51, 64]`, generated by `scripts/generate/generate_ood_widths_100perfam.py`) comparing 3-stage structural pipelines (`v2` full-band, `v1` full-band, and `v2` `[-2, +2] eV` via `scripts/evaluate/eval_ood_widths_3models.py`) and pure classifier-free 40D joint device flows (`joint_flow_v3`, `joint_flow_v1`, `±2 eV`, and unclipped-conductance ablations via `scripts/evaluate/eval_ood_widths_flow_only.py`). | `UNIFIED-OOD-WIDTHS-100PERFAM`, `JOINT-FLOW-OOD-WIDTHS-11800` |
