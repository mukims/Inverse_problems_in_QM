# Work To Be Done — Inverse Design & Phase-Space Exploration

Living roadmap and research backlog for extending the inverse quantum transport pipeline (`src/shazam/inverse/` and `src/tbribbon/`; see [`docs/INVERSE_DESIGN_REPORT.md`](docs/INVERSE_DESIGN_REPORT.md) for current architecture and [`results/inverse_design/README.md`](results/inverse_design/README.md) for run indices).

---

## 1. Local Phase-Space Exploration Around Discovered Minima

When an inverse solver (`InverseModel`, `StructuralPipeline`, or `JointDeviceFlow`) lands on a single candidate host $\theta^*$ for a target $T(E)$ (including low/unusual transmission profiles that yield novel `C/H/K` or `S/L/P` Wyckoff combinations), treat $\theta^*$ as an anchor and systematically map its surrounding basin to give experimentalists a menu of options:

- [x] **2D Misfit Bowl, Curvature ($\kappa$), & Boltzmann Temperature ($\tau$) Selector (`src/shazam/inverse/misfit_bowl.py`, `scripts/explore/misfit_bowl.py`, `tests/test_misfit_bowl.py`)**
  - Sample $N \approx 100$ neighboring candidate hosts $\{\theta_1, \dots, \theta_N\}$ around the best host $\theta_0$ (via `explore.py` mutations, flow posterior draws, or local grid perturbations) and evaluate their misfits $M_i$ (fast via `JudgeModel` or exact via common-random-number RGF `OPT_SEEDS`).
  - **2D Misfit Bowl Plot ($M_i$ vs. Material Coordinate $x_i$):** Project neighbors onto signed physical eV distance $x_i$ (e.g., along the principal variation axis or Euclidean distance from `realism.physical_ev(theta_0)`) and fit the local parabola $M(x) \approx M_{\min} + \frac{1}{2}\kappa x^2$ (also flagging asymmetry or double-well structure).
  - **Depth Cutoff ("Water Level" $\Delta M$):** Select all candidate materials with $M_i \le M_{\min} + \Delta M$ (window width $\Delta x \approx \sqrt{2\Delta M / \kappa}$).
  - **Boltzmann Temperature Weighting ($\tau$) & Effective Material Count ($N_{\text{eff}}$):** Weight candidates by $p_i(\tau) \propto \exp(-(M_i - M_{\min})/\tau)$ and compute participation count $N_{\text{eff}}(\tau) = 1 / \sum_i p_i(\tau)^2$ across $\tau / m_0$ (using seed-to-seed noise `m0` from `closeness.py` as the natural unit of temperature).
- [ ] **Local Curvature / Sloppy-vs-Stiff Analysis (`judge.py`, `refine.py`, `bloch_torch.py`)**
  - Compute the local Jacobian $J = \partial \hat{T}(E) / \partial \theta_{\text{eV}}$ (via `JudgeModel` gradients and/or finite-difference RGF in `verify.py`) and eigendecompose $J^\top J$ around $\theta^*$.
  - **Flat / null directions ($\lambda \approx 0$):** Walk along these eigenvectors to harvest alternative parameter sets $(t_{ij}, \epsilon_i, w, c)$ that preserve $T(E)$ within seed-to-seed noise `m0` (`closeness.py`).
  - **Stiff directions ($\lambda \gg 0$):** Report which hoppings/on-site energies require tight experimental tolerances vs. which ones are forgiving.
- [ ] **Controlled Radius Sweeps & Shell Pruning (`explore.py`, `verify.py`)**
  - Sweep exploration radii $\|\Delta \theta_{\text{eV}}\| \le r$ around $\theta^*$ and record how $T(E)$ moves away from the target spectrum.
  - Check **bond/shell pruning boundaries**: test which weak hopping shells in `parent.py` / `tetragonal.py` can be zeroed out ($t_{\text{shell}} \to 0$) without leaving the `m0` closeness threshold, yielding simpler experimental blueprints.
- [ ] **Fabrication Tolerance Score**
  - Perturb physical eV parameters around $\theta^*$ ($\pm 1\%, 5\%, 10\%$) across fresh RGF seeds to rank candidate minima by experimental yield / robustness.

---

## 2. Beyond Catalogue Proximity: Intrinsic Physical Realizability (`realism.py`)

Currently, transport checks the clean-channel Landauer bound $T(E) \le C(E)$, and `src/shazam/inverse/realism.py` (`is_near_known`) only flags hosts within `REL_TOL = 0.10` / `ABS_TOL = 0.10` eV of the 6 catalogued hexagonal `NAMED` materials (assigning `distance = inf` to mixed Wyckoff patterns like `C+H`, `C+K`, `H+K`, `C+H+K` and uncatalogued `p4mm` hosts).

- [ ] **Distance-Decay Consistency (Harrison / Slater–Koster Scaling)**
  - Add an intrinsic realizability check in `realism.py` verifying that hopping magnitudes across shells `(type_pair, distance)` decay monotonically (exponentially or power-law) with bond length rather than inverting short- vs. long-range couplings.
- [ ] **Energy Scale & Thermal Visibility Bounds**
  - Check hopping dynamic range $|t_{\max}/t_{\min}|$ and compare the finest transmission features against room/cryogenic thermal broadening ($k_B T$) so solutions do not rely on unphysically tiny couplings.
- [ ] **Experimental Platform Suitability Tags**
  - Tag discovered hosts and their explored neighbors by which experimental platform can build them:
    - *Uniform-hopping / geometric hosts* $\to$ STM adatom lattices, photonic waveguide arrays, acoustic metamaterials.
    - *Tunable on-site / fixed-geometry hosts* $\to$ gate-defined quantum dot arrays.
    - *Sparse, discrete-bond hosts* $\to$ synthetic molecular/nanoribbon chemistry.

---

## 3. Future Physical Degrees of Freedom (`src/tbribbon/`)

*Parked for a later stage once local phase-space exploration around static real-hopping minima is complete.*

- [ ] **Magnetic Flux / Peierls Phases ($t_{ij} \to t_{ij} e^{i\phi_{ij}}$)**
  - Add Peierls phase factors in `tbribbon/parent.py`, `tetragonal.py`, `leads.py`, and `transport.py` parameterized by out-of-plane magnetic flux per unit cell $\Phi / \Phi_0$.
  - Explore how flux acts as an experimental substitute knob (e.g., achieving destructive interference / Aharonov–Bohm caging or band gaps in simpler geometries).
- [ ] **Electrostatic Gate Profiles ($\epsilon_i = \epsilon_{\text{site}} + e V_g(\mathbf{r}_i)$)**
  - Introduce smooth spatial gate profiles across the ribbon width/length (transverse electric field, split gates, or smooth potential wells) in `tbribbon/` as an *in-situ* experimental knob alongside static Wyckoff on-site energies.
- [ ] **Later Candidate Knobs (Optional)**
  - Spin-orbit coupling / Zeeman splitting ($2\times 2$ spin blocks; connects naturally to silicene/germanene/TMD physics).
  - Asymmetric / selective lead-contact coupling (`leads.py`).

---

## 4. Wide-Ribbon Flow Unification & Censored Energy-Window Extensions

Follow-ups motivated by the fixed-length wide-ribbon (`v2`), censored observation window, and out-of-support width (`w ∈ {2, 3} ∪ [51, 64]`) pipelines (`src/tbribbon/fullband_data.py`, `src/shazam/inverse/unified_models.py`, `src/shazam/inverse/joint_flow.py`):

- [ ] **Retrain Classifier-Free Device & Universal Flows on Wide `unified_fullband_v2` Support (`build_joint_cache.py`, `train_joint_flow.py`, `train_universal_flow.py`)**
  - Extend the unified multi-source flow cache with fixed-length (`L = 100` unit cells), wide-ribbon (`w ∈ [4, 50]`, `CAP_G0_V2 = 320.0`), multi-orbital-enriched `unified_fullband_v2` draws across all 12 hexagonal and tetragonal Wyckoff patterns so continuous ODE flows eliminate the legacy `w ≤ 22` width ceiling on multi-sublattice families while keeping sub-grid narrow-width extrapolation (`w < 4`).
- [ ] **Multi-Window Conditioning & Censored-Window Isometry Equivalence Sets (`slice_unified_window.py`, `fullband_data.py`, `joint_codec.py`)**
  - Train window-conditioned structural and flow models across randomized experimental energy windows $[E_{\min}, E_{\max}]$ using shape-preserving PCHIP resampling (`to_input_fixed_window`) and explicit left/right band-edge censoring indicators.
  - Detect and group **censored-window spectral isometries** (distinct crystal families or `(w, t)` scalings whose interior channel staircases coincide when band edges lie outside $[E_{\min}, E_{\max}]$) so inverse reports return the full equivalence class rather than an arbitrary single representative.
