Theory and algorithms
=====================

Models and algorithms used in ARF, with their equations. The [README](../README.md) describes the workflow, the files and the inputs; it links to the sections below.

+ [EMST mixing model (`EMST_POPE`)](#emst-mixing-model-emst_pope): stochastic reactors
+ [Temperature update of the ANN chemistry step](#temperature-update-of-the-ann-chemistry-step)
+ [Renewal of the particles (`residence_time`)](#renewal-of-the-particles-residence_time)
+ [Element conservation of the ANN mass fractions (`yk_renormalization`)](#element-conservation-of-the-ann-mass-fractions-yk_renormalization)
+ [Hybrid ANN/CVODE model (`hybrid_ann_cvode`)](#hybrid-anncvode-model-hybrid_ann_cvode)
+ [Inactive states (`skip_inactive`)](#inactive-states-skip_inactive)
+ [Floor margin of the targets (`floor_margin`)](#floor-margin-of-the-targets-floor_margin)
+ [Rollout training](#rollout-training)
+ [Element projection in training](#element-projection-in-training)
+ [Loss weighting](#loss-weighting)
+ [Simulation error](#simulation-error)
+ [Speed-up benchmark](#speed-up-benchmark)

# EMST mixing model (`EMST_POPE`)

Model of S. Subramaniam & S.B. Pope, Combust. Flame 115 (1998) 487-514, translated from the Fortran implementation of Z. Ren, S. Subramaniam & S.B. Pope (2002, http://tcg.mae.cornell.edu/emst, `emst.f` and `emst_subs.f`), in `stochastic_reactors_data_gen/emst_pope.py`. It is applied at each time step $dt$ to the active particles (`ParticlesCloud._mix_emst_pope`), over the normalized time $\Delta s = dt / \tau$ ($\tau$: `mixing_time`).

**Variables.** The particles have compositions $f_{ij}$ ($Y_k$, $h_s$ and $Y_{c,u}$ are mixed), weights $w_i$ (`Mass`) and an age property $a_i$. The tree is built on the scaled compositions $g_{ij} = f_{ij} / f_j^{scale}$: as in the example of `emst.f`, $f^{scale} = 0.1$ for the mass fractions, and $h_s$ and $Y_{c,u}$ are not used for the tree ($f^{scale} = 10^{16}$). The variance function $VF = \sum_j \mathrm{var}(g_j)$ (weighted) decays as $\exp(-\Delta s)$ in expectation.

**Age property** (`Particle.emst_age`, internal to the model, not the age `Age` of `solutions.h5`): remaining time of the current state, in units of $\tau$; $a_i > 0$: the particle is mixing, $a_i < 0$: it is not. The durations of the states are uniform in $[0.0178, 0.3157]$ (mixing) and $[0.1666, 0.1667]$ (non-mixing). Initially, a particle is mixing with the probability $p_0 = \langle Z_1 \rangle / (\langle Z_0 \rangle + \langle Z_1 \rangle) \approx 0.5$, with an age drawn from the stationary distribution of the remaining time (density $\propto 1$ below the shortest duration, decreasing linearly to 0 at the longest). After mixing over $\Delta s$, $|a_i|$ decreases by $\Delta s$; a particle whose state ends switches to the other state with a new duration.

**Mixing step** (repeated until $\Delta s$ is mixed, each over at most $0.0178$, the shortest mixing duration):

1. *Tree particles*: the mixing particles, plus non-mixing ones (closest to the end of their state first, which then start mixing) until $p \ge VF / (2.5\, VF_T)$, with $p$ the weight fraction and $VF_T$ the variance function of the tree particles (the ensemble cannot decay more than 2.5 times faster than them).
2. *Tree*: Euclidean minimum spanning tree of the tree particles in the space of $g$ (Prim's algorithm). Edge $\nu$ gets the coefficient $B_\nu = 2 \min(W_\nu, 1 - W_\nu)$, $W_\nu$ the weight fraction of the tree on one side of the edge: edges in the middle of the tree mix more.
3. *Mixing* of the tree particles along the edges:

$$w_i \frac{d\phi_i}{ds} = -\alpha \sum_{\nu \ni i} B_\nu (\phi_i - \phi_{j_\nu})$$

   integrated by an implicit Euler step, $(\mathrm{diag}(w) + \eta L)\, \phi^{new} = \mathrm{diag}(w)\, \phi$, with $L$ the Laplacian of the tree weighted by $B$ and $\eta = \alpha\, \delta s$ (weighted means conserved).
4. *Amount of mixing*: $\eta$ is increased from its estimate $1.08\, \alpha_{est}\, \delta s$, $\alpha_{est} = VF / (2 \sum_\nu B_\nu |\Delta\phi_\nu|^2)$ (initial decay rate), until $VF(\eta) \le VF\, e^{-\delta s}$; then halved until no composition changes by more than 0.3 standard deviations. The time mixed is $\delta s_{done} = \ln(VF / VF(\eta))$; if it exceeds $\delta s$, the mixing is accepted with the probability $\delta s / \delta s_{done}$ (rejection method), so that the expected decay is right.
5. Ages incremented by $\delta s_{done}$.

When the range of the scaled compositions is below $4 \times 10^{-4}$ (or the largest variance below $10^{-12}$), the IEM model is used instead ($g \leftarrow g - (1 - e^{-\Delta s/2})(g - \langle g \rangle)$). Steps smaller than $10^{-6}$ are done by mixing over $2 \times 10^{-6}$, accepted with a probability.

# Temperature update of the ANN chemistry step

The networks predict the mass fractions only; the new temperature follows from the conservation of the mass enthalpy $h = \sum_k h_k(T) Y_k$ at constant pressure (`NNInference.temperature_after`, and `NN_manager._temperature_after` in rollout training). Linearized around $T(t)$:

$$T(t+dt) = T(t) - \frac{\sum_k h_k(T(t)) \left(Y_k(t+dt) - Y_k(t)\right)}{c_p(t)}, \qquad c_p(t) = \sum_k c_{p,k}(T(t))\, Y_k(t)$$

with $h_k$ [J/kg] and $c_{p,k}$ [J/kg/K] from the NASA polynomials of the mechanism, vectorized over the states (`utilities.species_h_cp`). This is first order in $\Delta T = T(t+dt) - T(t)$: $c_p$ is taken at $T(t)$ and with $Y_k(t)$, which is accurate when the temperature changes little over $dt$.

# Renewal of the particles (`residence_time`)

Without renewal the particles form a closed reactor: once all have burnt and mixed, only near-equilibrium states are added to the database. With `residence_time` $\tau_{res}$ (`ParticlesCloud._renew_particles`), the particles form a partially stirred reactor: from `renewal_start_time`, during each $dt$ each active particle returns to the state of its inlet with the probability

$$p = 1 - \exp(-dt / \tau_{res})$$

The residence times then follow an exponential distribution of mean $\tau_{res}$. Fresh gases keep mixing with hot products, so partially reacted states keep being produced, and a few old particles still sample slow chemistry in burnt gases. Particles are not selected by their state.

+ **Database pairs.** Renewal is done after mixing, so the pairs $X \to Y$ of the database, stored around the reaction step, stay pure chemistry.
+ **State of a renewed particle.** $h_s$, $P$, $Y_k$ and $Y_{c,u}$ of its inlet, mass 1; age 0; a new age property is drawn as at initialization with `EMST_POPE`. Its inlet keeps its share of the inflow: a hot inlet acts as a permanent pilot.
+ **Age.** The age $a$ of a particle (`Age` in `solutions.h5`) adds up $dt$ while it is active and is reset to 0 at renewal, also in a closed reactor. With renewal, its distribution tends to an exponential: after the step, the mean and the standard deviation of $a$ tend to about $\tau_{res}$ (for the mean, $dt / (e^{dt/\tau_{res}} - 1) \approx \tau_{res} - dt/2$). `StochDatabase.plot_age_time` plots their evolution.
+ **Choice of $\tau_{res}$.** If it is too short the reactor can blow out, if it is too long the particles are mostly burnt. It is compared to the mixing time and the chemical times.

# Element conservation of the ANN mass fractions (`yk_renormalization`)

The networks do not conserve the elements exactly: the predicted mass fractions $Y_k^*$ at $t+dt$ are corrected (`NNInference.advance`, before the temperature update, which then uses the corrected $Y_k$). The sum $\sum_k Y_k^*$ before correction is kept for the mass check of the hybrid mode. Species not predicted by the network (N2 without N chemistry) have $Y_k^* = Y_k(t)$.

**Clip.** Negative predictions are first clipped, $Y_k^* \leftarrow \max(Y_k^*, 0)$ (`transforms.clip_prediction`), as in CONVERGE (`sage_det.cpp`): the conservation errors of the hybrid mode, the correction and the temperature update all use the clipped prediction. It only acts with outputs on a linear or Box-Cox scale (with the logarithm, $Y_k^* = \exp(\cdot) > 0$). The clip adds a little of the elements of the clipped species; the corrections below remove it like any other imbalance, so the elements are still conserved exactly. Clipping before the correction also suits `3`: its correction is proportional to $Y_k$, and would push a negative $Y_k$ further down when an element is missing.

Notations, for the elements $A \in \{C, H, O, N\}$ and the species $k$ of the mechanism:

- $n_{A,k}$ number of atoms of $A$ in species $k$, $W_A$ and $W_k$ molar masses [kg/kmol], $a_{A,k} = n_{A,k} W_A / W_k$;
- $c_{A,k} = 1$ if species $k$ contains $A$ ($n_{A,k} > 0$), else 0;
- element mass fractions $Y_A = \sum_k a_{A,k} Y_k$, of the state at $t$: $Y_A(t)$, of the prediction: $Y_A^*$;
- imbalance of the prediction $\delta_A = Y_A^* - Y_A(t)$.

All corrections give $Y_A = Y_A(t)$ for the 4 elements, hence $\sum_k Y_k = \sum_A Y_A$ is also conserved (species made of C, H, O, N only).

**`0`**: no correction.

**`1`** (`enforce_elements_balance`): one species $s_A$ per element carries the whole imbalance,

$$Y_{s_A} \leftarrow Y_{s_A} - \frac{\delta_A}{a_{A,s_A}}$$

1. C with CO2 (only for states containing C), H with H2, N with N2: these species contain only one of C, H, N, so the three corrections are independent ($\delta_A$ of the prediction);
2. $Y_O$ is recomputed (CO2 changed it) and O is corrected with O2.

Exact and cheapest, but a minor carrier species takes the whole imbalance: with 1 % random errors on burnt H2/air gases at 1500 K, H2 ($Y_{H_2} \sim 10^{-7}$) becomes negative in about half of the lean states, O2 in about half of the rich ones.

**`2`** (`enforce_elements_balance_wan`): Wan *et al.*, Combust. Flame 220 (2020), Eqs. (7)-(8). The imbalance of $A$ is distributed on all the species containing $A$, in proportion to their mass fractions:

$$Y_k \leftarrow Y_k - \frac{Y_k}{Y_A}\, \delta_A = Y_k \frac{Y_A(t)}{Y_A} \quad \text{for } c_{A,k} = 1$$

i.e. a common rescaling of the species containing $A$ ($Y$ and $Y_A$ of the current corrected state).

1. For C, H, N in turn, rescale the species containing the element by $Y_A(t) / Y_A$ (factor 1 if $Y_A = 0$);
2. species containing several of C, H, N (NH3, CH4, ...) couple these corrections: step 1 is repeated until $|Y_A - Y_A(t)| \le 10^{-12}\, Y_A(t)$ for C, H, N (at most 50 passes; 2 are enough in practice, the coupling is of second order);
3. O is corrected with O2 only, as in the paper ($Y_{O_2} \leftarrow Y_{O_2} - \delta_O / a_{O,O_2}$).

C, H and N corrections are multiplications by positive factors (positivity kept), but the O correction has the drawback of `1` in rich mixtures, where O2 vanishes.

**`3`** (`enforce_elements_balance_wan_all`): extension of `2` to O. Each species is corrected in proportion to its mass fraction, with one multiplier $\mu_B$ per element it contains:

$$Y_k \leftarrow Y_k \Big(1 + \sum_B \mu_B\, c_{B,k}\Big)$$

The element mass fractions are linear in $Y$, so the conservation of the 4 elements gives a linear system for the 4 multipliers ($Y^*$ in $M$):

$$\sum_B M_{AB}\, \mu_B = -\delta_A, \qquad M_{AB} = \sum_k a_{A,k}\, Y_k^*\, c_{B,k}$$

1. build $M$ (4 x 4) and $\delta$ for each state;
2. elements absent from a state or from the mechanism ($M_{AA} = Y_A^* = 0$, e.g. C in H2/air): $\mu_A = 0$ (row and column of $M$ replaced by the identity, $\delta_A = 0$);
3. solve the systems of all states at once (`np.linalg.solve`), then apply the correction.

Exact in one step, without iterations. For a single element, $\mu_A = -\delta_A / Y_A^*$: Eq. (8) of Wan *et al.* Positivity holds if $1 + \sum_B \mu_B c_{B,k} > 0$, which is not guaranteed by the system but holds by far for small prediction errors: with 1 % random errors on burnt H2/air gases (lean to rich, 1000 to 1500 K), the factors stay within 0.95 to 1.05, also in rich mixtures where `2` makes O2 negative in about half of the states.

| Flag | Species carrying the correction | Exact | Positivity | Cost (NH3 mechanism, $10^5$ states, 1 % errors) |
|------|------|------|------|------|
| `1` | CO2, H2, N2, O2 | yes | no (minor carriers) | 0.5 µs/state |
| `2` | all species with C, H, N (rescaling); O2 for O | yes (iterated) | C, H, N yes; O2 no in rich mixtures | 2.5 µs/state |
| `3` | all species, for the 4 elements | yes (one solve) | in practice | 1.8 µs/state |

# Hybrid ANN/CVODE model (`hybrid_ann_cvode`)

C. Mehl & D. Aubagnac-Karkar, Phys. Fluids 35, 067115 (2023), https://doi.org/10.1063/5.0151026. The ANN is called for every state; its prediction $Y_k^*$ at $t+dt$ is rejected, and the state is integrated with CVODE instead, when an error proxy $\mathcal{P}$ exceeds a threshold $\epsilon$ (`hybrid_ann_cvode_tol`). The proxy is the error of the prediction on a conserved quantity, computed before the element correction (`yk_renormalization`), which would otherwise remove it (`use_cvode` and `NNInference.elements_error` in `NN_inference.py`):

+ `0`: no hybrid model, the ANN is always used.
+ `1`: error on the sum of the mass fractions (Eq. 10 of the paper):

$$\mathcal{P} = e_\Sigma = \left| \sum_{k=1}^{N_S} Y_k^* - 1 \right|$$

+ `2`: largest relative error on the element mass fractions (Eq. B1), over the elements $A \in \{C, H, O, N\}$ present in the state at $t$:

$$\mathcal{P} = e_e = \max_A \frac{\left| Y_A^* - Y_A^t \right|}{Y_A^t}, \qquad Y_A = \sum_k \frac{n_{A,k} W_A}{W_k} Y_k$$

As $\sum_k Y_k = \sum_A Y_A$, conserving every element conserves the sum of mass fractions, but not the reverse: $e_e$ detects errors that compensate in $e_\Sigma$. Elements absent at $t$ (e.g. C in H2/air) are not considered; species not predicted by the network (N2 without N chemistry) are unchanged, so their element (N) has no error.

In the paper (H2 ignition in 2-D turbulence), both criteria correlate with the error of the ANN and give the same behaviour, with different thresholds: $\epsilon \approx 2 \times 10^{-4}$ for $e_\Sigma$ and $20 \times 10^{-4}$ for $e_e$, which call CVODE during the ignition only. The paper retains $e_\Sigma$, slightly simpler. The ratio $\alpha$ of CVODE calls reduces the speed-up $A$ of the ANN as $A'/A = 1/(\alpha A + 1)$: the hybrid model is interesting when large ANN errors are localized in space or time. The threshold can be chosen a priori from the errors on the validation states.

**A priori check** (`NNTesting.hybrid_criteria_on_validation_set`, run with `validation_set`, as Fig. 12 of the paper). Each validation state of `training_data.h5` is advanced by one ANN step (with the element correction `yk_renormalization`, as in a simulation) and compared to its target in the database. The error of the step is the mean over the variables of the normalized differences, as the simulation error:

$$E = \frac{1}{N_S + 1} \left( \sum_{k=1}^{N_S} \frac{|f(Y_k^{NN}) - f(Y_k^{ref})|}{\sigma_k} + \frac{|T^{NN} - T^{ref}|}{\sigma_T} \right)$$

with $f$ the transform of the network inputs and $\sigma$ the standard deviations of the training inputs. The database targets contain only the species: $T^{ref}$ and $T^{NN}$ at $t+dt$ both follow from the enthalpy conservation from the state at $t$ (`NNInference.temperature_after`). $e_\Sigma$ and $e_e$ of the prediction (before element correction) are plotted against $E$ in `plots_validation/hybrid_e_sum.png` and `hybrid_e_elements.png`, colored by the temperature at $t$. The plot of the selected criterion shows `hybrid_ann_cvode_tol` and the fraction of states above it, i.e. the fraction $\alpha$ of CVODE calls expected on states like those of the database. A criterion is useful if large $E$ go with large proxies.

# Inactive states (`skip_inactive`)

Criterion `log` of the `skip_inactive` of OneDCombustion (`tools/skip_inactive.py`). A CFD code does not integrate the chemistry of a state whose change over $dt$ is negligible (fresh gas, burnt gas at equilibrium), so the ANN never sees these states: they can be removed from the learning database (`LearningDatabase.skip_inactive_points`) and are kept unchanged by the ANN in the tests (`skip_inactive` of `nn_testing.yaml`; the CVODE reference is not skipped).

The change over $dt$ is estimated by an explicit Euler step with the net production rates $\dot w_k$ [kmol/m³/s] of the state at $t$:

$$\Delta Y_k = \frac{|\dot w_k W_k| \, dt}{\rho}, \qquad \Delta T = \frac{|\sum_k h_k \dot w_k| \, dt}{\rho c_p}$$

A state is active if $\Delta T > 10^{-4}$ K or

$$\max_k \frac{\Delta Y_k}{\max(Y_k, Y_{floor})} > 10^{-3}, \qquad Y_{floor} = 10^{-20}$$

This is the relative change $|d \ln Y_k| = dt / \tau_k$, with $\tau_k = \rho Y_k / |\dot w_k W_k|$ the chemical time of species $k$: a state is integrated as soon as one species evolves on a time shorter than $1000\,dt$, however small its mass fraction. It sees the induction period of autoignition, where the radicals grow exponentially from near zero, which an absolute test on $\Delta Y_k$ freezes. It does not see slow chemistry such as NO in burnt gas ($\tau_k \gg 1000\,dt$).

In a multi-dt database, a point is removed if it is inactive at its largest $dt$ (its outputs at all $dt$ are stored together).

# Floor margin of the targets (`floor_margin`)

With the log transform and `output_omegas`, the input of species $k$ is $x_k = \ln\max(Y_k(t), Y_{thr})$, with $Y_{thr}$ the `threshold`, the target is $\Delta_k = \ln\max(Y_k(t+dt), Y_{thr}) - x_k$, and the ANN step gives $Y_k(t+dt) = \exp(x_k + \hat\Delta_k)$, clipped again to $Y_{thr}$ at the input of the next step.

A species that stays below the threshold (most trace species in burnt gases) has the target $\Delta_k = 0$. In an autonomous run, the floor then acts as a ratchet: a negative error of the network puts the species below $Y_{thr}$, and the clip of the next input erases it; a positive error puts it above $Y_{thr}$, and the next input keeps it. Even without bias, the species climbs off the floor, into states the database never had (trace species above the threshold in burnt gases), where the network can amplify it. Example (C2H5OH, Marinov, 0D ignition, $dt = 10^{-6}$ s): after ignition, C2H3 grows from $10^{-10}$ to $7 \cdot 10^{-3}$ in 170 steps; the element projection takes its carbon from CO, the endothermic C2H3 cools the gas, and the temperature becomes negative. Putting the species below the threshold back on the floor after each step keeps the same run within a few K of CVODE.

With `floor_margin` $m > 0$, the floor of the outputs is $m$ below the floor of the inputs:

$$\Delta_k = \ln\max(Y_k(t+dt), Y_{thr} e^{-m}) - \ln\max(Y_k(t), Y_{thr})$$

A species that stays below the threshold has the target $-m$: as long as the error of the network on it is smaller than $m$, the step puts it below $Y_{thr}$ and the clip of the next input puts it back on the floor, which becomes stable. Species that rise through the threshold (induction of autoignition) keep their targets; species that fall through it have their target lowered by at most $m$. $m$ must be larger than the error of the network on the floored species (about $10^{-2}$ per step in the example) and small compared to the standard deviation of their increments (0.1 to 0.3), which sets the output scaler; $m = 0.1$ is a factor $e^{-0.1} \approx 0.9$.

The inputs and the inference are unchanged (inference does not use the floor of the outputs). The element projection in training and the output standard deviations of processing rebuild the targets with the same floor.

The norm $\Omega$ of the scaled increments ([loss weighting](#loss-weighting)) is computed without the margin: otherwise every species staying at the floor adds $m/\sigma_k$ to it, and $\Omega$ is about the same for all points (C2H5OH example: 43 floored species with $m/\sigma_k \approx 0.8$ give $\log_{10}\Omega \approx 0.9$ from the 10 % to the 90 % quantile, against $-2.8$ to $0.45$ without margin). The increments without margin are recovered from the targets and the inputs, $\omega_k^0 = \max(\Delta_k, \ln Y_{thr} - x_k)$ (`transforms.increments_without_margin`), and give $\Omega$ for the per-point loss weights and the training diagnostics; $\Omega$ of processing (undersampling, plots) and testing uses the floor of the inputs. The scaling $\sigma_k$ stays the one of the targets. The per-species loss weights use the targets themselves, with the margin: a species staying at the floor has $|\omega_k|/\sigma_k = m/\sigma_k$, and the moderate weight $(m/\sigma_k + \varepsilon)^{-p}$, as an increment of this size.

# Rollout training

The network is usually trained on one step: from a true state at $t$, it predicts the state at $t+dt$. In a simulation it is applied on its own predictions, on states slightly different from the database. Rollout training (`rollout: true` in `dtb_processing.yaml`, `NN_manager._rollout_loss`) applies it $n$ times in a row during training, and the gradient goes through the whole chain.

**Database.** From each state of the database, `generate_multi_dt.py` with `time_step_type: rollout` integrates a constant-pressure reactor over $k\,dt$, $k = 1 \dots n$ (`rollout_dt`, `rollout_steps`): chemistry only, without mixing. Integrating from the initial state to $k\,dt$ gives the same trajectory as $k$ successive steps of $dt$.

**Chain.** Noting $\hat{Y}^{(0)} = Y(t)$ and $\hat{T}^{(0)} = T(t)$, at step $k$ the network input is built from $\hat{Y}^{(k-1)}$ and $\hat{T}^{(k-1)}$ exactly as at inference (`NNInference.advance`), and its output gives $\hat{Y}^{(k)}$. The temperature follows from the [conservation of enthalpy](#temperature-update-of-the-ann-chemistry-step), with the same formula as at inference, so that the network sees its own temperature errors:

$$\hat{T}^{(k)} = \hat{T}^{(k-1)} - \frac{\sum_i h_i(\hat{T}^{(k-1)}) \left( \hat{Y}_i^{(k)} - \hat{Y}_i^{(k-1)} \right)}{\sum_i c_{p,i}(\hat{T}^{(k-1)}) \, \hat{Y}_i^{(k-1)}}$$

N2, if not predicted, keeps its value at $t$ (`Y_N2_train`, `Y_N2_val` in `training_data.h5`); it only contributes to $c_p$. As at inference, $\hat{Y}^{(k)}$ is clipped to 0 (`NN_manager._physical_Yk`) before the temperature update and the next input; the loss below is on the network output, i.e. the prediction before this clip, so that negative predictions keep a gradient. No element correction is applied in the chain, unless the networks are trained with the [element projection](#element-projection-in-training).

**Loss.** The loss is on the error of the predicted state, for outputs as mass fractions or as differences. With $f$ the transform of the outputs, $Y_k(t + k\,dt)$ the reference (`Y_rollout_train`, `Y_rollout_val`: transformed, not scaled) and $\sigma$ the standard deviation of each output (`Yscaler`):

$$\mathcal{L} = \frac{1}{n} \sum_{k=1}^{n} \ell \left( \frac{f(\hat{Y}^{(k)}) - f(Y(t + k\,dt))}{\sigma} \right)$$

with $\ell$ the loss function (`loss`: MSE, L1 or Huber). With `output_omegas: true`, the network output is compared to the difference from the *predicted* state, $f(Y(t + k\,dt)) - f(\hat{Y}^{(k-1)})$, with the gradient of $\hat{Y}^{(k-1)}$. The errors accumulated over the previous steps therefore stay in the loss, as with `output_omegas: false`. Comparing it to the true increment $f(Y(t + k\,dt)) - f(Y(t + (k-1)\,dt))$ would only penalize the error made at each step, not its accumulation. For $n=1$, $\mathcal{L}$ is the usual loss. The validation loss, which selects the best model and drives `ReduceLROnPlateau`, is the same rollout loss; the conservation diagnostics of training stay on the first step. After training, the validation loss of each step $k$ with the best model is written in `training/cluster_<i>/rollout_val_loss_per_step.csv` and in the training log: it shows how the error grows along the chain.

**Increment target.** With `rollout_target: increment`, the target of step $k > 1$ is the true increment of the reference trajectory, $f(Y(t + k\,dt)) - f(Y(t + (k-1)\,dt))$, as in [Liu, Kronenburg and Zirwes, Appl. Energy Combust. Sci. 25, 100445 (2026)](https://doi.org/10.1016/j.jaecs.2025.100445) (needs `output_omegas: true`). With $e_k = f(\hat{Y}^{(k)}) - f(Y(t + k\,dt))$ the error of the state after $k$ steps, the loss of step $k$ is on $e_k - e_{k-1}$, the error added by this step, instead of $e_k$:

$$\mathcal{L} = \frac{1}{n} \sum_{k=1}^{n} \ell \left( \frac{e_k - e_{k-1}}{\sigma} \right), \qquad e_0 = 0$$

The first step is the usual loss in both cases. The inputs are still the predicted states and the gradient still goes through the chain, so the network is trained on states off the trajectory; but an error that persists after the step where it was made is no longer penalized, and the network is not pushed back towards the trajectory. The validation loss and `rollout_val_loss_per_step.csv` use the same target: compare a model with each target with the tests, not with their losses. Differences with the paper: their chain stays in the transformed space and the network also predicts the temperature increment, while ours goes back to $Y_k$ and updates $T$ from enthalpy conservation; their loss is the sum over the steps, ours the mean (a factor $n$ on the learning rate with MSE or L1).

**One-step start.** A chain of $n$ steps costs about $n$ times one step. With `rollout_start_epoch`, the training loss is on the first step only ($n = 1$, the usual loss) before this epoch, and on the $n$ steps after: the network first learns one step, and rollout then corrects its drift along the chains. The validation loss stays the rollout loss of the $n$ steps at all epochs, so the best model is selected on the same criterion. The learning rate schedule goes on through the switch: it should not be too small at `rollout_start_epoch`.

**Clusters.** Networks are trained one cluster at a time: a chain uses the network of the cluster of its initial state at all steps, even if the state moves to another cluster, while inference picks the cluster at each step.

**Limitation with Box-Cox.** Rollout is not validated with Box-Cox (`log_transform: 2`); with the logarithm, the inverse $\exp(y)$ is always valid and positive. The inverse Box-Cox is $Y = (\lambda y + 1)^{1/\lambda}$, and nothing keeps the network output above $y = -1/\lambda$, which corresponds to $Y = 0$. Below this limit the base $\lambda y + 1$ is negative:

+ If $1/\lambda$ is not an integer (e.g. $\lambda = 0.3$), $Y$ is NaN.
+ If $1/\lambda$ is an even integer (e.g. the default $\lambda = 0.1$), the result is valid but mirrored around the limit: $y = -11$ behaves like $y = -9$. The gradient of the next input with respect to the output changes sign, and large undershoots give non-physical values ($y = -25$ gives $Y \approx 58$).

At inference (numpy), `transforms.inverse` clips the base to 0, so $Y = 0$ below the limit. In training (torch) the base is not clipped: in rollout training it also enters the gradients and the temperature update, and limiting it there would have to use a small positive value and not 0: at $Y = 0$ the derivative of $Y^\lambda$ is infinite, and the gradient becomes NaN.

# Element projection in training

With `project_elements: true` in `learning` (`NN_manager._one_step_loss`, `tools/element_projection.py`), the correction `3` of [`yk_renormalization`](#element-conservation-of-the-ann-mass-fractions-yk_renormalization), noted $P$, is used in the training loss. It is not a layer of the network: the network still predicts the state $Y^*$ before correction, so the saved models and inference do not change. With $\ell$ the loss function, on scaled outputs:

$$\mathcal{L} = \ell\big(P(Y^*)\big) + \lambda\, \ell\big(Y^*\big), \qquad \lambda = \texttt{raw\_state\_loss\_weight}$$

$P(Y^*)$ is converted back to a network output (`transforms.Yk_to_output`) to be compared with the usual target, whatever the outputs (mass fractions or differences). As at inference, $Y^*$ is [clipped to 0](#element-conservation-of-the-ann-mass-fractions-yk_renormalization) before $P$ (`NN_manager._physical_Yk`); a species clipped there stays at 0 through $P$ and has no gradient in $\ell(P(Y^*))$, only in $\lambda\, \ell(Y^*)$. The mass fractions are clipped before the transform, as the network inputs: errors below `threshold` do not count, and species clipped in the term $\ell(P(Y^*))$ have no gradient. The gradient goes through the solution of the linear system of $P$. Without N chemistry, N is not considered: it is carried by N2, not predicted.

**Term $\lambda\, \ell(Y^*)$.** The true state conserves the elements, so both terms have the same minimum. With $\lambda = 0$, the loss barely controls the error of $Y^*$ along the directions removed by $P$ (common rescaling of the species containing an element): the conservation error of $Y^*$ can drift. It would make the correction larger and the error proxy of the [hybrid model](#hybrid-anncvode-model-hybrid_ann_cvode) less reliable, as this proxy is computed before correction. A very large $\lambda$ is the usual training, with the correction at inference only.

**Validation.** The validation loss (best model, `ReduceLROnPlateau`, per-step losses of rollouts) is $\ell(P(Y^*))$, the state used at inference. The conservation diagnostics of training (`mass_conservation.png`, `elements_conservation.png`) stay on $Y^*$ (clipped to 0): they show the drift, not the conservation of the corrected state, which is exact.

**Rollout.** The chain carries the projected state, and the temperature update uses it, as at inference with `yk_renormalization: 3`. Each step has the loss above.

**Inference.** Networks trained this way should be used with `yk_renormalization: 3`; `NNInference` prints a warning otherwise (legitimate for comparisons). The correction factors $1 + \sum_B \mu_B c_{B,k}$ can be far from 1 early in training, where positivity is not guaranteed; negative mass fractions are then clipped by the transform.

# Loss weighting

> **Work in progress.** The options, their defaults and this section may still change. Compare any weighted model with an unweighted one, both trained with several seeds (see the seed studies in the README), before using it.

**Why.** With `output_omegas: true` and `log_transform_Y: 1`, the target of species $k$ at point $i$ is the increment $\hat\omega_{ik} = \ln Y_k(t+dt) - \ln Y_k(t)$, scaled as $y_{ik} = (\hat\omega_{ik} - \mu_k)/\sigma_k$ ($\mu_k$, $\sigma_k$: mean and standard deviation of the cluster). If all species of a point have the same relative error $e_i$, the MSE loss of the point is

$$\sum_k \left(\frac{\hat\omega^{pred}_{ik} - \hat\omega^{ref}_{ik}}{\sigma_k}\right)^2 = e_i^2\, \Omega_i^2, \qquad \Omega_i^2 = \sum_k \left(\frac{\hat\omega^{ref}_{ik}}{\sigma_k}\right)^2$$

$\Omega_i$ is the norm of the scaled increments of the point ($\Omega = 0$: no change). For the same relative error, a point of the burnt gases ($\hat\omega \sim 10^{-4}$) counts about $10^6$ times less than a point of the reaction zone ($\hat\omega \sim 10^{-1}$). A small relative error on the increments of the burnt gases is harmless for one step, but it acts as a bias over thousands of steps, and the state relaxes to a false equilibrium (0D tests: `Temperature_stability.png`, `log_changes/`).

**Weights per point** (`loss_weighting_p` $= p > 0$; `tools/loss_weighting.py`, `NN_manager._loss_weights`). One weight per point, the same for all its species:

$$\mathcal{L} = \frac{1}{n\, K}\sum_{i,k} w_i\,(\hat y_{ik} - y_{ik})^2, \qquad w_i = \frac{(\Omega_i + \varepsilon)^{-p}}{\big\langle (\Omega + \varepsilon)^{-p} \big\rangle_{\text{train}}}$$

With $a_i = \|\hat y_i - y_i\|$ the absolute error of the point (units of $\sigma_k$) and $e_i = a_i/\Omega_i$ its relative error, the weighted loss of the point goes as $a_i^{\,2-p}\,e_i^{\,p}$ for $\Omega \gg \varepsilon$:

+ $p = 0$ (usual loss): price on the absolute error. The training flattens the absolute error over the decades of $\Omega$, and leaves a large relative error on the small increments;
+ $p = 2$: price on the relative error only;
+ $p = 1$: halfway; it is also the $p$ for which the same relative error gives the same contribution to the gradient.

The network has a finite capacity: the weights move accuracy from the reaction zone to the small increments, and a large $p$ or a small $\varepsilon$ can degrade the ignition.

$\varepsilon$ = `loss_weighting_eps` [-], in units of $\sigma_k$, bounds the weights: below $\varepsilon$ the price is on the absolute error again. Take it of the order of the error the network can reach, not of the smallest $\Omega$: points with large weights and an error they cannot reduce would take over the gradients. This level is the plateau at small $\Omega$ of the median absolute error in `ERROR_VS_OMEGA` (training log, see Diagnostics below) of a training without weights.

**Density factor** (`loss_weighting_q` $= q > 0$). The weights are multiplied by $\max(N_{\text{bin}(i)}, N_{\min})^{-q}$, with $N_{\text{bin}(i)}$ the number of training points of the cluster in the bin of $\log_{10}\max(\Omega_i, \varepsilon)$ of point $i$ (Freedman-Diaconis bins) and $N_{\min}$ = `loss_weighting_min_count`. The share of the loss of a bin then goes as $N_{\text{bin}}^{\,1-q}\,\Omega_{\text{bin}}^{\,2-p}$: $q = 1$ is equivalent, in expectation, to `undersample_Omega` (same number of points per bin of $\Omega$) without discarding points (inverse-frequency weighting: Yang et al., ICML 2021, https://arxiv.org/abs/2102.09554). $N_{\min}$ bounds the weights of rare bins, whose few points could be overfitted.

**Weights per species** (`loss_weighting_per_species: true`). $w_i$ assumes the same relative error for all species of a point, but in the burnt gases the relative increments of H2O and of the radicals differ by orders of magnitude. With this flag, each species has its own weight, from its own increment:

$$w_{ik} \propto \big(|\hat\omega_{ik}|/\sigma_k + \varepsilon\big)^{-p}\;\max\big(N_{\text{bin}_k(i)},\, N_{\min}\big)^{-q}$$

(bins computed for each species). The analysis above then holds for each species separately.

+ **Normalization** (`loss_weighting_normalization`). `species` (default): the weights of each species have a mean of 1, so each species keeps its share of the usual loss. `global`: mean of 1 over all species. With $p = 2$, $q = 0$, the loss then accepts the error $\varepsilon_a\sigma_k + \varepsilon_r|\hat\omega_{ik}|$ on every species, with $\varepsilon = \varepsilon_a/\varepsilon_r$, as the absolute and relative tolerances of an ODE solver; the species with mostly small increments (H2O in burnt gases) get a larger share of the loss, much larger for small $\varepsilon$. The two normalizations differ little for $\varepsilon \approx 1$.
+ **Zero crossings.** The increment of an intermediate species (H, O, OH, HO2, H2O2) crosses 0 at its peak, in the reaction zone, and is clipped at `threshold` where the species is absent: these points get weights up to $\varepsilon^{-p}$. Take $\varepsilon$ larger than with $\Omega$, and check the largest weight of each species in `LOSS_WEIGHTS` (training log, which also gives $\operatorname{median}|\hat\omega_k|/\sigma_k$ per species).

**Rollout.** With [rollout training](#rollout-training), all the steps of a rollout have the weight of its initial state, computed from the true increment of its first step: weights from the predicted states would change during training. The error of step $k$ is accumulated over $k$ steps, so the weights favour the drift of the chains that start from small increments (burnt gases).

**Implementation.** Weighted MSE only (computed as the MSE of $\sqrt{w}\,\hat y$ and $\sqrt{w}\,y$); with `project_elements`, both terms of the loss are weighted. Validation points use the normalization and bins of the training points. The best model is selected on the weighted validation loss; `val_loss_unweighted` is logged to compare models trained with different weights. The training prints the minimum and maximum weights and the effective fraction of points $(\sum w)^2 / (n \sum w^2)$ (1 for equal weights). Example: `scripts/H2_IGN_KERNEL_WEIGHTED_LOSS`.

**Diagnostics** (`ann_model_generation/training_diagnostics.py`, with `output_omegas: true`, on the validation points, for the model kept after training and at the epochs of `omega_diagnostics_epochs`; files listed in the README):

+ per decade $d$ of $\Omega$ (`ERROR_VS_OMEGA`): number of points, median absolute error $\|r_i\|$ ($r_i = \hat y_i - y_i$), median relative error $\|r_i\|/\Omega_i$, relative error of the decade $e_d = \sqrt{\sum_{i \in d}\|r_i\|^2 / \sum_{i \in d}\Omega_i^2}$, and share of the decade in the training loss of one step (loss as in training: type, element projection, weights; with rollout, first step only). Training is badly balanced if decades with a median relative error well above 1 have large weights: $\varepsilon$ should then be larger;
+ gradient shares (`tools/gradient_shares.py`, `GRADIENT_VS_OMEGA`, `GRADIENT_VS_PROGVAR`): with the loss split into bins $b$ of $\Omega$ or of progress variable, $L = \sum_b L_b$, the norm of the gradient $g_b = \partial L_b/\partial\theta$ of each bin and its cosine with the total gradient ($< 0$: the bin pulls against the update), and the cosines between bins (negative when two bins compete for the same parameters, e.g. burnt gases and reaction zone). With Adam, these give directions and conflicts, not the size of the steps.

# Uncertainty weighting

> **Work in progress, for tests only.** The option is kept to test the method: it is not validated and should not be used for production models. Open points: a single case tested (H2, one 0D ignition), selection of the best model on a validation loss whose weights change during training, interaction with rollout training and `project_elements` not tested. On `H2_IGN_KERNEL_UNCERTAINTY` (5 trainings, one 0D ignition test, `yk_renormalization: 3`), the median simulation error is 0.016 (0.007 to 0.020) against 0.027 (0.010 to 0.042) without the option, with 3 times less scatter between trainings, but the difference is not significant (rank test p ≈ 0.4).

The scaling of the outputs sets the weights of the species in the MSE loss: with residuals $r_{ik}$ scaled by the standard deviation $\sigma_k$ of output $k$, the weight of species $k$ is $1/\sigma_k^2$ in physical units, and in a lean H2/air database O2 takes most of the loss. With `uncertainty_weighting: true` (Kendall et al., CVPR 2018, [arXiv:1705.07115](https://arxiv.org/abs/1705.07115)), each output $k$ has a learnable log-variance $s_k$, trained with the network (Adam, same learning rate, $s_k = 0$ at the start):

$$\mathcal{L} = \frac{1}{n\,K}\sum_{i,k} e^{-s_k}\, r_{ik}^2 + \frac{1}{K}\sum_k s_k$$

For fixed network parameters, the minimum in $s_k$ is $e^{s_k} = \langle r_k^2 \rangle$, the MSE of output $k$: each output gets a weight inversely proportional to its own error, and the loss becomes, up to a constant, $\frac{1}{K}\sum_k \ln \langle r_k^2\rangle$, the mean of the logarithms of the MSEs of the outputs. It does not depend on the scaling $\sigma_k$ any more: a relative decrease of the error of any output lowers the loss by the same amount. The loss can be negative.

The validation loss (selection of the best model, `ReduceLROnPlateau`) is $\mathcal{L}$ with the current $s_k$; `val_loss_unweighted` is the usual MSE. The weights $e^{-s_k}$, normalized to a mean of 1, are logged every `val_every` epochs (`UNCERTAINTY_WEIGHTS`). In the H2 case they favour the species with small errors (H2O, H2, O2) and lower the radicals by factors of 5 to 100.

# Simulation error

The simulation error of a 0-D case $i$ run with time step $dt$ is the normalized error of Mehl & Aubagnac (variable time step ANN, eq. 6), following Chen et al. (Energy & Fuels 37, 2023):

$$\mathcal{E}_i(dt) = \frac{1}{N_i} \sum_{j=1}^{N_i} \frac{1}{N_S + 1} \left( \sum_{k=1}^{N_S} \frac{|f(Y_{k,j}^{NN}) - f(Y_{k,j}^{ref})|}{\sigma_k} + \frac{|T_j^{NN} - T_j^{ref}|}{\sigma_T} \right)$$

with $f$ the transform of the network inputs (log or Box-Cox), $N_S$ the number of species of the network (N2 excluded without N chemistry), $\sigma$ the standard deviations of the training inputs over all clusters, and $N_i$ the number of time steps of the simulation. Each 0-D simulation stops when the CVODE temperature is within `T_eq_tolerance` of the equilibrium (HP) temperature of the initial mixture and changes by less than `T_eq_tolerance` over the step (a rich mixture crosses the equilibrium temperature on the ignition front, before its overshoot), and the ANN is run for the same number of steps; `max_simulation_time` only caps the simulations that do not reach equilibrium (`equilibrium_reached: false`). $\mathcal{E}(dt)$, the mean of $\mathcal{E}_i$ over the simulations run with $dt$, is written in `simulation_errors_<case type>_by_dt.csv` and plotted in `simulation_errors_<case type>_by_dt.png` (mean with standard deviation bars, and box plot of $\mathcal{E}_i$ per $dt$). The contribution of each variable, $E_T$ (`E_T`) and $E_k$ (`E_<species>`), is the term of $\mathcal{E}_i$ of this variable averaged over the steps; $\mathcal{E}_i$ is their mean. It shows which species drive the error (`simulation_errors_<case type>_by_variable.png`). For the series with $\phi$ and $T_0$ (0-D ignition, 1-D premixed), $\mathcal{E}_i$ of each case is plotted in the $(T_0, \phi)$ plane, one panel per $dt$, with the failed cases as crosses (`simulation_errors_<case type>_T_phi.png`). For 1-D flames, $\mathcal{E}_i$ is a priori: each grid point of the converged flame (in `x_window`) is advanced by one step $dt$ with CVODE and with the ANN, and the sum over $j$ runs over these points instead of the time steps. It measures the error of one step, not its accumulation, so it is smaller than the 0-D error for the same network; it also decreases when the domain contains more points in fresh or burnt gases, hence `x_window`. `simulation_errors_<case type>_by_cluster.csv` gives, for each `dt` and cluster, the number of steps (0-D) or grid points (1-D) advanced by the network of the cluster, the mean and standard deviation of their error (mean over the variables of the normalized differences) and the mean of each variable. Cluster -1 gathers the steps done by CVODE in hybrid mode and the 1-D points below `T_threshold`. In 0-D the error of a step includes the error accumulated over the previous steps, possibly in other clusters; the 1-D errors (one step from the converged flame) are attributed to their cluster exactly.

# Speed-up benchmark

The speed-up benchmark (`speedup_benchmark`) draws states from the validation sets of `training_data.h5` and times `NNInference.advance` on batches of `batch_sizes` states (minimum over 3 calls, clustering not included as the clusters of the validation states are known) against CVODE with a new reactor for each state, as at each time step of a CFD code (time per state measured on `nb_states_cvode` states). `speedup_benchmark.csv` gives, for each batch size, the ANN time [s], the ANN and CVODE times per state [s] and the speed-up.
