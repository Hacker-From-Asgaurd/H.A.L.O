# Rapid Research Gap & Novelty Assessment: RA-HALO

**Date**: October 24, 2026  
**Artifact**: `reports/rapid_research_gap_assessment.md`  
**Evaluation Scope**: 10-Minute Research Finalization Audit  
**Author**: Independent Senior Machine Learning & Satellite Systems Reviewer  

---

## 1. Prior Art and Established Techniques

The domain of autonomous satellite data prioritization and downlink scheduling draws from three established literatures:

1. **Onboard Satellite Computer Vision**:
   - *Prior Art*: CloudScout [Giuffrida et al., IEEE TGRS 2020] deployed lightweight CNNs on the PhiSat-1 CubeSat for binary cloud filtering. Other missions use quantized MobileNet/SqueezeNet for onboard scene classification.
   - *Status*: Established technique. Deploying INT8 MobileNet on satellite imagery is engineering integration, not algorithmic research novelty.
2. **Age of Information (AoI) and Status Timeliness**:
   - *Prior Art*: Kaul et al. [INFOCOM 2012], Sun et al. [IEEE Trans. Inf. Theory 2017], and Kosta et al. [Foundations & Trends in Networking 2017] formulated AoI and non-linear age penalties for communication queues.
   - *Status*: Established theoretical framework. However, terrestrial AoI assumes stateless, homogeneous packets and unconstrained transmission, ignoring multi-megabyte imagery, semantic land-cover perishability, and discrete orbital pass dynamics.
3. **Earth Observation Mission Scheduling under Uncertainty**:
   - *Prior Art*: Wang et al. [IEEE TAES 2020] and Chen et al. [IEEE Systems Journal 2019] developed stochastic integer linear programming and metaheuristics for satellite observation scheduling under cloud uncertainty.
   - *Status*: Established. However, these systems solve *ground-planned observation targeting* (where to point the instrument), not *autonomous onboard post-capture buffer management, decay pruning, and downlink packing during contact pass failure*.

---

## 2. Proposed Research Contribution

**RA-HALO** proposes an autonomous, onboard scheduling and buffer management framework operating post-acquisition on stored imagery under uncertain LEO-to-ground contacts:
- **Core Mechanism 1: Marginal Opportunity Value ($\Delta V_i(t)$)**:
  $$\Delta V_i(t) = \max\left(0, \; \mathbb{E}[V_i(t_{\text{curr}})] - \gamma \cdot \mathbb{E}[V_i(t_{\text{next}})]\right)$$
  Quantifies the *value at risk* between downlinking in the current pass versus deferring to the next contact under atmospheric rain fade and lock-loss priors.
- **Core Mechanism 2: Survival-Guided Buffer Eviction ($\psi_i$)**:
  Evicts candidate frames whose projected utility at the next contact horizon drops below mission threshold $\theta$, preventing buffer drop cascades.
- **Core Mechanism 3: Protected Bounded-Wait Aging**:
  Prevents background environmental observation starvation while enforcing an indicator condition $\mathbf{1}[U_i \ge \theta]$ that strictly prevents reviving expired data.

---

## 3. Evidence Already Available vs. Evidence Missing

### Evidence Already Available:
- **Paired Stochastic Downlink Superiority**: Under intermittent contacts ($p_{\text{avail}}=0.75, p_{\text{loss}}=0.15$), RA-HALO Knapsack achieves $+0.4019$ higher utility per pass ($p=0.000158$, Cohen's $d=1.049$) across $N=20$ paired seeds (1,480 total simulation trials).
- **Adverse Weather Resilience**: Under severe rain fade ($\eta \in [0.4, 0.75]$), RA-HALO achieves $+0.7551$ utility gain ($p=3.0 \times 10^{-12}$, Cohen's $d=3.471$), doubling disaster event recall ($37.85\%$ vs $15.19\%$).
- **Knapsack Discretization Boundedness**: Verified against branch-and-bound reference solver on 50 instances ($0.416\%$ mean optimality gap, 0 constraint violations).

### Evidence Still Missing:
- **Real-World Multi-Spectral Image Validation**: The existing end-to-end mission simulation runs on synthetic procedural image streams. While EuroSAT dataset importing code is implemented, evaluation on real Sentinel-2 optical imagery remains offline/mock because the 2.0 GB dataset archive was not downloaded locally.
- **Flight Hardware In-Situ Verification**: Benchmarks reflect x86/x64 CPU execution. Physical deployment on radiation-hardened space processors (e.g., Vorago VA41630 or LEON4) remains future work.

---

## 4. Assessment of Proposed Direction: "Semantic Uncertainty under Distribution Shift"

The user prompt suggested evaluating:
> *"Decision-aware semantic uncertainty for satellite data scheduling under distribution shift."*

### Scientific Review & Decision:
1. **Overlap with Existing Conformal / Uncertainty Remote Sensing**: Conformal prediction for Earth observation classification (e.g., Angelopoulos & Bates 2021) and temperature-scaled Bayesian neural networks are actively published. Coupling uncertainty to knapsack scheduling is plausible, but claiming it as a validated novelty without empirical calibration on real out-of-distribution satellite imagery is scientifically indefensible.
2. **Feasibility in 10 Minutes**: Calibrating conformal prediction sets or temperature scaling requires validation splits on real multi-spectral datasets under atmospheric haze or sensor degradation. Attempting to generate a synthetic distribution shift, train a calibration layer, and claim a new research contribution in 10 minutes would directly violate Absolute Rules #4, #7, and #9.
3. **Verdict**: **DO NOT INTRODUCE AN UNTESTED NEW ALGORITHM**. Instead, focus on the defensible, empirically verified contribution: **Marginal Opportunity Value scheduling under stochastic contact uncertainty**, and correct the mathematical overstatement regarding deterministic equivalence.
