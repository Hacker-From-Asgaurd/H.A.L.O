# Phase 5 Experimental Protocol & Methodology Specification

**Project**: HALO / RA-HALO  
**Date**: October 2026  
**Artifact**: `reports/phase5/experiment_protocol.md`  
**Authors**: Scientific Methodology Review Team  

---

## 1. Executive Summary & Research Questions

This document specifies the scientific protocol, statistical methodology, and evaluation framework for assessing the **HALO (Horizon-Aware Load Optimizer)** baseline and the proposed **RA-HALO (Risk-Aware, Freshness-Aware Satellite Data Scheduling)** extension.

### Research Questions (RQs)
- **RQ1 (Downlink Link Stochasticity)**: Under uncertain and intermittent space-to-ground communication links (e.g., atmospheric rain fade, tracking interruptions, or antenna lock-loss), does scheduling data based on *marginal expected opportunity value* ($\Delta V_i$) achieve higher ground-delivered utility than deterministic heuristic schedulers?
- **RQ2 (Freshness vs. Stale Volume Trade-off)**: How does RA-HALO balance delivered data volume against Age of Information (AoI) and data staleness compared to pure Age-based (Freshness-Only / LIFO) and pure classification-based (Utility-Only) schedulers?
- **RQ3 (Storage Buffer Eviction Under Congestion)**: When onboard CubeSat storage is severely constrained ($100\text{ MB}$ vs $500\text{ MB}$ nominal), does risk-aware eviction based on future pass reachability preserve disaster-event imagery better than naive FIFO buffer eviction?
- **RQ4 (Computational Tractability & Optimality Gap)**: What is the computational cost of solving the discrete knapsack problem onboard a resource-constrained satellite processor, and how close does the integer DP knapsack solver come to the mathematical optimum established by an exact branch-and-bound solver?

---

## 2. Experimental Design & Factorial Matrix

### 2.1 Independent Variables
1. **Scheduling Policy ($\mathcal{P}$)**:
   - `fifo`: First-In, First-Out queueing.
   - `random`: Uniform stochastic candidate selection.
   - `classifier_only`: Greedy selection by static onboard CNN classification confidence.
   - `freshness_only`: Youngest-first (LIFO) scheduling strictly minimizing Age of Information.
   - `utility_only`: Static utility density without temporal freshness decay.
   - `edf`: Earliest Deadline First (deadline calculated as time until utility reaches expiry threshold $\theta=0.08$).
   - `halo_greedy`: Original HALO greedy value-density scheduling ($S_i / s_i$).
   - `halo_knapsack`: Original HALO 0/1 dynamic programming knapsack ($50\text{ KB}$ bins).
   - `ra_halo_greedy`: Proposed RA-HALO greedy scheduler using marginal opportunity value density ($\Delta V_i / s_i$).
   - `ra_halo_knapsack`: Proposed RA-HALO 0/1 knapsack using $\Delta V_i$.
   - `ra_halo_no_risk_eviction`: RA-HALO priority scheduling with naive storage manager eviction (ablation).
   - `ra_halo_deterministic_prior`: RA-HALO assuming deterministic channel priors under stochastic links (ablation).

2. **Operational Scenario Families ($\mathcal{S}$)**:
   - `nominal`: Nominal CubeSat configuration ($500\text{ MB}$ storage, $20\text{ Mbps}$ link, $95\text{-min}$ orbit, $45\text{s}$ capture).
   - `intermittent_downlink`: Stochastic links ($p_{\text{avail}}=0.75$, $p_{\text{tx}}=0.85$, $p_{\text{loss}}=0.15$).
   - `adverse_space_weather`: Severe rain fade attenuation ($[0.40, 0.75]$) and $70\%$ pass availability.
   - `storage_pressure_high`: Severely constrained buffer ($100\text{ MB}$ storage).
   - `storage_pressure_low`: Abundant buffer ($2000\text{ MB}$ storage).
   - `infrequent_contacts`: Sparse ground station passes ($180\text{-min}$ revisit interval).
   - `high_workload_burst`: High imaging rate ($15\text{s}$ capture interval, $3\times$ volume).

### 2.2 Controlled Variables & Strict Paired Equality
To eliminate confounding variance across algorithms:
- Every scheduler within a scenario-seed tuple receives the **exact same synthetic image stream**, identical image dimensions, capture timestamps, ground-truth labels, and injected alert timelines.
- Physical channel realizations (rain fade attenuation $\eta$, pass lock loss, and usable contact duration) are identically experienced by all competing policies.
- Feature extraction and neural network inference results are memoized per image to guarantee numerical identity across schedulers.

### 2.3 Sample Size & Statistical Power
- $N = 20$ independent, paired pseudorandom seeds per scenario ($20 \times 7 = 140$ scenario-seed configurations).
- A sample size of $N=20$ provides $>85\%$ statistical power at $\alpha=0.05$ to detect moderate-to-large paired effect sizes (Cohen's $d \ge 0.65$).

---

## 3. Evaluation Metrics

All metrics are recorded per pass and aggregated across the 24-hour mission:

1. **Delivered Ground Utility ($U_{\text{delivered}}$)**:
   $$U_{\text{delivered}} = \sum_{i \in \mathcal{D}} q_i \cdot m_i \cdot c_i \cdot B_i \cdot e^{-\lambda_k \Delta t_i}$$
   where $\Delta t_i$ is data age at reception, $B_i$ is active alert multiplier, and $\mathcal{D}$ is the set of successfully downlinked items.
2. **Stale Data Fraction ($\%$)**:
   $$\text{Stale Fraction} = \frac{\sum_{i \in \mathcal{D}_{\text{stale}}} s_i}{\sum_{i \in \mathcal{D}} s_i} \times 100\% \quad (\text{where } U_i < \theta)$$
3. **Useful Delivered Volume ($\text{MB}$)**:
   Total data volume transmitted that arrived with valid utility ($U_i \ge \theta$).
4. **Disaster Event Recall ($\%$)**:
   $$\text{Recall}_{\text{event}} = \frac{|\mathcal{D} \cap \mathcal{E}|}{|\mathcal{E}|} \times 100\%$$
   where $\mathcal{E}$ is the set of ground-truth disaster event images captured.
5. **Deadline Miss Rate ($\%$)**:
   Fraction of images that expired in the onboard queue or arrived at ground after their utility deadline.
6. **Execution Latency ($\text{ms}$)**:
   Wall-clock scheduler computation time per pass measured via `time.perf_counter()`.

---

## 4. Hypothesis Testing & Multiple Comparison Corrections

### 4.1 Paired Hypothesis Tests
For each scenario, paired differences $D_k = X_{A, k} - X_{B, k}$ are evaluated across the $N=20$ paired seeds:
1. **Paired Student's $t$-Test**:
   $$t = \frac{\bar{D}}{s_D / \sqrt{N}}, \quad \text{df} = N - 1$$
2. **Wilcoxon Signed-Rank Test**:
   Non-parametric counterpart assessing median differences without normality assumptions.
3. **Effect Size (Cohen's $d$)**:
   $$d = \frac{\bar{D}}{s_D}$$
   Interpreted as: $|d| < 0.2$ negligible, $0.2 \le |d| < 0.5$ small, $0.5 \le |d| < 0.8$ medium, $|d| \ge 0.8$ large.

### 4.2 Multiplicity Correction: Holm-Bonferroni Procedure
To control the Family-Wise Error Rate (FWER) across the family of hypothesis tests at overall significance $\alpha = 0.05$:
- Sort unadjusted $p$-values: $p_{(1)} \le p_{(2)} \le \dots \le p_{(M)}$.
- Adjusted threshold: $p_{(k)} \le \frac{\alpha}{M - k + 1}$.
- Enforce monotonicity: $p^{\text{adj}}_{(k)} = \max\left(p^{\text{adj}}_{(k-1)}, \min(1, p_{(k)} \cdot (M - k + 1))\right)$.

---

## 5. Toy Instance Reference Solver Protocol

To evaluate integer programming discretization artifacts:
- 50 synthetic scheduling instances with $N=15$ candidate images and capacity $D \in [8, 15]\text{ MB}$.
- Branch-and-bound exact solver (`reference_exact_solver`) establishes optimal objective $\text{OPT}$.
- Compare against integer DP knapsack with $10\text{ KB}$ bins and greedy density.
- Metric: Percentage Optimality Gap:
  $$\text{Gap}(\%) = \frac{\text{OPT} - U_{\text{alg}}}{\text{OPT}} \times 100\%$$
- Verification: Physical budget compliance ($\sum_{i \in \text{selected}} s_i \le D$) strictly checked.
