# Phase 4 Simulation Assumptions & Scenario Families

**Project**: HALO / RA-HALO  
**Date**: October 2026  
**Artifact**: `reports/phase4/simulation_assumptions.md`  

---

## 1. Orbital and Communication Architecture Assumptions

The simulation models a single store-and-forward Earth observation CubeSat operating in circular Low Earth Orbit (LEO) with polar inclination:

| Physical Parameter | Baseline Value | Units | Operational Justification |
| :--- | :---: | :---: | :--- |
| **Orbit Altitude** | $\sim 500$ | km | Standard Sun-Synchronous LEO orbit |
| **Orbit Period** | $95.0$ | minutes | Typical 15-orbit daily revisit geometry |
| **Mission Horizon** | $24.0$ | hours | Single operational cycle ($1,440$ minutes) |
| **Contact Passes** | $15$ | passes | Exactly one ground contact opportunity per orbit |
| **Pass Duration** | $10.0$ | minutes | Standard horizon-to-horizon contact mask ($>5^\circ$ elevation) |
| **Downlink Bandwidth** | $20.0$ | Mbps | High-rate X-band downlink transceiver |
| **Pass Byte Budget** | $80.0$ | MB | $83,886,080$ bytes usable per contact window |
| **Onboard Storage** | $500.0$ | MB | High-reliability flash storage buffer ($524,288,000$ bytes) |
| **Capture Rate** | $1$ frame / $45$s | Hz | 1,920 captures per 24 hours ($\approx 2,000 \text{ MB}$ raw volume) |
| **Oversubscription** | $2.5\times$ | ratio | Generated data ($2,000 \text{ MB}$) exceeds total downlink capacity ($1,200 \text{ MB}$) |

---

## 2. Standardized Scenario Families

To systematically evaluate algorithm performance across varied operational conditions, seven scenario families are implemented in [`src/scenarios.py`](file:///c:/Users/kanha/OneDrive/Documents/Desktop/HALO/src/scenarios.py):

### Scenario 1: `nominal` (Baseline Operating Point)
- Storage: 500 MB.
- Downlink: 20 Mbps, 80 MB/pass.
- Capture: 45 seconds.
- Channel: Deterministic ($p_{avail}=1.0, p_{tx}=1.0$).
- Purpose: Benchmarking standard operational efficiency.

### Scenario 2: `storage_pressure_high` (Congested Storage)
- Storage: Reduced to **100 MB** ($20\%$ of nominal).
- Oversubscription: Extreme ($20\times$ storage capacity generated daily).
- Purpose: Stresses onboard storage eviction algorithms, measuring ability to avoid dropping critical event frames during buffer overflow.

### Scenario 3: `storage_pressure_low` (Abundant Storage)
- Storage: Expanded to **2,000 MB** ($4\times$ nominal).
- Oversubscription: Storage buffer never overflows.
- Purpose: Tests whether schedulers still prioritize effectively when storage eviction pressure is completely absent.

### Scenario 4: `intermittent_downlink` (Stochastic Ground Link)
- Channel Mode: Stochastic.
- Pass Availability: $p_{avail} = 0.75$ ($25\%$ probability of missing station acquisition).
- Packet Completion: $p_{tx} = 0.85$ ($15\%$ packet error rate).
- Interruption: $p_{loss} = 0.15$ ($15\%$ chance of early tracking lock-loss).
- Purpose: Directly tests RA-HALO's core hypothesis—scheduling under delivery uncertainty.

### Scenario 5: `high_workload_burst` (High-Intensity Ingestion)
- Capture Interval: Reduced to **15.0 seconds** (3× nominal image generation rate).
- Total acquisitions: 5,760 frames / day ($\approx 6,000 \text{ MB}$).
- Purpose: Evaluates queue throughput scaling, sorting latency, and high-load starvation resistance.

### Scenario 6: `infrequent_contacts` (Sparse Ground Network)
- Contact Interval: Extended to **180.0 minutes** (3 hours between passes).
- Downlink Budget: Increased to **150.0 MB** per pass to preserve daily capacity.
- Purpose: Evaluates exponential freshness decay over long orbital gaps, testing whether aging prevents stale data delivery.

### Scenario 7: `adverse_space_weather` (Extreme Atmospheric Attenuation)
- Channel Mode: Stochastic.
- Pass Availability: $p_{avail} = 0.70$.
- Rain Fade Attenuation: Uniform $[0.40, 0.75]$ (effective rate drops to 8 - 15 Mbps).
- Interruption: $p_{loss} = 0.20$.
- Purpose: Tests risk-aware scheduler robustness under severely degraded physical transmission channels.
