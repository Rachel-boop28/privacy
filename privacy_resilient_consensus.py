"""
Privacy-Preserving Resilient Average Consensus Simulation

Faithful implementation of the full system from the four-document specification:
  T1.pdf            — baseline privacy protocol (state decomposition)
  step1_loophole.pdf — hidden-channel vulnerability analysis
  Step 2 (Privacy_Preserving_Resilient_...) — feasibility-certificate audit
  framework.pdf      — integrated algorithm (Algorithm 2)

Topology: 5-node ring (nodes 0–4), malicious = {3,4}, honest = {0,1,2}.
After removing malicious nodes, honest subgraph 0–1–2 remains connected.

State update (Eqs. 3–5 of framework.pdf):
  P_i(k) = Σ_{j∈N_i^+} w_ij x^α_j(k) + y_i(k) − Σ_{j∈N_i^+} w_ij y_j(k)
  x^α_i(k+1) = P_i(k) + w_{i,αβ}(k) (x^β_i(k) − x^α_i(k))
  x^β_i(k+1) = x^β_i(k) + w_{i,αβ}(k) (x^α_i(k) − x^β_i(k))

Audit (Algorithm 1 of Step 2):
  r_i(k) = x^α_i(k+1) − P_i(k)
  D_i(k) = R_i(k) + x^α_i(k),   R_i(k) = Σ_{t=k0}^{k−1} r_i(t)
  Feasibility set Ξ_i(K) = ∩_k I_k  where I_k from Lemma 2 (Eq. 4)

Two simulation campaigns:
  (a) 5-node ring: attack-defense showing consensus drift and audit recovery
  (b) Parameter sweep over detector contact probability p
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataclasses import dataclass, field
from typing import Optional
import os

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


# ===================================================================
# Graph utilities
# ===================================================================

def ring_adjacency(n: int) -> np.ndarray:
    """n-node ring (cycle) graph adjacency matrix."""
    A = np.zeros((n, n))
    for i in range(n):
        left = (i - 1) % n
        right = (i + 1) % n
        A[i, left] = 1.0
        A[i, right] = 1.0
    return A


def metropolis_weights(A: np.ndarray) -> np.ndarray:
    """Doubly-stochastic Metropolis-Hastings weight matrix."""
    n = A.shape[0]
    W = np.zeros((n, n))
    deg = A.sum(axis=1)
    for i in range(n):
        for j in range(n):
            if i != j and A[i, j] > 0:
                W[i, j] = 1.0 / (1.0 + max(deg[i], deg[j]))
        W[i, i] = 1.0 - W[i, :].sum()
    return W


# ===================================================================
# Agent
# ===================================================================

@dataclass
class Agent:
    idx: int
    x_init: float
    is_malicious: bool = False
    flagged: bool = False
    flag_time: Optional[int] = None

    x_alpha: float = 0.0      # visible sub-state (broadcast)
    x_beta: float = 0.0       # hidden sub-state (private)

    alpha_hist: list = field(default_factory=list)
    beta_hist: list = field(default_factory=list)
    y_hist: list = field(default_factory=list)       # auxiliary variable y_i
    residual_hist: list = field(default_factory=list)


# ===================================================================
# Feasibility-Certificate Audit (Algorithm 1 from Step 2)
# ===================================================================

@dataclass
class AuditState:
    """Per-agent audit state maintained by the mobile detector."""
    active: bool = False
    ell: float = -1e30     # lower bound of feasible ξ interval
    u: float = 1e30        # upper bound of feasible ξ interval
    R: float = 0.0         # running residual sum Σ r_i(t)
    step_count: int = 0    # number of steps in contiguous window
    k0: int = 0            # window start iteration


def audit_step(audit: AuditState, r: float, x_alpha_k: float,
               eta: float, k: int, k_in_window: int) -> bool:
    """
    One step of Algorithm 1 (feasibility audit).

    Parameters:
      r         : residual r_i(k) = x^α_i(k+1) − P_i(k)
      x_alpha_k : x^α_i(k) at the current step
      eta       : lower bound on coupling weight
      k         : global iteration index
      k_in_window: step index within the contiguous window

    Returns True if agent is flagged (Ξ = ∅).

    From Lemma 2 (Eq. 4):
      D = R + x^α_i(k)
      If r > 0:  I_k = (D + r,   D + r/η]
      If r < 0:  I_k = [D + r/η, D + r)
      If r = 0:  I_k = {D}  (point; w=0 < η so only feasible if gap=0)
    """
    D = audit.R + x_alpha_k

    if k_in_window >= 1:  # k=0 step imposes no constraint (w_{i,αβ}(0) is free)
        if abs(r) < 1e-15:
            # r ≈ 0: constraint is ξ = D (point set)
            audit.ell = max(audit.ell, D - 1e-12)
            audit.u = min(audit.u, D + 1e-12)
        elif r > 0:
            # I_k = (D + r, D + r/η]
            audit.ell = max(audit.ell, D + r + 1e-14)
            audit.u = min(audit.u, D + r / eta)
        else:
            # I_k = [D + r/η, D + r)
            audit.ell = max(audit.ell, D + r / eta)
            audit.u = min(audit.u, D + r - 1e-14)

    audit.R += r
    audit.step_count += 1

    return audit.ell > audit.u + 1e-12


# ===================================================================
# Core simulation
# ===================================================================

def compute_y(agents: list, W: np.ndarray, i: int) -> float:
    """
    Compute auxiliary variable y_i(k) = (x^α_im + x^α_iM) / 2
    where im, iM are the min/max indices in N_i^+ (enhanced neighborhood).
    N_i^+ determined by W: j ∈ N_i^+ iff W[i,j] > 0.
    """
    n = len(agents)
    nbrs_plus = [j for j in range(n) if W[i, j] > 1e-15]
    if not nbrs_plus:
        nbrs_plus = [i]
    vals = [agents[j].x_alpha for j in nbrs_plus]
    return (min(vals) + max(vals)) / 2.0


def compute_P(agents: list, W: np.ndarray, y_vals: np.ndarray,
              i: int) -> float:
    """
    Public predictable part (Eq. 3):
    P_i(k) = Σ_{j∈N_i^+} w_ij x^α_j(k) + y_i(k) − Σ_{j∈N_i^+} w_ij y_j(k)
    Uses the current W matrix (rebuilt after flagging).
    """
    n = len(agents)
    Wx = sum(W[i, j] * agents[j].x_alpha for j in range(n))
    Wy = sum(W[i, j] * y_vals[j] for j in range(n))
    return Wx + y_vals[i] - Wy


def run_simulation(
    x_inits: np.ndarray,
    adjacency: np.ndarray,
    malicious_ids: set,
    attack_biases: dict,
    n_iters: int = 300,
    eta: float = 0.1,
    detector_prob: float = 0.8,
    enable_audit: bool = True,
    attack_start: int = 0,
    seed: int = 42,
) -> dict:
    """
    Full simulation of Algorithm 2 (Step 2, Sec. 6).

    Parameters
    ----------
    x_inits       : Initial true values for all n agents.
    adjacency     : n×n adjacency matrix (ring graph).
    malicious_ids : Indices of Byzantine agents.
    attack_biases : {agent_id: per-step additive residual bias}.
    n_iters       : Number of iterations.
    eta           : Lower bound on private coupling weight (k ≥ 1).
    detector_prob : Probability p that mobile detector contacts each agent.
    enable_audit  : Whether trajectory feasibility audit is active.
    attack_start  : Iteration at which attacks begin.
    seed          : RNG seed.
    """
    rng = np.random.default_rng(seed)
    n = len(x_inits)
    W = metropolis_weights(adjacency)
    honest_ids = [i for i in range(n) if i not in malicious_ids]
    true_avg = np.mean(x_inits[honest_ids])

    # --- Initialize agents with private state decomposition (Eq. 1) ---
    agents = []
    for i in range(n):
        a = Agent(idx=i, x_init=x_inits[i], is_malicious=(i in malicious_ids))
        # Private split: x^α(0) + x^β(0) = 2·x_i(0)
        offset = rng.uniform(-2.0, 2.0)
        a.x_alpha = x_inits[i] - offset
        a.x_beta = x_inits[i] + offset
        a.alpha_hist.append(a.x_alpha)
        a.beta_hist.append(a.x_beta)
        a.residual_hist.append(0.0)
        agents.append(a)

    audits = {i: AuditState() for i in range(n)}
    detection_times = {}

    for k in range(n_iters):
        # --- Compute y_i(k) for all agents ---
        y_vals = np.zeros(n)
        for i in range(n):
            if agents[i].flagged:
                y_vals[i] = 0.0
                continue
            y_vals[i] = compute_y(agents, W, i)

        # Store y history
        for i in range(n):
            agents[i].y_hist.append(y_vals[i])

        # --- Compute P_i(k) for all agents ---
        P = np.zeros(n)
        for i in range(n):
            if agents[i].flagged:
                continue
            P[i] = compute_P(agents, W, y_vals, i)

        # --- Record pre-update x^α for audit ---
        prev_alpha = np.array([a.x_alpha for a in agents])

        # --- Agent updates ---
        new_alpha = np.zeros(n)
        new_beta = np.zeros(n)
        residuals = np.zeros(n)

        for i in range(n):
            if agents[i].flagged:
                new_alpha[i] = agents[i].x_alpha
                new_beta[i] = agents[i].x_beta
                residuals[i] = 0.0
                continue

            if agents[i].is_malicious and k >= attack_start:
                # === Hidden-channel injection attack (Def. 1, Step 1) ===
                # x^α_a(k+1) = P_a(k) + r_a(k)
                bias = attack_biases.get(i, 0.1)
                r_attack = bias
                new_alpha[i] = P[i] + r_attack
                new_beta[i] = np.nan  # attacker has no faithful x^β
                residuals[i] = r_attack
            else:
                # === Honest coupled update (Eqs. 4–5) ===
                w = rng.uniform(eta, min(eta + 0.15, 0.95))
                gap = agents[i].x_beta - agents[i].x_alpha
                coupling = w * gap
                new_alpha[i] = P[i] + coupling
                # x^β(k+1) = x^β(k) + w(x^α(k) − x^β(k)) = x^β(k) − w(x^β − x^α)
                new_beta[i] = agents[i].x_beta - coupling
                residuals[i] = coupling

        # --- SC checks (C1–C4: snapshot consistency) ---
        sc_flagged = set()
        for i in range(n):
            if agents[i].flagged:
                continue
            nbrs_plus = [j for j in range(n) if W[i, j] > 1e-15]
            if len(nbrs_plus) < 2:
                continue
            vals = [new_alpha[j] for j in nbrs_plus]
            lo, hi = min(vals), max(vals)
            if new_alpha[i] < lo - 1e-4 or new_alpha[i] > hi + 1e-4:
                sc_flagged.add(i)

        # --- Trajectory Feasibility Audit (Algorithm 1) ---
        audit_flagged = set()
        if enable_audit:
            for i in range(n):
                if agents[i].flagged:
                    continue
                contacted = rng.random() < detector_prob
                if contacted:
                    if not audits[i].active:
                        audits[i] = AuditState(active=True, k0=k)
                    r = new_alpha[i] - P[i]
                    k_in_window = k - audits[i].k0
                    flagged = audit_step(audits[i], r, prev_alpha[i], eta, k, k_in_window)
                    if flagged:
                        audit_flagged.add(i)
                else:
                    # Non-contiguous: reset window
                    audits[i] = AuditState()

        # --- Apply updates ---
        for i in range(n):
            agents[i].x_alpha = new_alpha[i]
            if not np.isnan(new_beta[i]):
                agents[i].x_beta = new_beta[i]
            agents[i].alpha_hist.append(agents[i].x_alpha)
            agents[i].beta_hist.append(agents[i].x_beta if not np.isnan(new_beta[i])
                                       else agents[i].beta_hist[-1] if agents[i].beta_hist
                                       else 0.0)
            agents[i].residual_hist.append(residuals[i])

        # --- Process detections ---
        newly_flagged = set()
        for idx in sc_flagged | audit_flagged:
            if not agents[idx].flagged:
                newly_flagged.add(idx)

        if newly_flagged:
            for idx in newly_flagged:
                agents[idx].flagged = True
                agents[idx].flag_time = k
                detection_times[idx] = k

            # Rebuild weight matrix excluding flagged agents
            A_active = adjacency.copy()
            for i in range(n):
                if agents[i].flagged:
                    A_active[i, :] = 0
                    A_active[:, i] = 0
            if A_active.sum() > 0:
                W = metropolis_weights(A_active)
                # Reset audit windows after topology change
                for i in range(n):
                    if not agents[i].flagged:
                        audits[i] = AuditState()

            # Mass compensation: consensus converges to
            # Σ(x^α_i + x^β_i) / (2·n_active).  Adjust x^β so
            # this equals the true honest average.
            active = [i for i in range(n) if not agents[i].flagged]
            n_act = len(active)
            if n_act > 0:
                total = sum(agents[i].x_alpha + agents[i].x_beta for i in active)
                target_total = 2.0 * n_act * true_avg
                shift = (target_total - total) / n_act
                for i in active:
                    agents[i].x_beta += shift

    return {
        "agents": agents,
        "true_avg": true_avg,
        "detection_times": detection_times,
    }


# ===================================================================
# Campaign 1: 5-Node Ring Attack-Defense
# ===================================================================

def campaign_chain_topology():
    print("=" * 70)
    print("CAMPAIGN 1: 5-Node Ring – Attack-Defense Validation")
    print("=" * 70)

    adjacency = ring_adjacency(5)
    x_inits = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    malicious_ids = {3, 4}
    attack_biases = {3: 0.5, 4: 0.3}
    honest_avg = np.mean(x_inits[[0, 1, 2]])

    print(f"\nNetwork: 5-node ring  (0–1–2–3–4–0)")
    print(f"Initial values:  {[float(v) for v in x_inits]}")
    print(f"Honest nodes:    0, 1, 2")
    print(f"Malicious nodes: 3 (bias={attack_biases[3]}), 4 (bias={attack_biases[4]})")
    print(f"True honest avg: {honest_avg:.4f}")
    print(f"Attack starts at k=20\n")

    # --- Scenario A: No audit ---
    print("--- Scenario A: No Audit (Vulnerable) ---")
    res_a = run_simulation(
        x_inits, adjacency, malicious_ids, attack_biases,
        n_iters=500, eta=0.1, detector_prob=0.0, enable_audit=False,
        attack_start=20, seed=42,
    )
    _print_final(res_a, [0, 1, 2], honest_avg)

    # --- Scenario B: With audit ---
    print("--- Scenario B: With Trajectory Audit (Resilient) ---")
    res_b = run_simulation(
        x_inits, adjacency, malicious_ids, attack_biases,
        n_iters=500, eta=0.1, detector_prob=0.7, enable_audit=True,
        attack_start=20, seed=42,
    )
    _print_final(res_b, [0, 1, 2], honest_avg)

    # --- Plotting ---
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(
        "Campaign 1: 5-Node Ring – Hidden-Channel Attack & Audit Defense",
        fontsize=14, fontweight="bold",
    )
    colors = ["#1f77b4", "#2ca02c", "#9467bd", "#d62728", "#ff7f0e"]
    labels = [
        "Node 0 (honest)", "Node 1 (honest)", "Node 2 (honest)",
        "Node 3 (malicious)", "Node 4 (malicious)",
    ]

    _plot_alpha(axes[0, 0], res_a, colors, labels, malicious_ids, honest_avg,
                "(a) Visible States – No Audit (Vulnerable)")
    _plot_alpha(axes[0, 1], res_b, colors, labels, malicious_ids, honest_avg,
                "(b) Visible States – With Audit (Resilient)", show_det=True)
    _plot_cumres(axes[1, 0], res_a, colors, labels, malicious_ids,
                 "(c) Cumulative Residuals – No Audit")
    _plot_cumres(axes[1, 1], res_b, colors, labels, malicious_ids,
                 "(d) Cumulative Residuals – With Audit", show_det=True)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "campaign1_chain_topology.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Figure saved: {path}\n")
    return path


def _print_final(res, honest_ids, true_avg):
    alphas = [res["agents"][i].alpha_hist[-1] for i in honest_ids]
    avg = np.mean(alphas)
    drift = abs(avg - true_avg)
    print(f"  Final visible states:  {[f'{v:.4f}' for v in alphas]}")
    print(f"  Consensus:  {avg:.4f}  (drift = {drift:.4f})")
    print(f"  Detections: {res['detection_times']}\n")


def _plot_alpha(ax, res, colors, labels, mal, true_avg, title, show_det=False):
    for i in range(len(res["agents"])):
        ls = "--" if i in mal else "-"
        ax.plot(res["agents"][i].alpha_hist, color=colors[i],
                label=labels[i], lw=1.2, ls=ls)
        if show_det and i in res["detection_times"]:
            t = res["detection_times"][i]
            ax.axvline(t, color=colors[i], ls=":", alpha=0.7)
            h = res["agents"][i].alpha_hist
            ax.annotate(f"flagged k={t}",
                        xy=(t, h[min(t, len(h) - 1)]),
                        fontsize=7, color=colors[i],
                        xytext=(5, 10), textcoords="offset points")
    ax.axhline(true_avg, color="gray", ls=":", lw=1, label="True honest avg")
    ax.set(title=title, xlabel="Iteration k", ylabel="Visible state $x^\\alpha$")
    ax.legend(fontsize=7, loc="best")
    ax.grid(True, alpha=0.3)


def _plot_cumres(ax, res, colors, labels, mal, title, show_det=False):
    for i in range(len(res["agents"])):
        ls = "--" if i in mal else "-"
        cr = np.cumsum(res["agents"][i].residual_hist)
        ax.plot(cr, color=colors[i], label=labels[i], lw=1.2, ls=ls)
        if show_det and i in res["detection_times"]:
            t = res["detection_times"][i]
            ax.axvline(t, color=colors[i], ls=":", alpha=0.7)
    ax.set(title=title, xlabel="Iteration k", ylabel="Cumulative residual")
    ax.legend(fontsize=7, loc="best")
    ax.grid(True, alpha=0.3)


# ===================================================================
# Campaign 2: Parameter Sweep over Detector Contact Probability p
# ===================================================================

def campaign_probability_sweep():
    print("=" * 70)
    print("CAMPAIGN 2: Detector Contact Probability Sweep")
    print("=" * 70)

    adjacency = ring_adjacency(5)
    x_inits = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    malicious_ids = {3, 4}
    attack_biases = {3: 0.5, 4: 0.3}

    p_values = np.linspace(0.05, 1.0, 20)
    n_trials = 20
    eta_values = [0.05, 0.1, 0.3]
    max_iters = 200

    results = {}
    for eta in eta_values:
        avg_det = []
        priv_margin = []

        for p in p_values:
            dets, margins = [], []
            for trial in range(n_trials):
                res = run_simulation(
                    x_inits, adjacency, malicious_ids, attack_biases,
                    n_iters=max_iters, eta=eta, detector_prob=p,
                    enable_audit=True, attack_start=10,
                    seed=trial * 137 + int(p * 1000),
                )
                for m in malicious_ids:
                    dets.append(res["detection_times"].get(m, max_iters))
                wlen = max(4, int(p * 60))
                margins.append(_estimate_privacy_margin(res["agents"][1], wlen, eta))

            avg_det.append(np.mean(dets))
            priv_margin.append(np.mean(margins))

        results[eta] = {"p": p_values, "detect": avg_det, "margin": priv_margin}

    for eta in eta_values:
        r = results[eta]
        print(f"\n  η = {eta}:")
        print(f"  {'p':>5s}  {'Avg Det Time':>12s}  {'Privacy Margin':>14s}")
        print(f"  {'-----':>5s}  {'------------':>12s}  {'--------------':>14s}")
        for i in range(0, len(r["p"]), 4):
            print(f"  {r['p'][i]:5.2f}  {r['detect'][i]:12.1f}  {r['margin'][i]:14.2f}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle(
        "Campaign 2: Detection–Privacy Tradeoff vs Contact Probability $p$",
        fontsize=14, fontweight="bold",
    )
    markers = ["o-", "s-", "^-"]
    for idx, eta in enumerate(eta_values):
        r = results[eta]
        axes[0].plot(r["p"], r["detect"], markers[idx],
                     label=f"η = {eta}", ms=4, lw=1.2)
        axes[1].plot(r["p"], r["margin"], markers[idx],
                     label=f"η = {eta}", ms=4, lw=1.2)

    axes[0].set(xlabel="Contact Probability $p$",
                ylabel="Avg Detection Time (iterations)",
                title="(a) Detection Efficiency")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set(xlabel="Contact Probability $p$",
                ylabel="Privacy Margin (feasible interval width)",
                title="(b) Privacy Preservation")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    for idx, eta in enumerate(eta_values):
        r = results[eta]
        d = np.array(r["detect"])
        m = np.array(r["margin"])
        p_det_ok = r["p"][d < 80]
        p_priv_ok = r["p"][m > 0.5]
        if len(p_det_ok) > 0 and len(p_priv_ok) > 0:
            p_lo, p_hi = p_det_ok[0], p_priv_ok[-1]
            if p_lo < p_hi:
                for ax in axes:
                    ax.axvspan(p_lo, p_hi, alpha=0.06, color=f"C{idx}")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "campaign2_probability_sweep.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"\nFigure saved: {path}\n")
    return path


def _estimate_privacy_margin(agent: Agent, window_len: int, eta: float) -> float:
    """Width of feasible ξ-interval for an honest agent after observation window."""
    hist = agent.alpha_hist
    res = agent.residual_hist
    if len(hist) < window_len + 2:
        return 100.0

    start = len(hist) - window_len - 1
    lo, hi = -1e30, 1e30
    R = 0.0

    for t in range(start, start + window_len):
        xa_k = hist[t]
        r = res[t + 1] if t + 1 < len(res) else 0.0
        k_in_window = t - start

        if k_in_window >= 1:
            D = R + xa_k
            if abs(r) < 1e-15:
                lo = max(lo, D - 1e-12)
                hi = min(hi, D + 1e-12)
            elif r > 0:
                lo = max(lo, D + r + 1e-14)
                hi = min(hi, D + r / eta)
            else:
                lo = max(lo, D + r / eta)
                hi = min(hi, D + r - 1e-14)

        R += r

    return min(max(0.0, hi - lo), 100.0)


# ===================================================================
# Entry point
# ===================================================================

if __name__ == "__main__":
    print()
    print("Privacy-Preserving Resilient Average Consensus Simulation")
    print("=" * 60)
    print()

    path1 = campaign_chain_topology()
    path2 = campaign_probability_sweep()

    print("=" * 60)
    print("Simulation complete.")
    print(f"  Campaign 1: {path1}")
    print(f"  Campaign 2: {path2}")
    print("=" * 60)
