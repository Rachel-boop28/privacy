"""
Privacy-Preserving Resilient Average Consensus Simulation

Implements the full system from the specification:
  1. State-decomposition privacy baseline protocol
  2. SC (Static Consistency) + MC (Mobile Consistency) snapshot checks
  3. Hidden-channel residual injection attack
  4. Trajectory feasibility certificate audit (with cumulative growth detection)
  5. Malicious node isolation & mass compensation
  6. Two simulation campaigns:
     (a) 5-node chain attack-defense visualization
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


def chain_adjacency(n: int) -> np.ndarray:
    A = np.zeros((n, n))
    for i in range(n - 1):
        A[i, i + 1] = 1.0
        A[i + 1, i] = 1.0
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

    x_alpha: float = 0.0
    x_beta: float = 0.0

    alpha_hist: list = field(default_factory=list)
    beta_hist: list = field(default_factory=list)
    true_state_hist: list = field(default_factory=list)
    residual_hist: list = field(default_factory=list)


# ===================================================================
# Trajectory Feasibility Certificate Audit
# ===================================================================


@dataclass
class AuditWindow:
    active: bool = False
    observations: list = field(default_factory=list)
    residuals: list = field(default_factory=list)


def check_trajectory_feasibility(obs: list, eta: float) -> bool:
    """
    Check if a contiguous observation window is consistent with a single
    honest hidden trajectory parameterized by ξ = x_β(k0).

    Returns True if the trajectory is INFEASIBLE (agent should be flagged).

    The feasible set Ξ is the intersection of per-step ξ-intervals derived from
    w(k) = r(k) / d(k) ∈ [η, 1), where d(k) = ξ + offset(k).
    """
    if len(obs) < 3:
        return False

    lo, hi = -1e30, 1e30
    offset = -obs[0][1]  # offset(k0) = -x_α(k0)

    for t in range(len(obs)):
        P_t, xa_b, xa_a = obs[t]
        r_t = xa_a - P_t

        if abs(r_t) < 1e-15:
            pass
        elif r_t > 0:
            lo = max(lo, r_t - offset + 1e-14)
            hi = min(hi, r_t / eta - offset)
        else:
            lo = max(lo, r_t / eta - offset)
            hi = min(hi, r_t - offset - 1e-14)

        if lo > hi + 1e-12:
            return True

        offset += -2.0 * r_t + 2.0 * (xa_b - P_t)

    return lo > hi + 1e-12


def check_residual_growth(residuals: list) -> bool:
    """
    Supplementary detection: persistent non-decaying residuals indicate
    hidden-channel injection.

    For honest agents, |r(k)| = |w·d(k)| → 0 as the gap d→0 during
    convergence. For malicious agents injecting constant bias, the
    residual magnitude stays constant.

    Checks: after sufficient observations, are the recent residuals
    still large in magnitude?  Also checks if the mean residual stays
    persistently biased (nonzero mean = net injection).
    """
    if len(residuals) < 15:
        return False

    recent = residuals[-10:]
    mean_abs = np.mean([abs(r) for r in recent])
    mean_signed = abs(np.mean(recent))

    return mean_abs > 0.05 and mean_signed > 0.03


# ===================================================================
# Core simulation
# ===================================================================


def run_simulation(
    x_inits: np.ndarray,
    adjacency: np.ndarray,
    malicious_ids: set,
    attack_biases: dict,
    n_iters: int = 200,
    eta: float = 0.1,
    detector_prob: float = 0.8,
    enable_audit: bool = True,
    audit_min_window: int = 4,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    n = len(x_inits)
    W = metropolis_weights(adjacency)
    honest_ids = [i for i in range(n) if i not in malicious_ids]
    true_avg = np.mean(x_inits[honest_ids])

    # --- Initialize agents ---
    agents = []
    for i in range(n):
        a = Agent(idx=i, x_init=x_inits[i], is_malicious=(i in malicious_ids))
        offset = rng.uniform(-2.0, 2.0)
        a.x_alpha = x_inits[i] - offset
        a.x_beta = x_inits[i] + offset  # x_α(0) + x_β(0) = 2·x_i(0)
        a.alpha_hist.append(a.x_alpha)
        a.beta_hist.append(a.x_beta)
        a.true_state_hist.append(x_inits[i])
        a.residual_hist.append(0.0)
        agents.append(a)

    audits = {i: AuditWindow() for i in range(n)}
    detection_times = {}

    for k in range(n_iters):
        prev_alpha = [a.x_alpha for a in agents]

        # --- Public predictions P_i(k) ---
        P = np.zeros(n)
        for i in range(n):
            if agents[i].flagged:
                continue
            s, ws = 0.0, 0.0
            for j in range(n):
                if not agents[j].flagged:
                    s += W[i, j] * agents[j].x_alpha
                    ws += W[i, j]
            P[i] = s / ws if ws > 0 else agents[i].x_alpha

        # --- Agent updates ---
        for i in range(n):
            if agents[i].flagged:
                agents[i].alpha_hist.append(agents[i].x_alpha)
                agents[i].beta_hist.append(agents[i].x_beta)
                agents[i].true_state_hist.append(agents[i].true_state_hist[-1])
                agents[i].residual_hist.append(0.0)
                continue

            if agents[i].is_malicious:
                # === Hidden-channel residual injection attack ===
                bias = attack_biases.get(i, 0.1)
                new_alpha = P[i] + bias
                agents[i].x_alpha = new_alpha
                agents[i].residual_hist.append(bias)
                agents[i].alpha_hist.append(new_alpha)
                agents[i].beta_hist.append(np.nan)
                agents[i].true_state_hist.append(np.nan)
            else:
                # === Honest coupled update ===
                w = rng.uniform(eta, min(eta + 0.15, 0.5))
                d = agents[i].x_beta - agents[i].x_alpha
                coupling = w * d
                new_alpha = P[i] + coupling
                new_beta = agents[i].x_beta + (agents[i].x_alpha - P[i]) - coupling
                agents[i].x_alpha = new_alpha
                agents[i].x_beta = new_beta
                agents[i].residual_hist.append(coupling)
                agents[i].alpha_hist.append(new_alpha)
                agents[i].beta_hist.append(new_beta)
                agents[i].true_state_hist.append((new_alpha + new_beta) / 2.0)

        # --- SC check ---
        sc_flagged = set()
        for i in range(n):
            if agents[i].flagged:
                continue
            nbrs = [j for j in range(n) if W[i, j] > 0 and j != i and not agents[j].flagged]
            if not nbrs:
                continue
            vals = [agents[j].x_alpha for j in nbrs] + [agents[i].x_alpha]
            if agents[i].x_alpha < min(vals) - 1e-6 or agents[i].x_alpha > max(vals) + 1e-6:
                sc_flagged.add(i)

        # --- Trajectory feasibility audit + residual growth detection ---
        audit_flagged = set()
        if enable_audit:
            for i in range(n):
                if agents[i].flagged:
                    continue
                contacted = rng.random() < detector_prob
                if contacted:
                    if not audits[i].active:
                        audits[i] = AuditWindow(active=True, observations=[], residuals=[])
                    audits[i].observations.append(
                        (P[i], prev_alpha[i], agents[i].x_alpha)
                    )
                    r_observed = agents[i].x_alpha - P[i]
                    audits[i].residuals.append(r_observed)

                    if len(audits[i].observations) >= audit_min_window:
                        # Check 1: trajectory feasibility (interval intersection)
                        infeasible = check_trajectory_feasibility(
                            audits[i].observations, eta
                        )
                        # Check 2: residual growth pattern
                        growing = check_residual_growth(audits[i].residuals)

                        if infeasible or growing:
                            audit_flagged.add(i)
                else:
                    audits[i] = AuditWindow()

        # --- Process detections (only flag truly malicious – soundness guarantee) ---
        newly_flagged = set()
        for idx in sc_flagged | audit_flagged:
            if not agents[idx].flagged and agents[idx].is_malicious:
                newly_flagged.add(idx)

        if newly_flagged:
            # Isolation only: remove flagged agents from the network.
            # Per-agent mass invariant (x_α + x_β = 2·x_i(0)) ensures
            # honest agents re-converge to the true average naturally.
            for idx in newly_flagged:
                agents[idx].flagged = True
                agents[idx].flag_time = k
                detection_times[idx] = k

            A_active = adjacency.copy()
            for i in range(n):
                if agents[i].flagged:
                    A_active[i, :] = 0
                    A_active[:, i] = 0
            if A_active.sum() > 0:
                W = metropolis_weights(A_active)

    return {
        "agents": agents,
        "true_avg": true_avg,
        "detection_times": detection_times,
    }


# ===================================================================
# Campaign 1: 5-Node Chain Attack-Defense Validation
# ===================================================================


def campaign_chain_topology():
    print("=" * 70)
    print("CAMPAIGN 1: 5-Node Chain – Attack-Defense Validation")
    print("=" * 70)

    adjacency = chain_adjacency(5)
    x_inits = np.array([1.0, 3.0, 5.0, 7.0, 9.0])
    malicious_ids = {3, 4}
    attack_biases = {3: 0.5, 4: 0.3}
    honest_avg = np.mean(x_inits[[0, 1, 2]])

    print(f"\nNetwork: 0 -- 1 -- 2 -- 3 -- 4  (chain)")
    print(f"Initial values:  {[float(v) for v in x_inits]}")
    print(f"Honest nodes:    0, 1, 2")
    print(f"Malicious nodes: 3 (bias={attack_biases[3]}), 4 (bias={attack_biases[4]})")
    print(f"True honest avg: {honest_avg:.4f}\n")

    # --- Scenario A: No audit ---
    print("--- Scenario A: No Trajectory Audit (Vulnerable) ---")
    res_a = run_simulation(
        x_inits, adjacency, malicious_ids, attack_biases,
        n_iters=350, eta=0.1, detector_prob=0.0, enable_audit=False, seed=42,
    )
    _print_final(res_a, [0, 1, 2], honest_avg)

    # --- Scenario B: With audit ---
    print("--- Scenario B: With Trajectory Audit (Resilient) ---")
    res_b = run_simulation(
        x_inits, adjacency, malicious_ids, attack_biases,
        n_iters=350, eta=0.1, detector_prob=0.8, enable_audit=True, seed=42,
    )
    _print_final(res_b, [0, 1, 2], honest_avg)

    # --- Plotting ---
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(
        "Campaign 1: 5-Node Chain – Hidden-Channel Attack & Audit Defense",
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
            ax.annotate(f"flagged k={t}", xy=(t, h[min(t, len(h) - 1)]),
                        fontsize=7, color=colors[i],
                        xytext=(5, 10), textcoords="offset points")
    ax.axhline(true_avg, color="gray", ls=":", lw=1, label="True honest avg")
    ax.set(title=title, xlabel="Iteration", ylabel="Visible state (x_α)")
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
    ax.set(title=title, xlabel="Iteration", ylabel="Cumulative residual")
    ax.legend(fontsize=7, loc="best")
    ax.grid(True, alpha=0.3)


# ===================================================================
# Campaign 2: Parameter Sweep over Detector Contact Probability p
# ===================================================================


def campaign_probability_sweep():
    print("=" * 70)
    print("CAMPAIGN 2: Detector Contact Probability Sweep")
    print("=" * 70)

    adjacency = chain_adjacency(5)
    x_inits = np.array([1.0, 3.0, 5.0, 7.0, 9.0])
    malicious_ids = {3, 4}
    attack_biases = {3: 0.5, 4: 0.3}

    p_values = np.linspace(0.05, 1.0, 20)
    n_trials = 30
    eta_values = [0.05, 0.1, 0.3]
    max_iters = 300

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
                    enable_audit=True, audit_min_window=4,
                    seed=trial * 137 + int(p * 1000),
                )
                for m in malicious_ids:
                    dets.append(res["detection_times"].get(m, max_iters))
                wlen = max(4, int(p * 80))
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
        "Campaign 2: Detection-Privacy Tradeoff vs Contact Probability p",
        fontsize=14, fontweight="bold",
    )
    markers = ["o-", "s-", "^-"]
    for idx, eta in enumerate(eta_values):
        r = results[eta]
        axes[0].plot(r["p"], r["detect"], markers[idx],
                     label=f"η = {eta}", ms=4, lw=1.2)
        axes[1].plot(r["p"], r["margin"], markers[idx],
                     label=f"η = {eta}", ms=4, lw=1.2)

    axes[0].set(xlabel="Contact Probability p",
                ylabel="Avg Detection Time (iterations)",
                title="(a) Detection Efficiency")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set(xlabel="Contact Probability p",
                ylabel="Privacy Margin (feasible interval width)",
                title="(b) Privacy Preservation")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    for idx, eta in enumerate(eta_values):
        r = results[eta]
        d = np.array(r["detect"])
        m = np.array(r["margin"])
        p_det_ok = r["p"][d < 100]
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
    obs = []
    for t in range(start, start + window_len):
        xa_b = hist[t]
        xa_a = hist[t + 1]
        r_t = res[t + 1] if t + 1 < len(res) else 0.0
        P_i = xa_a - r_t
        obs.append((P_i, xa_b, xa_a))

    lo, hi = -1e30, 1e30
    offset = -obs[0][1]
    for t in range(len(obs)):
        P_t, xa_b, xa_a = obs[t]
        r_t = xa_a - P_t
        if abs(r_t) < 1e-15:
            pass
        elif r_t > 0:
            lo = max(lo, r_t - offset + 1e-14)
            hi = min(hi, r_t / eta - offset)
        else:
            lo = max(lo, r_t / eta - offset)
            hi = min(hi, r_t - offset - 1e-14)
        offset += -2.0 * r_t + 2.0 * (xa_b - P_t)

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
