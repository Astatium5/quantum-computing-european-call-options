"""Utility helpers for Quantum Option Pricing experiments.

This module provides reusable components for:
- Quantum sampling with hardware-safe shot injection (NISQ-compatible)
- Circuit construction for 3-qubit approximation experiments
- Iterative Amplitude Estimation (IAE) experiment runners
- Statistical analysis and convergence helpers

The utilities support both simulator (Aer) and real IBM Quantum hardware backends,
handling shot metadata normalization and session management transparently.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit_algorithms import EstimationProblem, IterativeAmplitudeEstimation
from qiskit.circuit.library import RYGate
from qiskit_finance.circuit.library import LogNormalDistribution
from qiskit.primitives import BackendSamplerV2
from qiskit.quantum_info import Statevector
from qiskit_ibm_runtime import SamplerV2

try:
    from qiskit_ibm_runtime import Session, QiskitRuntimeService
except Exception:  # pragma: no cover - optional dependency guard
    Session = None
    QiskitRuntimeService = None  # type: ignore

try:  # optional typing only; keep import-time robust if module moves
    from qiskit_ibm_runtime.ibm_backend import IBMBackend
except Exception:  # pragma: no cover - optional dependency guard
    IBMBackend = None  # type: ignore


# =============================================================================
# Sampling Utilities
# =============================================================================


class _JobWrap:
    """Wraps a Sampler job to inject missing shots metadata.

    Some backends (especially IBM Runtime primitives) may not populate
    the 'shots' field in result metadata. This wrapper ensures consistent
    metadata for downstream processing.

    Args:
        job: The underlying sampler job to wrap.
        forced_shots: Number of shots to inject into metadata if missing.
    """

    def __init__(self, job, forced_shots: int):
        self._job = job
        self._shots = int(forced_shots)

    def result(self, *args, **kwargs):
        """Get job result with shots metadata guaranteed."""
        res = self._job.result(*args, **kwargs)
        try:
            for pubres in res:
                md = getattr(pubres, "metadata", None)
                if isinstance(md, dict) and "shots" not in md:
                    md["shots"] = self._shots
        except Exception:
            pass
        return res


class SamplerWithShots:
    """Wrapper that enforces a fixed shot count for SamplerV2.

    Ensures consistent shot counts across different execution contexts
    and normalizes metadata in results.

    Args:
        base_sampler: The underlying SamplerV2 instance to wrap.
        forced_shots: Fixed number of shots to use for all executions.

    Example:
        >>> sampler = SamplerWithShots(BackendSamplerV2(backend), 8192)
        >>> job = sampler.run([(circuit,)])
    """

    def __init__(self, base_sampler, forced_shots: int):
        self._base = base_sampler
        self._shots = int(forced_shots)

    def run(self, pubs, **kwargs):
        """Run circuits with enforced shot count."""
        kwargs.pop("shots", None)
        job = self._base.run(pubs, shots=self._shots, **kwargs)
        return _JobWrap(job, self._shots)


def sampler_with_forced_shots(backend, shots: int) -> SamplerWithShots:
    """Create a hardware-safe Sampler with fixed shot count.

    Automatically detects IBM Quantum backends and configures the appropriate
    sampler type (SamplerV2 for hardware, BackendSamplerV2 for simulators).
    Handles session creation for paid plans and falls back to session-less
    execution for open/free tier accounts.

    Args:
        backend: Qiskit backend (AerSimulator or IBM Quantum backend).
        shots: Fixed number of shots to use for all circuit executions.

    Returns:
        SamplerWithShots: Configured sampler with enforced shot count.

    Example:
        >>> from qiskit_aer import AerSimulator
        >>> sampler = sampler_with_forced_shots(AerSimulator(), 8192)
    """
    shots = int(shots)

    def _is_ibm_backend(obj) -> bool:
        if IBMBackend is not None and isinstance(obj, IBMBackend):
            return True
        mod = getattr(obj, "__class__", type(obj)).__module__
        name = getattr(obj, "__class__", type(obj)).__name__.lower()
        return "qiskit_ibm_runtime" in str(mod) or "ibmbackend" in name

    # BackendSamplerV2 uses backend.run under the hood, which is removed on IBM hardware.
    # SamplerV2 routes through Runtime primitives. Open-plan accounts cannot use sessions,
    # so we fall back to sessionless SamplerV2(service=..., backend=...).
    if _is_ibm_backend(backend):
        base_sampler = None
        session = None
        if Session is not None:
            try:
                session = Session(backend=backend)
            except Exception:
                session = None

        if session is not None:
            base_sampler = SamplerV2(session=session)
        else:
            # Session-less path (for open/free plan).
            opts = {}
            base_sampler = SamplerV2(mode=backend, options=opts)
    else:
        base_sampler = BackendSamplerV2(backend=backend)

    return SamplerWithShots(base_sampler, forced_shots=shots)


def _extract_counts_from_pub(pub) -> dict:
    """Robustly extract counts dict {bitstring: count} from a Sampler v2 PubResult."""
    try:
        return pub.join_data().get_counts()
    except Exception:
        reg = next(iter(pub.data.values()))
        return reg.get_counts()


def binom_ci(p: float, shots: int, z: float = 1.96) -> Tuple[float, float]:
    """Compute a normal-approximation confidence interval for binomial proportion.

    Args:
        p: Estimated probability (between 0 and 1).
        shots: Number of samples (shots) used for estimation.
        z: Z-score for confidence level (default 1.96 for 95% CI).

    Returns:
        Tuple of (lower, upper) bounds, clipped to [0, 1].
    """
    shots = max(int(shots), 1)
    se = float(np.sqrt(max(p * (1 - p), 1e-12) / shots))
    lo = float(np.clip(p - z * se, 0.0, 1.0))
    hi = float(np.clip(p + z * se, 0.0, 1.0))
    return (min(lo, hi), max(lo, hi))


class CountingSampler:
    """Sampler wrapper that tracks total circuits and calls submitted.

    Useful for budget accounting in convergence experiments where you need
    to track the total computational cost across multiple IAE runs.

    Attributes:
        sampler_calls: Number of times run() was called.
        pubs_total: Total number of circuits (pubs) submitted across all calls.
    """

    def __init__(self, base, forced_shots: int):
        self.base = base
        self.forced_shots = int(forced_shots)
        self.reset()

    def reset(self):
        """Reset call counters to zero."""
        self.sampler_calls = 0
        self.pubs_total = 0

    def run(self, pubs, **kwargs):
        """Run circuits while tracking submission counts."""
        pubs_list = list(pubs)
        self.sampler_calls += 1
        self.pubs_total += len(pubs_list)
        kwargs.pop("shots", None)
        return self.base.run(pubs_list, shots=self.forced_shots, **kwargs)


# =============================================================================
# Circuit Building
# =============================================================================


@dataclass
class ThreeQComponents:
    """Container for 3-qubit option pricing circuit components.

    The 3-qubit circuit is a simplified version of the full amplitude estimation
    circuit, suitable for NISQ hardware experiments due to reduced depth.

    Attributes:
        measured: Circuit with final measurement on objective qubit.
        nominal: Circuit without measurements (for statevector simulation).
        post_process: Function to convert amplitude to discounted expected payoff.
        p1_ideal: Ideal probability of measuring |1> on objective qubit.
        objective_qubit: Index of the qubit encoding the payoff.
    """

    measured: QuantumCircuit
    nominal: QuantumCircuit
    post_process: Callable[[float], float]
    p1_ideal: float
    objective_qubit: int


def build_3q_components(
    *,
    mu: float,
    sigma: float,
    low: float,
    high: float,
    strike_price: float,
    risk_free_rate: float,
    time_to_maturity: float,
    c_approx: float = 0.25,
) -> ThreeQComponents:
    """Construct the 3-qubit approximation circuit for option pricing.

    Implements the simplified circuit from Stamatopoulos et al. (2019) for
    European call option pricing. Uses 2 qubits for price distribution and
    1 qubit for payoff encoding.

    Args:
        mu: Mean of the log-normal distribution (log of expected price).
        sigma: Standard deviation of the log-normal distribution.
        low: Lower bound of the price discretization grid.
        high: Upper bound of the price discretization grid.
        strike_price: Strike price K of the European call option.
        risk_free_rate: Risk-free interest rate r (annualized).
        time_to_maturity: Time to maturity T (in years).
        c_approx: Approximation parameter for payoff encoding (default 0.25).

    Returns:
        ThreeQComponents containing measured/nominal circuits and helpers.

    Raises:
        RuntimeError: If the payoff range is degenerate (all zeros).
    """
    num_state = 2
    objective_qubit = 2
    low_f = float(np.asarray(low))
    high_f = float(np.asarray(high))

    grid = np.linspace(low_f, high_f, 2**num_state)
    payoffs = np.maximum(0.0, grid - float(strike_price))
    f_min = float(payoffs.min())
    f_max = float(payoffs.max())
    if (f_max - f_min) < 1e-12:
        raise RuntimeError("Degenerate payoff range for 3q. Check bounds/strike/spot.")

    tilde = 2.0 * (payoffs - f_min) / (f_max - f_min) - 1.0  # in [-1, 1]
    angles = 2.0 * (np.pi / 4.0 + c_approx * tilde)  # Ry angles

    discount = float(np.exp(-risk_free_rate * time_to_maturity))

    def post_process_from_p(p1: float) -> float:
        # First-order inversion used in the paper-style approximation
        e_tilde = (p1 - 0.5) / c_approx
        e_payoff = ((e_tilde + 1.0) / 2.0) * (f_max - f_min) + f_min
        # Clip to avoid absurd excursions, but do NOT zero-out negative values
        # (IAE noise can drive estimates slightly below the payoff range).
        e_payoff = float(np.clip(e_payoff, -0.25 * f_max, 1.25 * f_max))
        return discount * e_payoff

    def add_piecewise_ctrl_ry(qc: QuantumCircuit, ctrl_qubits, tgt, angle_list):
        n = len(ctrl_qubits)
        for j, theta in enumerate(angle_list):
            bits_lsb = format(j, f"0{n}b")[::-1]  # qubit0 is LSB in Qiskit indexing
            for k, b in enumerate(bits_lsb):
                if b == "0":
                    qc.x(ctrl_qubits[k])
            qc.append(RYGate(float(theta)).control(n), ctrl_qubits + [tgt])
            for k, b in enumerate(bits_lsb):
                if b == "0":
                    qc.x(ctrl_qubits[k])

    unc = LogNormalDistribution(num_state, mu=mu, sigma=sigma**2, bounds=(low_f, high_f))

    A3 = QuantumCircuit(3, 1)
    A3.compose(unc, qubits=[0, 1], inplace=True)
    add_piecewise_ctrl_ry(A3, ctrl_qubits=[0, 1], tgt=objective_qubit, angle_list=angles)
    A3.measure(objective_qubit, 0)

    A3_nom = A3.remove_final_measurements(inplace=False)
    sv = Statevector.from_instruction(A3_nom)
    probs = sv.probabilities()  # ordering |q2 q1 q0|
    p1_ideal = float(np.sum(probs[4:8]))  # q2=1 -> indices 4..7

    return ThreeQComponents(
        measured=A3,
        nominal=A3_nom,
        post_process=post_process_from_p,
        p1_ideal=p1_ideal,
        objective_qubit=objective_qubit,
    )


def make_3q_problem(components: ThreeQComponents) -> EstimationProblem:
    """Create an EstimationProblem from 3-qubit components.

    Wraps the ThreeQComponents into a Qiskit EstimationProblem suitable
    for use with IterativeAmplitudeEstimation.

    Args:
        components: Built 3-qubit circuit components.

    Returns:
        EstimationProblem configured for amplitude estimation.
    """
    return EstimationProblem(
        state_preparation=components.nominal,
        objective_qubits=[components.objective_qubit],
        post_processing=components.post_process,
    )


# =============================================================================
# Experiment Runners
# =============================================================================


def run_iae_experiment(
    *,
    backend,
    pricing,
    problem: EstimationProblem,
    shots: int,
    epsilon: float,
    label: str,
    sampler_factory=None,
    pm=None,
    log_method: Optional[str] = None,
    log_fn: Optional[Callable[..., Any]] = None,
    use_counting_sampler: bool = False,
    alpha: float = 0.05,
) -> dict:
    """Run an Iterative Amplitude Estimation experiment.

    Executes IAE on the given problem and returns the estimated price
    with confidence intervals.

    Args:
        backend: Qiskit backend to execute circuits on.
        pricing: Object with interpret(result) method for price extraction.
        problem: EstimationProblem defining the amplitude to estimate.
        shots: Number of shots per circuit execution.
        epsilon: Target precision for IAE algorithm.
        label: Human-readable label for this experiment run.
        sampler_factory: Optional factory function(backend) -> sampler.
        pm: Optional pass manager for transpilation.
        log_method: Optional method name for logging.
        log_fn: Optional logging function.
        use_counting_sampler: If True, wrap sampler with CountingSampler.
        alpha: Significance level for confidence intervals (default 0.05).

    Returns:
        Dictionary containing:
        - label: Experiment label
        - estimate: Computed option price
        - ci: Tuple (ci_low, ci_high) confidence interval
        - result: Raw IAE result object
        - pm: Pass manager used
        - tracker: CountingSampler if use_counting_sampler else None

    Raises:
        ValueError: If pricing object lacks interpret() method.
    """
    pm = pm or None
    # Default sampler: hardware-safe with forced shots
    sampler_factory = sampler_factory or (lambda b: sampler_with_forced_shots(b, shots))
    base_sampler = sampler_factory(backend)

    tracker = None
    if use_counting_sampler:
        tracker = CountingSampler(base_sampler, forced_shots=shots)
        sampler = tracker
    else:
        sampler = base_sampler

    ae = IterativeAmplitudeEstimation(
        epsilon_target=float(epsilon),
        alpha=float(alpha),
        sampler=sampler,
        transpiler=pm,
    )
    res = ae.estimate(problem)
    interpret = getattr(pricing, "interpret", None)
    if interpret is None:
        raise ValueError("pricing must provide an interpret(res) method")
    est_price = float(interpret(res))
    try:
        ci_lo, ci_hi = map(float, res.confidence_interval_processed)
    except Exception:
        ci_lo, ci_hi = np.nan, np.nan

    if log_fn and log_method:
        log_fn(
            log_method,
            est_price,
            ci_lo,
            ci_hi,
            shots=int(shots),
            circuit_width=problem.state_preparation.num_qubits,
        )

    return {
        "label": label,
        "estimate": est_price,
        "ci": (ci_lo, ci_hi),
        "result": res,
        "pm": pm,
        "tracker": tracker,
    }


def wilson_interval(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Compute Wilson score interval for a binomial proportion.

    The Wilson interval is more accurate than the normal approximation,
    especially for proportions near 0 or 1, or small sample sizes.

    Args:
        k: Number of successes (positive outcomes).
        n: Total number of trials.
        z: Z-score for confidence level (default 1.96 for 95% CI).

    Returns:
        Tuple of (lower, upper) bounds for the true proportion.
    """
    if n <= 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2 * n)) / denom
    half = (z / denom) * np.sqrt((p * (1 - p) / n) + (z * z) / (4 * n * n))
    return max(0.0, center - half), min(1.0, center + half)


def direct_sample_problem_price(backend, pm, problem: EstimationProblem, shots: int):
    """Estimate option price via direct sampling (no amplitude estimation).

    Uses simple Monte Carlo sampling to estimate the amplitude by counting
    the fraction of shots where the objective qubit is measured as |1>.
    This provides a baseline for comparison with QAE methods.

    Args:
        backend: Qiskit backend to execute the circuit.
        pm: Pass manager for transpilation.
        problem: EstimationProblem with state_preparation circuit.
        shots: Number of measurement shots.

    Returns:
        Tuple of (price_estimate, ci_low, ci_high, debug_info) where:
        - price_estimate: Post-processed price from measured amplitude
        - ci_low/ci_high: Wilson confidence interval bounds
        - debug_info: Dict with k, shots, amp_hat, top_counts, key_ones
    """
    shots = int(shots)
    obj = _get_objective_qubits(problem)
    A = problem.state_preparation

    qc = QuantumCircuit(A.num_qubits, len(obj))
    qc.compose(A, inplace=True)
    qc.measure(obj, list(range(len(obj))))

    qc_t = pm.run(qc)

    sampler = BackendSamplerV2(backend=backend)
    job = sampler.run([(qc_t,)], shots=shots)
    pubres = job.result()[0]

    counts_raw = pubres.join_data().get_counts()
    counts = {k.replace(" ", ""): int(v) for k, v in counts_raw.items()}

    key_ones = "1" * len(obj)
    k = int(counts.get(key_ones, 0))
    amp_hat = k / shots

    amp_lo, amp_hi = wilson_interval(k, shots, z=1.96)
    post = getattr(problem, "post_processing", None) or (lambda x: x)
    price_hat = float(post(amp_hat))
    price_lo = float(post(amp_lo))
    price_hi = float(post(amp_hi))

    top = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:5]
    debug = {"k": k, "shots": shots, "amp_hat": float(amp_hat), "top_counts": top, "key_ones": key_ones}
    return price_hat, price_lo, price_hi, debug


def _get_objective_qubits(problem) -> List[int]:
    obj = getattr(problem, "objective_qubits", None)
    if obj is None:
        obj = getattr(problem, "objective_qubit", None)
    if obj is None:
        raise ValueError("Could not find objective_qubits/objective_qubit on the problem.")
    if isinstance(obj, int):
        obj = [obj]
    return [int(q) for q in obj]


def quantum_discretized_baseline(problem: EstimationProblem) -> float:
    """Compute exact expectation value for the discretized quantum model.

    Uses statevector simulation to compute the true expected payoff for
    the discretized distribution encoded in the quantum circuit. This
    provides the ground truth for comparing estimation methods.

    Args:
        problem: EstimationProblem containing the state preparation circuit.

    Returns:
        Exact post-processed expected value for the discretized model.

    Raises:
        ValueError: If problem.state_preparation is not found.
    """
    A = getattr(problem, "state_preparation", None)
    if A is None:
        raise ValueError("problem.state_preparation not found")

    try:
        A_nom = A.remove_final_measurements(inplace=False)
    except Exception:
        A_nom = A

    obj = _get_objective_qubits(problem)
    sv = Statevector.from_instruction(A_nom)
    probs = np.asarray(sv.probabilities(), float)

    idx = np.arange(probs.shape[0], dtype=np.int64)
    cond = np.ones_like(idx, dtype=bool)
    for q in obj:
        cond &= ((idx >> q) & 1) == 1
    amp = float(probs[cond].sum())
    post = getattr(problem, "post_processing", None)
    return float(post(amp)) if callable(post) else float(amp)


def _extract_circuit_from_pub(pub):
    if hasattr(pub, "circuit"):
        return pub.circuit
    if isinstance(pub, (tuple, list)) and len(pub) > 0:
        return pub[0]
    return pub


class QueryCountingSamplerV2:
    """Sampler wrapper that tracks total A-operator calls (oracle queries).

    Essential for fair convergence comparisons between classical Monte Carlo
    and Quantum Amplitude Estimation. Tracks the computational budget as:
    A-calls = shots * (2m + 1), where m is the Grover iteration power.

    Attempts to infer the Grover power from circuit metadata or naming
    conventions, falling back to depth-based heuristics.

    Attributes:
        a_calls: Total A-operator calls (oracle queries) accumulated.
        circuits_total: Number of circuits submitted.
        shots_total: Total shots across all circuits.
        max_power: Maximum Grover power (m) seen across all circuits.
        unknown_power_circuits: Circuits where power couldn't be inferred.
    """

    def __init__(self, base_sampler, default_shots: int):
        """Initialize with base sampler and default shot count."""
        self.base = base_sampler
        self.default_shots = int(default_shots)
        self.reset()

    def reset(self):
        """Reset all counters to zero."""
        self.a_calls = 0.0
        self.circuits_total = 0
        self.shots_total = 0
        self.unknown_power_circuits = 0
        self.max_power = 0
        self._min_depth_seen = None
        self.unknown_examples = []

    def _infer_power(self, qc):
        """Infer Grover power from circuit metadata or name."""
        md = getattr(qc, "metadata", None) or {}
        for k in ("grover_power", "power", "m", "k", "num_iterations", "iterations"):
            if k in md and md[k] is not None:
                try:
                    return max(int(md[k]), 0)
                except Exception:
                    pass

        name = str(getattr(qc, "name", "") or "")
        mm = re.search(r"(?:^|[^\\w])(m|power|k)\\s*=?\\s*(\\d+)", name, flags=re.IGNORECASE)
        if mm:
            try:
                return max(int(mm.group(2)), 0)
            except Exception:
                pass

        return None

    def run(self, pubs, **kwargs):
        shots = kwargs.get("shots", None)
        if shots is None:
            shots = self.default_shots
            kwargs["shots"] = shots
        shots = int(shots)

        pubs_list = pubs if isinstance(pubs, (list, tuple)) else [pubs]

        for pub in pubs_list:
            qc = _extract_circuit_from_pub(pub)

            depth = None
            try:
                depth = qc.depth()
            except Exception:
                pass
            if depth is not None:
                self._min_depth_seen = depth if self._min_depth_seen is None else min(self._min_depth_seen, depth)

            m = self._infer_power(qc)
            if m is None:
                if depth is not None and self._min_depth_seen is not None and depth <= 1.2 * self._min_depth_seen:
                    m = 0
                else:
                    self.unknown_power_circuits += 1
                    try:
                        self.unknown_examples.append({"name": qc.name, "depth": depth, "size": qc.size()})
                    except Exception:
                        self.unknown_examples.append({"name": str(getattr(qc, "name", "")), "depth": depth})
                    m = 0

            self.max_power = max(self.max_power, int(m))
            self.a_calls += shots * (2 * int(m) + 1)
            self.circuits_total += 1
            self.shots_total += shots

        return self.base.run(pubs, **kwargs)


# =============================================================================
# Data Analysis Helpers
# =============================================================================


def load_jsonl_robust(path: Path) -> pd.DataFrame:
    """Load a JSONL file with error recovery for malformed lines.

    Handles common issues like concatenated JSON objects (missing newlines)
    by attempting to split and parse individual objects.

    Args:
        path: Path to the JSONL file.

    Returns:
        DataFrame with one row per successfully parsed JSON object.
    """
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                for p in line.replace("}{", "}\n{").splitlines():
                    p = p.strip()
                    if not p:
                        continue
                    try:
                        rows.append(json.loads(p))
                    except json.JSONDecodeError:
                        pass
    return pd.DataFrame(rows)


def fit_loglog_slope(x: Sequence[float], y: Sequence[float]) -> float:
    """Fit a power-law slope to log-log data.

    Computes: log(y) = b * log(x) + c, returning the exponent b.
    Filters out non-positive and non-finite values before fitting.

    Args:
        x: Independent variable values (e.g., budget or samples).
        y: Dependent variable values (e.g., RMSE error).

    Returns:
        Fitted slope (exponent) b, or NaN if insufficient data.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    x = x[m]
    y = y[m]
    if x.size < 3:
        return float("nan")
    b, _ = np.polyfit(np.log10(x), np.log10(y), 1)
    return float(b)


def summarize_rmse(dfi: pd.DataFrame, baseline: float) -> pd.DataFrame:
    """Compute RMSE and error quantiles grouped by method family and budget.

    Calculates error metrics relative to a baseline value for convergence
    analysis across different estimation methods.

    Args:
        dfi: DataFrame with columns 'Estimate', 'family', 'budget'.
        baseline: True value to compute errors against.

    Returns:
        DataFrame with columns: family, budget, rmse, p16, p84, n.
    """
    dfi = dfi.copy()
    dfi["err"] = dfi["Estimate"] - float(baseline)
    dfi["abs_error"] = dfi["err"].abs()
    dfi["sq_error"] = dfi["err"] ** 2
    g = dfi.groupby(["family", "budget"], as_index=False)
    out = g.agg(
        rmse=("sq_error", lambda s: float(np.sqrt(np.mean(s)))),
        p16=("abs_error", lambda s: float(np.quantile(s, 0.16))),
        p84=("abs_error", lambda s: float(np.quantile(s, 0.84))),
        n=("abs_error", "count"),
    ).sort_values(["family", "budget"]).reset_index(drop=True)
    return out


def slope_curve(
    M_ref: float, y_ref: float, exponent: float, M_min: float, M_max: float, num: int = 200
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a reference slope line for log-log convergence plots.

    Creates points for y ~ M^exponent anchored at the reference point,
    useful for visualizing expected O(M^-1) vs O(M^-0.5) scaling.

    Args:
        M_ref: Reference x-value (budget) for anchoring.
        y_ref: Reference y-value (error) at M_ref.
        exponent: Power-law exponent (e.g., -1 for quantum, -0.5 for classical).
        M_min: Minimum x-value for the curve.
        M_max: Maximum x-value for the curve.
        num: Number of points to generate.

    Returns:
        Tuple of (M_array, y_array) for plotting.
    """
    M = np.logspace(np.log10(M_min), np.log10(M_max), num)
    y = y_ref * (M_ref / M) ** exponent
    return M, y
