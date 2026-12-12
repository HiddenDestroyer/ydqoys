# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""V5.0.5 equal-weight-anchored allocation-only SOCP optimizer.

The selected Top/Bottom 1% securities are immutable inputs.  This module only
allocates weights among them; it deliberately contains no beta, liquidity,
concentration, soft-risk, or additional turnover regularization terms.
"""

from __future__ import annotations

from dataclasses import dataclass

import clarabel
import numpy as np
from scipy import sparse


@dataclass(frozen=True)
class AnchoredOptimizationResult:
    weights: np.ndarray
    status: str
    objective_value: float
    expected_alpha: float
    linear_transaction_cost: float
    turnover: float
    equal_weight_volatility: float
    optimizer_volatility: float
    risk_limit: float
    risk_slack: float
    risk_binding: bool
    solver_iterations: int
    solver_primal_residual: float
    solver_dual_residual: float
    max_constraint_violation: float


def linear_transaction_cost(
    weights: np.ndarray,
    previous: np.ndarray,
    rate: float,
    *,
    forced_exit_turnover: float = 0.0,
) -> float:
    """Return ``c * sum(abs(delta weight))`` including fixed forced exits."""

    weights = np.asarray(weights, dtype=np.float64)
    previous = np.asarray(previous, dtype=np.float64)
    if weights.shape != previous.shape or weights.ndim != 1:
        raise ValueError("current and previous weights must be aligned vectors")
    if not np.isfinite(weights).all() or not np.isfinite(previous).all():
        raise ValueError("current and previous weights must be finite")
    if not np.isfinite(rate) or rate < 0.0:
        raise ValueError("linear turnover cost rate must be finite and non-negative")
    if not np.isfinite(forced_exit_turnover) or forced_exit_turnover < 0.0:
        raise ValueError("forced-exit turnover must be finite and non-negative")
    turnover = float(np.abs(weights - previous).sum() + forced_exit_turnover)
    return float(rate * turnover)


def equal_weight_base(long_mask: np.ndarray, short_mask: np.ndarray) -> np.ndarray:
    """Return the exact 50/50 long-short equal-weight portfolio."""

    long_mask = np.asarray(long_mask, dtype=bool)
    short_mask = np.asarray(short_mask, dtype=bool)
    if (
        long_mask.ndim != 1
        or long_mask.shape != short_mask.shape
        or np.any(long_mask & short_mask)
        or not np.all(long_mask | short_mask)
    ):
        raise ValueError("candidate side masks are invalid")
    long_count = int(long_mask.sum())
    short_count = int(short_mask.sum())
    if long_count == 0 or short_count == 0:
        raise ValueError("V5.0.5 requires candidates on both sides")
    weights = np.zeros(len(long_mask), dtype=np.float64)
    weights[long_mask] = 0.5 / long_count
    weights[short_mask] = -0.5 / short_count
    return weights


def _covariance_sqrt(covariance: np.ndarray) -> np.ndarray:
    matrix = np.asarray(covariance, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("covariance must be square")
    matrix = (matrix + matrix.T) / 2.0
    if not np.isfinite(matrix).all():
        raise ValueError("covariance must be finite")
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    if float(eigenvalues.min(initial=0.0)) < -1e-10:
        raise ValueError("covariance is not positive semidefinite")
    eigenvalues = np.maximum(eigenvalues, 0.0)
    # L.T @ L == covariance, so ||L w||_2 is portfolio volatility.
    return np.sqrt(eigenvalues)[:, None] * eigenvectors.T


def _bounds(
    base: np.ndarray,
    long_mask: np.ndarray,
    short_mask: np.ndarray,
    delta: float,
) -> tuple[np.ndarray, np.ndarray]:
    if not 0.0 <= float(delta) < 1.0:
        raise ValueError("delta must satisfy 0 <= delta < 1")
    lower = np.empty(len(base), dtype=np.float64)
    upper = np.empty(len(base), dtype=np.float64)
    lower[long_mask] = (1.0 - delta) * base[long_mask]
    upper[long_mask] = (1.0 + delta) * base[long_mask]
    magnitudes = np.abs(base[short_mask])
    lower[short_mask] = -(1.0 + delta) * magnitudes
    upper[short_mask] = -(1.0 - delta) * magnitudes
    return lower, upper


def _clarabel_settings(tolerance: float, max_iterations: int) -> object:
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_iter = int(max_iterations)
    settings.tol_gap_abs = float(tolerance)
    settings.tol_gap_rel = float(tolerance)
    settings.tol_feas = float(tolerance)
    settings.tol_infeas_abs = float(tolerance)
    settings.tol_infeas_rel = float(tolerance)
    return settings


def _solve_socp(
    *,
    alpha: np.ndarray,
    covariance: np.ndarray,
    previous: np.ndarray,
    long_mask: np.ndarray,
    short_mask: np.ndarray,
    linear_turnover_cost_rate: float,
    delta: float,
    risk_multiplier: float | None,
    minimize_variance: bool,
    tolerance: float,
    max_iterations: int,
    forced_exit_turnover: float = 0.0,
) -> AnchoredOptimizationResult:
    alpha = np.asarray(alpha, dtype=np.float64)
    previous = np.asarray(previous, dtype=np.float64)
    long_mask = np.asarray(long_mask, dtype=bool)
    short_mask = np.asarray(short_mask, dtype=bool)
    rows = len(alpha)
    if any(len(values) != rows for values in (previous, long_mask, short_mask)):
        raise ValueError("optimizer inputs have inconsistent lengths")
    if not np.isfinite(alpha).all() or not np.isfinite(previous).all():
        raise ValueError("alpha and previous weights must be finite")
    if linear_turnover_cost_rate < 0 or not np.isfinite(linear_turnover_cost_rate):
        raise ValueError("linear turnover cost rate must be finite and non-negative")
    if forced_exit_turnover < 0 or not np.isfinite(forced_exit_turnover):
        raise ValueError("forced-exit turnover must be finite and non-negative")
    if tolerance <= 0 or not np.isfinite(tolerance):
        raise ValueError("solver tolerance must be positive and finite")
    if int(max_iterations) <= 0:
        raise ValueError("solver maximum iterations must be positive")
    base = equal_weight_base(long_mask, short_mask)
    lower, upper = _bounds(base, long_mask, short_mask, float(delta))
    if np.asarray(covariance).shape != (rows, rows):
        raise ValueError("covariance dimensions must match candidate count")
    root = _covariance_sqrt(covariance)
    equal_weight_vol = float(np.linalg.norm(root @ base))
    if equal_weight_vol <= 0 or not np.isfinite(equal_weight_vol):
        raise ValueError("equal-weight ex-ante volatility must be positive")
    if risk_multiplier is not None and not 0.0 < float(risk_multiplier) <= 1.0:
        raise ValueError("k must satisfy 0 < k <= 1")

    # Allocation solve: x = [w (n), u (n), t], with u >= |w - previous|.
    # Minimum-volatility solve: x = [w (n), t]; turnover variables would be
    # mathematically irrelevant and are omitted for speed and conditioning.
    variables = rows + 1 if minimize_variance else rows * 2 + 1
    t_index = variables - 1
    q = np.zeros(variables, dtype=np.float64)
    if minimize_variance:
        q[t_index] = 1.0
    else:
        q[:rows] = -alpha
        q[rows : rows * 2] = float(linear_turnover_cost_rate)
    constraint_rows: list[sparse.csc_matrix] = []
    rhs: list[np.ndarray] = []
    cones: list[object] = []

    # Exact 50/50 side budgets.
    equality = np.zeros((2, variables), dtype=np.float64)
    equality[0, np.flatnonzero(long_mask)] = 1.0
    equality[1, np.flatnonzero(short_mask)] = 1.0
    constraint_rows.append(sparse.csc_matrix(equality))
    rhs.append(np.array([0.5, -0.5], dtype=np.float64))
    cones.append(clarabel.ZeroConeT(2))

    # lower <= w <= upper.
    identity = sparse.eye(rows, format="csc", dtype=np.float64)
    zeros_n1 = sparse.csc_matrix((rows, 1), dtype=np.float64)
    if minimize_variance:
        bound_a = sparse.vstack(
            [
                sparse.hstack([identity, zeros_n1], format="csc"),
                sparse.hstack([-identity, zeros_n1], format="csc"),
            ],
            format="csc",
        )
        bound_b = np.concatenate([upper, -lower])
    else:
        # u >= 0 and u >= +/- (w - previous).
        zero_nn = sparse.csc_matrix((rows, rows), dtype=np.float64)
        bound_a = sparse.vstack(
            [
                sparse.hstack([identity, zero_nn, zeros_n1], format="csc"),
                sparse.hstack([-identity, zero_nn, zeros_n1], format="csc"),
                sparse.hstack([zero_nn, -identity, zeros_n1], format="csc"),
                sparse.hstack([identity, -identity, zeros_n1], format="csc"),
                sparse.hstack([-identity, -identity, zeros_n1], format="csc"),
            ],
            format="csc",
        )
        bound_b = np.concatenate([upper, -lower, np.zeros(rows), previous, -previous])
    constraint_rows.append(bound_a)
    rhs.append(bound_b)
    cones.append(clarabel.NonnegativeConeT(len(bound_b)))

    # SOC: [t, sqrt(Sigma) w] in Q. Clarabel uses A*x + s = b.
    soc_a = np.zeros((rows + 1, variables), dtype=np.float64)
    soc_a[0, t_index] = -1.0
    soc_a[1:, :rows] = -root
    constraint_rows.append(sparse.csc_matrix(soc_a))
    rhs.append(np.zeros(rows + 1, dtype=np.float64))
    cones.append(clarabel.SecondOrderConeT(rows + 1))

    if not minimize_variance:
        # t <= k*sigma_EW; also fixes the risk multiplier without approximating
        # the quadratic inequality.
        risk_a = np.zeros((1, variables), dtype=np.float64)
        risk_a[0, t_index] = 1.0
        constraint_rows.append(sparse.csc_matrix(risk_a))
        rhs.append(np.array([float(risk_multiplier) * equal_weight_vol]))
        cones.append(clarabel.NonnegativeConeT(1))

    problem_a = sparse.vstack(constraint_rows, format="csc")
    problem_b = np.concatenate(rhs)
    solution = clarabel.DefaultSolver(
        sparse.csc_matrix((variables, variables), dtype=np.float64),
        q,
        problem_a,
        problem_b,
        cones,
        _clarabel_settings(tolerance, max_iterations),
    ).solve()
    status = str(solution.status)
    if status not in {"Solved", "AlmostSolved"} or solution.x is None:
        raise RuntimeError(f"Clarabel failed: {status}")
    values = np.asarray(solution.x, dtype=np.float64)
    if values.shape != (variables,) or not np.isfinite(values).all():
        raise RuntimeError("Clarabel returned a non-finite or malformed solution")
    primal_residual = float(solution.r_prim)
    dual_residual = float(solution.r_dual)
    feasibility_tolerance = max(5e-8, 50.0 * tolerance)
    if (
        not np.isfinite(primal_residual)
        or not np.isfinite(dual_residual)
        or primal_residual > feasibility_tolerance
        or dual_residual > feasibility_tolerance
    ):
        raise RuntimeError(
            "Clarabel residual audit failed: "
            f"primal={primal_residual:.3e}, dual={dual_residual:.3e}"
        )
    weights = values[:rows]
    t_value = float(values[t_index])
    current_turnover = float(np.abs(weights - previous).sum())
    turnover = float(current_turnover + forced_exit_turnover)
    optimizer_vol = float(np.linalg.norm(root @ weights))
    risk_limit = (
        optimizer_vol
        if minimize_variance
        else float(risk_multiplier) * equal_weight_vol
    )
    violations = [
        abs(float(weights[long_mask].sum()) - 0.5),
        abs(float(weights[short_mask].sum()) + 0.5),
        float(np.maximum(lower - weights, 0.0).max(initial=0.0)),
        float(np.maximum(weights - upper, 0.0).max(initial=0.0)),
        max(optimizer_vol - t_value, 0.0),
        max(optimizer_vol - risk_limit, 0.0),
    ]
    if not minimize_variance:
        auxiliary_turnover = values[rows : rows * 2]
        violations.extend(
            [
                float(np.maximum(-auxiliary_turnover, 0.0).max(initial=0.0)),
                float(
                    np.maximum(
                        np.abs(weights - previous) - auxiliary_turnover, 0.0
                    ).max(initial=0.0)
                ),
            ]
        )
    max_violation = float(max(violations))
    if max_violation > feasibility_tolerance:
        raise RuntimeError(
            f"Clarabel solution violates V5.0.5 constraints by {max_violation:.3e}"
        )
    expected_alpha = float(alpha @ weights)
    transaction_cost = linear_transaction_cost(
        weights,
        previous,
        linear_turnover_cost_rate,
        forced_exit_turnover=forced_exit_turnover,
    )
    return AnchoredOptimizationResult(
        weights=weights,
        status=status,
        # Report the objective in its solved orientation: minimum volatility
        # for the floor problem, maximum net expected alpha for allocation.
        objective_value=(
            optimizer_vol if minimize_variance else expected_alpha - transaction_cost
        ),
        expected_alpha=expected_alpha,
        linear_transaction_cost=transaction_cost,
        turnover=turnover,
        equal_weight_volatility=equal_weight_vol,
        optimizer_volatility=optimizer_vol,
        risk_limit=risk_limit,
        risk_slack=float(risk_limit - optimizer_vol),
        risk_binding=bool(risk_limit - optimizer_vol <= feasibility_tolerance),
        solver_iterations=int(solution.iterations),
        solver_primal_residual=primal_residual,
        solver_dual_residual=dual_residual,
        max_constraint_violation=max_violation,
    )


def minimum_variance_weights(
    covariance: np.ndarray,
    long_mask: np.ndarray,
    short_mask: np.ndarray,
    *,
    delta: float,
    tolerance: float = 1e-9,
    max_iterations: int = 1_000,
) -> AnchoredOptimizationResult:
    """Compute the exact bounded-tilt minimum-volatility portfolio."""

    rows = len(long_mask)
    return _solve_socp(
        alpha=np.zeros(rows),
        covariance=covariance,
        previous=np.zeros(rows),
        long_mask=long_mask,
        short_mask=short_mask,
        linear_turnover_cost_rate=0.0,
        delta=delta,
        risk_multiplier=None,
        minimize_variance=True,
        tolerance=tolerance,
        max_iterations=max_iterations,
    )


def optimize_anchored_weights(
    alpha: np.ndarray,
    covariance: np.ndarray,
    previous: np.ndarray,
    long_mask: np.ndarray,
    short_mask: np.ndarray,
    *,
    linear_turnover_cost_rate: float,
    delta: float,
    risk_multiplier: float,
    tolerance: float = 1e-9,
    max_iterations: int = 1_000,
    forced_exit_turnover: float = 0.0,
) -> AnchoredOptimizationResult:
    """Solve the frozen V5.0.5 allocation-only objective exactly as an SOCP."""

    return _solve_socp(
        alpha=alpha,
        covariance=covariance,
        previous=previous,
        long_mask=long_mask,
        short_mask=short_mask,
        linear_turnover_cost_rate=linear_turnover_cost_rate,
        delta=delta,
        risk_multiplier=risk_multiplier,
        minimize_variance=False,
        tolerance=tolerance,
        max_iterations=max_iterations,
        forced_exit_turnover=forced_exit_turnover,
    )
