"""Reference solutions by off-the-shelf convex solvers, independent of Algorithm 1.

`closest(obs, a)` is P_Omega(a), the limit of Algorithm 1 with anchor a. `smoothest(obs, a)` is the classical
least-squares declipping baseline (Harvilla and Stern, Interspeech 2014): the point of Omega whose recorded signal T x
has the least energy of the second difference, with the lost samples taken from a. Harvilla and Stern smooth the
clipped signal itself, which here is T x; on whole lost packets this criterion overshoots, so the packets are concealed.
"""
from __future__ import annotations

from dataclasses import dataclass

import clarabel
import numpy as np
import osqp
from scipy import sparse

from .chain import Observation
from .model import AMPLITUDE, filter_matrix


@dataclass(frozen=True)
class Constraints:
    """Omega = {x : eq_matrix x = eq_rhs, ineq_matrix x <= ineq_rhs}."""

    eq_matrix: sparse.csc_matrix
    eq_rhs: np.ndarray
    ineq_matrix: sparse.csc_matrix
    ineq_rhs: np.ndarray


def constraints(obs: Observation) -> Constraints:
    m = obs.y.size
    p = filter_matrix(obs).tocsr()
    keep, high, low = (np.flatnonzero(mask) for mask in (obs.unclipped, obs.high, obs.low))
    eye = sparse.identity(m, format="csr")
    ineq = sparse.vstack([-p[high], p[low], eye, -eye], format="csc")
    rhs = np.concatenate([-obs.tau * np.ones(high.size), -obs.tau * np.ones(low.size), AMPLITUDE * np.ones(2 * m)])
    return Constraints(p[keep].tocsc(), obs.y[keep], ineq, rhs)


SOLVER_SETTINGS = "clarabel tol_gap 1e-12 tol_feas 1e-12 max_iter 400; osqp eps 1e-10 polish"


def _clarabel_qp(quad: sparse.csc_matrix, lin: np.ndarray, cons: Constraints) -> np.ndarray:
    return _clarabel_qp_status(quad, lin, cons)[0]


def _clarabel_qp_status(quad: sparse.csc_matrix, lin: np.ndarray, cons: Constraints) -> tuple[np.ndarray, str]:
    """Solution and solver status; statuses other than Solved and AlmostSolved raise."""
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = settings.tol_gap_rel = 1e-12
    settings.tol_feas = 1e-12
    settings.max_iter = 400
    a = sparse.vstack([cons.eq_matrix, cons.ineq_matrix], format="csc")
    b = np.concatenate([cons.eq_rhs, cons.ineq_rhs])
    cones = [clarabel.ZeroConeT(cons.eq_rhs.size), clarabel.NonnegativeConeT(cons.ineq_rhs.size)]
    solution = clarabel.DefaultSolver(sparse.triu(quad, format="csc"), lin, a, b, cones, settings).solve()
    status = str(solution.status)
    if status not in {"Solved", "AlmostSolved"}:
        raise RuntimeError(f"Clarabel status {status}")
    return np.asarray(solution.x), status


def closest_with_status(obs: Observation, anchor: np.ndarray) -> tuple[np.ndarray, str]:
    """P_Omega(anchor) by the interior-point solver Clarabel, with the solver status."""
    m = obs.y.size
    return _clarabel_qp_status(sparse.identity(m, format="csc"), -anchor, constraints(obs))


def closest(obs: Observation, anchor: np.ndarray) -> np.ndarray:
    return closest_with_status(obs, anchor)[0]


def closest_osqp(obs: Observation, anchor: np.ndarray) -> np.ndarray:
    return closest_osqp_with_status(obs, anchor)[0]


def closest_osqp_with_status(obs: Observation, anchor: np.ndarray) -> tuple[np.ndarray, str]:
    """P_Omega(anchor) by the operator-splitting solver OSQP with solution polishing, with the solver status."""
    m = obs.y.size
    cons = constraints(obs)
    a = sparse.vstack([cons.eq_matrix, cons.ineq_matrix], format="csc")
    lower = np.concatenate([cons.eq_rhs, -np.inf * np.ones(cons.ineq_rhs.size)])
    upper = np.concatenate([cons.eq_rhs, cons.ineq_rhs])
    solver = osqp.OSQP()
    solver.setup(P=sparse.identity(m, format="csc"), q=-anchor, A=a, l=lower, u=upper, eps_abs=1e-10,
                 eps_rel=1e-10, max_iter=200000, polishing=True, verbose=False)
    result = solver.solve()
    if result.info.status_val not in (1, 2):
        raise RuntimeError(f"OSQP status {result.info.status}")
    polished = "polished" if result.info.status_polish == 1 else "not polished"
    return np.asarray(result.x), f"{result.info.status}, {polished}"


def smoothest(obs: Observation, concealment: np.ndarray) -> np.ndarray:
    """Least-squares declipping of the recorded signal with the lost samples fixed to `concealment` (for example the
    AR interpolation of the prior estimate): a declipper followed by packet loss concealment."""
    m = obs.y.size
    lost = np.flatnonzero(~obs.received)
    base = constraints(obs)
    cons = Constraints(sparse.vstack([base.eq_matrix, sparse.identity(m, format="csr")[lost]], format="csc"),
                       np.concatenate([base.eq_rhs, concealment[lost]]), base.ineq_matrix, base.ineq_rhs)
    d2 = sparse.diags([np.ones(m - 2), -2 * np.ones(m - 2), np.ones(m - 2)], [0, 1, 2], shape=(m - 2, m))
    d2t = d2 @ filter_matrix(obs)
    quad = (d2t.T @ d2t).tocsc() + 1e-9 * sparse.identity(m, format="csc")
    return _clarabel_qp(quad, np.zeros(m), cons)
