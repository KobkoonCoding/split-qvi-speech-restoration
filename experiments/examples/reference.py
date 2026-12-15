"""Reference limits p = P_Omega(0) for both examples, each computed two independent ways and certified by KKT."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import osqp
import scipy.sparse as sp

from . import example1 as e1
from . import example2 as e2
from .common import Certificate, kkt_certificate, project_dual, project_osqp


@dataclass(frozen=True)
class Reference1:
    p: np.ndarray
    certificate: Certificate
    dist_osqp: float  # ||x_osqp - p||
    dist_dual: float  # ||x_dual - p||
    same_active_set: bool


def reference1(ex: e1.Example1) -> Reference1:
    poly = ex.polyhedron()
    anchor = np.zeros(ex.spec.n)
    x_osqp, x_dual = project_osqp(poly, anchor), project_dual(poly, anchor)
    c_osqp = kkt_certificate(poly, anchor, x_osqp)
    c_dual = kkt_certificate(poly, anchor, x_dual)
    same = bool(np.array_equal(c_osqp.active_lower, c_dual.active_lower)
                and np.array_equal(c_osqp.active_upper, c_dual.active_upper))
    p = c_osqp.x
    return Reference1(p, c_osqp, float(np.linalg.norm(x_osqp - p)), float(np.linalg.norm(x_dual - p)), same)


@dataclass(frozen=True)
class Reference2:
    p: np.ndarray  # coefficients of p_h on the mesh
    kkt: e2.KKTSolution
    dist_osqp: float  # ||x_osqp - p_h||
    nu_osqp: np.ndarray  # multipliers recovered from OSQP


def _osqp_discrete(cons: e2.Constraints) -> tuple[np.ndarray, np.ndarray]:
    M = cons.lo.size
    A = sp.vstack([sp.identity(M), sp.csr_matrix(cons.rows)]).tocsc()
    solver = osqp.OSQP()
    solver.setup(P=sp.identity(M, format="csc"), q=np.zeros(M), A=A,
                 l=np.concatenate([cons.lo, cons.L]), u=np.concatenate([cons.hi, cons.U]),
                 eps_abs=1e-12, eps_rel=1e-12, max_iter=400000, polishing=True, verbose=False)
    res = solver.solve()
    if res.info.status != "solved":
        raise RuntimeError(f"OSQP: {res.info.status}")
    return np.asarray(res.x), -np.asarray(res.y[M:])  # x = -A^T y, so nu = -y on the moment rows


def reference2(d: e2.Discrete) -> Reference2:
    cons = d.constraint_data()
    x_osqp, nu_osqp = _osqp_discrete(cons)
    status = e2._status(cons.rows @ x_osqp, cons.L, cons.U, 1e-7)
    kkt = e2.solve_kkt(e2.discrete_moments(cons), cons.L, cons.U, status, nu_osqp)
    p = e2.discrete_solution(cons, kkt.nu)
    return Reference2(p, kkt, float(np.linalg.norm(x_osqp - p)), nu_osqp)


def reference2_continuum(status: np.ndarray, nu0: np.ndarray) -> e2.KKTSolution:
    out = e2.output_block()
    L, U = e2.continuum_targets(out)
    return e2.solve_kkt(e2.continuum_moments(out), L, U, status, nu0)


def continuum_projection_coeffs(nu: np.ndarray, mesh: e2.Mesh) -> np.ndarray:
    """Coefficients of P_h p (cell averages of the continuum solution, high-order quadrature)."""
    x = e2.continuum_x(nu, e2.output_block())
    return mesh.coeffs_from_averages(mesh.averages(x, order=10))


def continuum_norm2(nu: np.ndarray) -> float:
    x = e2.continuum_x(nu, e2.output_block())
    return e2.integrate(lambda t: float(x(t) ** 2))
