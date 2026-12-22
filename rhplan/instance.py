"""Generate and validate synthetic directed storage networks with regional partitions.

A network is a directed graph of ``n_nodes`` storage nodes. Flow moves along internal
directed edges and leaves the network through outlet edges. Node levels evolve as

    s_{k+1} = s_k + B @ a_k + x_k

where ``a_k`` holds the flows on all internal edges followed by all outlet edges, and
``x_k`` is the exogenous inflow at each node.

Conventions:

* Internal edge ``e = (i, j)`` occupies column ``e`` of ``B``: ``B[i, e] = -1``, ``B[j, e] = +1``.
* Outlet ``o`` at node ``i`` occupies column ``E + o``: ``B[i, E + o] = -1`` and no +1 entry.
* ``capacity`` has length ``E + O`` in the same column order as ``B``.
* ``Phi[k, i] = 1`` if node ``i`` is in region ``k``, else 0.
"""

from __future__ import annotations

import functools
import itertools
import math
import numbers
from dataclasses import dataclass
from typing import Optional

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog


@dataclass(frozen=True)
class Instance:
    n_nodes: int
    n_regions: int
    edges: np.ndarray  # (E, 2) int: internal directed edges (i, j)
    outlet_nodes: np.ndarray  # (O,) int: node index of each outlet edge
    B: np.ndarray  # (n_nodes, E + O) float incidence matrix, conventions above
    capacity: np.ndarray  # (E + O,) float, all > 0
    storage: np.ndarray  # (n_nodes,) float, all > 0
    region: np.ndarray  # (n_nodes,) int in [0, n_regions)
    Phi: np.ndarray  # (n_regions, n_nodes) float region aggregation matrix
    inflow_mean: np.ndarray  # (n_nodes,) float, all >= 0, at least one > 0
    inflow_std: np.ndarray  # (n_nodes,) float, all >= 0
    s0: np.ndarray  # (n_nodes,) float, 0 <= s0 <= storage
    capacity_scale: float
    seed: int
    # Provenance of the region assignment: arm, candidate count, selected index, rng key.
    # None for instances built without the field (hand-made fixtures); not part of the network.
    partition_info: Optional[dict] = None

    @property
    def n_edges(self) -> int:
        """Number of internal edges E."""
        return int(np.shape(self.edges)[0])

    @property
    def n_outlets(self) -> int:
        """Number of outlet edges O."""
        return int(np.shape(self.outlet_nodes)[0])

    @property
    def n_actions(self) -> int:
        """Length of an action vector, E + O."""
        return self.n_edges + self.n_outlets


# --------------------------------------------------------------------------------------------
# Generator
# --------------------------------------------------------------------------------------------

# Ranges of the base (capacity_scale = 1) draws. Units are arbitrary but consistent.
_EDGE_CAP_RANGE = (0.5, 2.0)
_OUTLET_CAP_RANGE = (1.0, 3.0)
_STORAGE_RANGE = (5.0, 20.0)
_S0_FRACTION_RANGE = (0.2, 0.6)
_INFLOW_ACTIVE_PROB = 0.7
_INFLOW_RAW_RANGE = (0.2, 1.0)
_INFLOW_CV_RANGE = (0.1, 0.5)
# Total mean inflow / total base outlet capacity. Upper end < 0.5 keeps the drainability
# requirement with a margin that float rounding cannot erode.
_LOAD_RATIO_RANGE = (0.2, 0.4)


PARTITIONS = ("random", "connected", "connected_outlet")
_PARTITION_CODE = {"connected": 1, "connected_outlet": 2}
_PARTITION_STREAM = 0x504152  # "PAR": the partition rng key is (seed, _PARTITION_STREAM, n, R, code)
_MAX_BALANCED_PARTITIONS = 2_000_000


class NoAdmissiblePartition(ValueError):
    """The network has no balanced partition that meets the requested arm (connected, and for connected_outlet an
    outlet in every region). Carries the arm and the candidate count (0)."""

    def __init__(self, message: str, arm: str, seed: int, n_nodes: int, n_regions: int):
        super().__init__(message)
        self.arm, self.seed, self.n_nodes, self.n_regions = arm, seed, n_nodes, n_regions


def _as_int(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def _as_real(name: str, value) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


def _frozen(arr: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(arr)
    arr.setflags(write=False)
    return arr


def _undirected_adjacency(n: int, edges: np.ndarray) -> list:
    g = [set() for _ in range(n)]
    for i, j in np.asarray(edges):
        g[int(i)].add(int(j))
        g[int(j)].add(int(i))
    return g


def _weakly_connected(g: list, nodes) -> bool:
    nodes = set(nodes)
    start = next(iter(nodes))
    seen, stack = {start}, [start]
    while stack:
        u = stack.pop()
        for v in g[u]:
            if v in nodes and v not in seen:
                seen.add(v)
                stack.append(v)
    return seen == nodes


def n_balanced_partitions(n: int, size: int) -> int:
    """Number of partitions of n labelled nodes into n / size unordered groups of equal size."""
    k = n // size
    return math.factorial(n) // (math.factorial(size) ** k * math.factorial(k))


def admissible_partitions(n: int, n_regions: int, edges: np.ndarray, outlet_nodes: np.ndarray,
                          require_outlet: bool) -> list:
    """Every balanced partition of the nodes into regions that are weakly connected (undirected induced subgraph) and,
    with ``require_outlet``, hold at least one outlet node. Equal region sizes only (``n % n_regions == 0``).

    Canonical form and order: a partition is a tuple of regions, each a sorted tuple of nodes, regions ordered by
    smallest node, so label k is the region with the k-th smallest minimum. The list order is the order of the
    recursion below (first node of the remaining nodes plus every combination of its partners, lexicographic); it
    depends only on (n, size), so a selected index is reproducible."""
    if n % n_regions:
        raise ValueError(f"connected partitions need n_nodes divisible by n_regions, got {n} and {n_regions}")
    size = n // n_regions
    if n_balanced_partitions(n, size) > _MAX_BALANCED_PARTITIONS:
        raise ValueError(f"{n_balanced_partitions(n, size)} balanced partitions of {n} nodes into {n_regions}: too many to enumerate")
    g = _undirected_adjacency(n, edges)
    outl = set(int(o) for o in outlet_nodes)
    ok_cache: dict = {}

    def ok(S):
        if S not in ok_cache:
            ok_cache[S] = _weakly_connected(g, S) and (not require_outlet or bool(outl & set(S)))
        return ok_cache[S]

    def rec(nodes):
        if not nodes:
            yield ()
            return
        first = nodes[0]
        for rest in itertools.combinations(nodes[1:], size - 1):
            S = (first,) + rest
            if not ok(S):
                continue
            rem = tuple(x for x in nodes[1:] if x not in rest)
            for tail in rec(rem):
                yield (S,) + tail

    return list(rec(tuple(range(n))))


def region_diagnostics(inst: "Instance") -> list:
    """Per region: nodes, weak connectivity of the induced undirected subgraph, outlet count, and whether every node
    has a directed path to an in-region outlet inside the region (outlet coverage is not drainage: weak connectivity
    gives no directed route)."""
    n = int(inst.n_nodes)
    region = np.asarray(inst.region)
    g = _undirected_adjacency(n, inst.edges)
    outl = set(int(o) for o in inst.outlet_nodes)
    out = []
    for r in range(int(inst.n_regions)):
        nodes = [int(i) for i in np.flatnonzero(region == r)]
        members = set(nodes)
        in_region = [o for o in nodes if o in outl]
        # reverse reachability from the in-region outlets along directed edges inside the region
        radj = {i: set() for i in nodes}
        for i, j in np.asarray(inst.edges):
            i, j = int(i), int(j)
            if i in members and j in members:
                radj[j].add(i)
        seen, stack = set(in_region), list(in_region)
        while stack:
            u = stack.pop()
            for v in radj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        out.append(dict(region=r, nodes=nodes, connected=bool(_weakly_connected(g, nodes)) if nodes else False,
                        n_outlets=len(in_region), directed_route_all=bool(seen == members)))
    return out


def generate_instance(
    n_nodes: int,
    n_regions: int,
    seed: int = 0,
    capacity_scale: float = 1.0,
    outlet_fraction: float = 0.3,
    extra_edge_prob: float = 0.15,
    partition: str = "random",
) -> Instance:
    """Generate a random instance.

    Requirements (all must hold for every valid input):

    * Valid inputs: ``n_nodes >= 2``, ``1 <= n_regions <= n_nodes``, ``capacity_scale > 0``,
      ``0 < outlet_fraction <= 1``, ``0 <= extra_edge_prob <= 1``. Otherwise raise ``ValueError``.
    * Deterministic: the same arguments give identical arrays. Use only
      ``np.random.default_rng(seed)``; no global random state.
    * ``capacity_scale`` multiplies every capacity and changes nothing else: two calls that differ only
      in ``capacity_scale`` return identical arrays apart from ``capacity``, which differs by exactly that
      ratio.
    * Edges: no self-loops, no duplicate (i, j) pairs; the graph is weakly connected; every node has a
      directed path to at least one outlet node.
    * Outlets: ``max(1, round(outlet_fraction * n_nodes))`` outlets on distinct nodes.
    * Regions: every region is non-empty and region sizes differ by at most one.
    * Drainability at the base scale: total mean inflow is at most half the total outlet capacity
      that the same arguments give at ``capacity_scale = 1``. (At smaller scales the network may be
      undrainable on purpose: that is the saturated regime.)
    * ``s0`` lies in ``[0, storage]`` elementwise.
    * ``partition``: ``"random"`` (default) keeps the balanced random assignment above. ``"connected"`` replaces it by
      a balanced partition whose regions are weakly connected, drawn uniformly from the enumerated set of such
      partitions with its own rng stream; ``"connected_outlet"`` also requires an outlet node in every region.
      Everything else (network, capacities, levels, inflows, outlets) is bit-identical across the three, because the
      random permutation is still drawn and the partition stream is separate. Equal region sizes only
      (``n_nodes % n_regions == 0``). Raises ``NoAdmissiblePartition`` (a ``ValueError``) when no partition qualifies.
      ``Instance.partition_info`` records arm, candidate count, selected index and rng key.
    """
    n = _as_int("n_nodes", n_nodes)
    R = _as_int("n_regions", n_regions)
    seed_i = _as_int("seed", seed)
    scale = _as_real("capacity_scale", capacity_scale)
    out_frac = _as_real("outlet_fraction", outlet_fraction)
    p_extra = _as_real("extra_edge_prob", extra_edge_prob)
    if n < 2:
        raise ValueError(f"n_nodes must be >= 2, got {n}")
    if not 1 <= R <= n:
        raise ValueError(f"n_regions must be in [1, n_nodes={n}], got {R}")
    if not scale > 0:
        raise ValueError(f"capacity_scale must be > 0, got {scale}")
    if not 0 < out_frac <= 1:
        raise ValueError(f"outlet_fraction must be in (0, 1], got {out_frac}")
    if not 0 <= p_extra <= 1:
        raise ValueError(f"extra_edge_prob must be in [0, 1], got {p_extra}")
    if seed_i < 0:
        raise ValueError(f"seed must be >= 0, got {seed_i}")
    if partition not in PARTITIONS:
        raise ValueError(f"partition must be one of {PARTITIONS}, got {partition!r}")

    # Every draw below is independent of capacity_scale, so scale only touches `capacity`.
    rng = np.random.default_rng(seed_i)

    # Outlets on distinct nodes.
    O = max(1, int(round(out_frac * n)))
    outlet_nodes = np.sort(rng.choice(n, size=O, replace=False)).astype(np.int64)

    # Spanning in-tree rooted at an outlet: nodes are attached in random order, each by an edge
    # pointing to an already-attached node. Every node then has a directed path to the root
    # (an outlet), and the graph is weakly connected.
    root = int(outlet_nodes[rng.integers(O)])
    others = rng.permutation(np.setdiff1d(np.arange(n), [root]))
    order = np.concatenate([[root], others])
    adj = np.zeros((n, n), dtype=bool)
    for pos in range(1, n):
        child = int(order[pos])
        parent = int(order[rng.integers(pos)])
        adj[child, parent] = True

    # Extra edges: every other ordered pair (i, j), i != j, independently with prob p_extra.
    extra = rng.random((n, n)) < p_extra
    np.fill_diagonal(extra, False)
    adj |= extra
    ii, jj = np.nonzero(adj)  # row-major, so edges are sorted lexicographically
    edges = np.stack([ii, jj], axis=1).astype(np.int64)
    E = edges.shape[0]

    B = np.zeros((n, E + O), dtype=float)
    B[edges[:, 0], np.arange(E)] = -1.0
    B[edges[:, 1], np.arange(E)] = 1.0
    B[outlet_nodes, E + np.arange(O)] = -1.0

    # Base capacities (scale 1); the returned capacity is base * scale.
    base_capacity = np.concatenate(
        [rng.uniform(*_EDGE_CAP_RANGE, size=E), rng.uniform(*_OUTLET_CAP_RANGE, size=O)]
    )
    capacity = base_capacity * scale

    storage = rng.uniform(*_STORAGE_RANGE, size=n)
    s0 = np.clip(storage * rng.uniform(*_S0_FRACTION_RANGE, size=n), 0.0, storage)

    # Regions: balanced sizes (differ by at most one), random assignment.
    region = rng.permutation(np.arange(n) % R).astype(np.int64)
    Phi = np.zeros((R, n), dtype=float)
    Phi[region, np.arange(n)] = 1.0

    # Inflows: a random subset of nodes (at least one) receives inflow, rescaled so that the
    # total mean inflow is a fixed fraction (< 1/2) of the total base outlet capacity.
    active = rng.random(n) < _INFLOW_ACTIVE_PROB
    active[rng.integers(n)] = True
    raw = rng.uniform(*_INFLOW_RAW_RANGE, size=n) * active
    load_ratio = rng.uniform(*_LOAD_RATIO_RANGE)
    total_outlet_cap = float(base_capacity[E:].sum())
    inflow_mean = raw * (load_ratio * total_outlet_cap / raw.sum())
    inflow_std = inflow_mean * rng.uniform(*_INFLOW_CV_RANGE, size=n)

    info = dict(arm=partition)
    if partition != "random":
        cands = admissible_partitions(n, R, edges, outlet_nodes, partition == "connected_outlet")
        if not cands:
            raise NoAdmissiblePartition(
                f"no balanced {'connected' if partition == 'connected' else 'connected, outlet-in-every-region'} "
                f"partition of {n} nodes into {R} regions for seed {seed_i}", partition, seed_i, n, R)
        key = [seed_i, _PARTITION_STREAM, n, R, _PARTITION_CODE[partition]]
        idx = int(np.random.default_rng(np.random.SeedSequence(key)).integers(len(cands)))
        region = np.empty(n, dtype=np.int64)
        for label, nodes in enumerate(cands[idx]):
            region[list(nodes)] = label
        Phi = np.zeros((R, n), dtype=float)
        Phi[region, np.arange(n)] = 1.0
        info.update(n_candidates=len(cands), selected_index=idx, rng_key=key)

    return Instance(
        n_nodes=n,
        n_regions=R,
        edges=_frozen(edges),
        outlet_nodes=_frozen(outlet_nodes),
        B=_frozen(B),
        capacity=_frozen(capacity),
        storage=_frozen(storage),
        region=_frozen(region),
        Phi=_frozen(Phi),
        inflow_mean=_frozen(inflow_mean),
        inflow_std=_frozen(inflow_std),
        s0=_frozen(s0),
        capacity_scale=scale,
        seed=seed_i,
        partition_info=info,
    )


def is_feasible(inst: Instance, s: np.ndarray, x_seq: np.ndarray, tol: float = 1e-9) -> bool:
    """Exact horizon feasibility check.

    Return True iff there exist actions ``a_0, ..., a_{H-1}`` with ``0 <= a_k <= inst.capacity`` such that
    the levels ``s_{k+1} = s_k + inst.B @ a_k + x_seq[k]`` (starting from ``s_0 = s``) satisfy
    ``0 <= s_{k+1} <= inst.storage`` for every ``k = 0, ..., H-1``. ``x_seq`` has shape ``(H, n_nodes)``
    with ``H >= 1``. Constraints may be violated by at most ``tol``. Must be exact (decided by solving a
    feasibility linear program), not a heuristic. Raise ``ValueError`` on shape mismatch.
    """
    B = np.asarray(inst.B, dtype=float)
    cap = np.asarray(inst.capacity, dtype=float)
    storage = np.asarray(inst.storage, dtype=float)
    n = int(inst.n_nodes)
    if B.ndim != 2 or B.shape[0] != n:
        raise ValueError(f"inst.B has shape {B.shape}, expected ({n}, n_actions)")
    m = B.shape[1]
    if cap.shape != (m,) or storage.shape != (n,):
        raise ValueError("inst.capacity / inst.storage shapes do not match inst.B")
    s = np.asarray(s, dtype=float)
    x_seq = np.asarray(x_seq, dtype=float)
    if s.shape != (n,):
        raise ValueError(f"s has shape {s.shape}, expected ({n},)")
    if x_seq.ndim != 2 or x_seq.shape[1] != n or x_seq.shape[0] < 1:
        raise ValueError(f"x_seq has shape {x_seq.shape}, expected (H, {n}) with H >= 1")
    tol = float(tol)
    if not tol >= 0 or not math.isfinite(tol):
        raise ValueError(f"tol must be a finite number >= 0, got {tol}")
    if not (np.all(np.isfinite(s)) and np.all(np.isfinite(x_seq))):
        raise ValueError("s and x_seq must be finite")
    H = x_seq.shape[0]

    # Cheap exact certificate first: doing nothing.
    if _max_violation(B, cap, storage, s, x_seq, np.zeros((H, m))) <= tol:
        return True

    # LP over z = [a_0..a_{H-1}, s_1..s_H, t]:  minimise t subject to
    #   s_{k+1} - s_k - B a_k = x_k        (s_0 = s fixed)
    #   -s_{k+1} - t <= 0,  s_{k+1} - t <= storage,  0 <= a_k <= capacity,  t free.
    # t* is the smallest uniform violation of the level bounds, so the horizon is feasible
    # within tol iff t* <= tol. A negative t* means a strictly interior plan exists; minimising
    # t (rather than just finding any point) pushes the plan inward and makes verification robust.
    I_n = sp.identity(n, format="csr")
    A_act = sp.kron(sp.identity(H, format="csr"), -sp.csr_matrix(B))
    shift = sp.identity(H, format="csr") - sp.eye(H, k=-1, format="csr")
    A_lvl = sp.kron(shift, I_n)
    A_eq = sp.hstack([A_act, A_lvl, sp.csr_matrix((H * n, 1))], format="csr")
    b_eq = x_seq.reshape(-1).copy()
    b_eq[:n] += s

    zeros_a = sp.csr_matrix((H * n, H * m))
    ones_t = sp.csr_matrix(np.ones((H * n, 1)))
    I_Hn = sp.identity(H * n, format="csr")
    A_ub = sp.vstack(
        [sp.hstack([zeros_a, -I_Hn, -ones_t]), sp.hstack([zeros_a, I_Hn, -ones_t])], format="csr"
    )
    b_ub = np.concatenate([np.zeros(H * n), np.tile(storage, H)])

    c = np.zeros(H * m + H * n + 1)
    c[-1] = 1.0
    bounds = np.empty((c.size, 2))
    bounds[: H * m, 0] = 0.0
    bounds[: H * m, 1] = np.tile(cap, H)
    bounds[H * m :, 0] = -np.inf
    bounds[H * m :, 1] = np.inf

    t_star = None
    for method in ("highs-ds", "highs-ipm", "highs"):
        options = {"presolve": True}
        if method != "highs-ipm":
            options.update(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10)
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds,
                      method=method, options=options)
        if res.status == 2:  # infeasible: impossible here (t is free), but be explicit
            return False
        if res.status != 0 or res.x is None:
            continue
        a = res.x[: H * m].reshape(H, m)
        # Ground-truth check of the returned plan by forward simulation.
        if _max_violation(B, cap, storage, s, x_seq, a) <= tol:
            return True
        if _max_violation(B, cap, storage, s, x_seq, np.clip(a, 0.0, cap)) <= tol:
            return True
        t_star = float(res.fun)
        if t_star > tol:
            return False
        # Optimal value says feasible but the plan failed verification by a hair (solver
        # round-off). Try the next method before falling back to the LP's verdict.
    if t_star is None:
        raise RuntimeError("feasibility LP could not be solved")
    return t_star <= tol


def _max_violation(B, cap, storage, s, x_seq, a) -> float:
    """Largest violation of the action and level bounds along the rollout of plan ``a``."""
    viol = max(float(np.max(-a)), float(np.max(a - cap)), 0.0)
    level = s.copy()
    for k in range(x_seq.shape[0]):
        level = level + B @ a[k] + x_seq[k]
        viol = max(viol, float(np.max(-level)), float(np.max(level - storage)))
    return viol
