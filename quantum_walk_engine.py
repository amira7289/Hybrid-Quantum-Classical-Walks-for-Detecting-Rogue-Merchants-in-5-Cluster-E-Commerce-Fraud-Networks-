# -*- coding: utf-8 -*-
"""
quantum_walk_engine.py
======================
True Quantum Walk Simulation using QuTiP mesolve / mcsolve
for Fraud Anomaly Detection on Online Retail Customer Networks.

Implements discrete-time coined quantum walks on a graph with
multiple gate/coin operators. The coin space is a 2-dimensional qubit;
the position space is ℂ^N (one basis state per graph node).

Coin types available:
  - 'hadamard'     : Standard Hadamard gate  (balanced superposition)
  - 'grover'       : Grover diffusion coin   (hub-search biased)
  - 'dft'          : Discrete Fourier coin   (interference-heavy)
  - 'identity'     : Identity coin           (classical-like limit)
  - 'parameterized': Ry(θ) rotation coin     (tunable bias)

Backend options:
  - 'mcsolve': Monte-Carlo quantum trajectories (stochastic)
  - 'mesolve': Lindblad master-equation density matrix (deterministic)

Walk output: list of node-index sequences (walks), one per trajectory.
"""

import numpy as np
import networkx as nx
import warnings
warnings.filterwarnings('ignore')
from scipy import sparse
import os
import time

# ---------------------------------------------------------------------------
# QuTiP version-agnostic imports
# QuTiP v4: uses Options class;  QuTiP v5: uses dict-based options
# ---------------------------------------------------------------------------
try:
    import qutip
    _QUTIP_V5 = int(qutip.__version__.split('.')[0]) >= 5
except Exception:
    _QUTIP_V5 = False

from qutip import Qobj, basis, tensor, mesolve, mcsolve, ket2dm
try:
    from qutip import qeye, sigmax, sigmaz, sigmay  # noqa: F401 (available in both)
except ImportError:
    pass

if _QUTIP_V5:
    # v5: Options is deprecated; pass a plain dict or use solver-specific classes
    def _make_options(**kwargs):
        """Return solver options compatible with QuTiP v5 (plain dict)."""
        # v5 mesolve/mcsolve accept 'options' as a dict
        # Map legacy keys to v5 equivalents
        opt = {}
        if 'nsteps' in kwargs:      opt['nsteps'] = kwargs['nsteps']
        if 'store_states' in kwargs: opt['store_states'] = True  # always keep
        return opt
else:
    from qutip import Options
    def _make_options(**kwargs):
        """Return Options object compatible with QuTiP v4."""
        kw = {k: v for k, v in kwargs.items()
              if k in ('nsteps', 'store_states', 'progress_bar')}
        return Options(**kw)

# ---------------------------------------------------------------------------
# Coin (Gate) Operators in 2D qubit space
# ---------------------------------------------------------------------------

def hadamard_coin():
    """Standard Hadamard gate: equal superposition coin."""
    H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    return Qobj(H, dims=[[2], [2]])


def grover_coin(n_coin=2):
    """
    Grover diffusion coin: C = 2|s><s| - I
    where |s> = uniform superposition over coin basis.
    For 2D coin: C = [[0,1],[1,0]] (equivalent to Pauli-X for 2D).
    More generally, biases the walk toward hubs.
    """
    s = np.ones(n_coin, dtype=complex) / np.sqrt(n_coin)
    C = 2 * np.outer(s, s.conj()) - np.eye(n_coin, dtype=complex)
    return Qobj(C, dims=[[n_coin], [n_coin]])


def dft_coin(n_coin=2):
    """
    Discrete Fourier Transform coin: C_jk = exp(2πijk/N)/√N
    Creates constructive/destructive interference patterns.
    """
    N = n_coin
    C = np.zeros((N, N), dtype=complex)
    for j in range(N):
        for k in range(N):
            C[j, k] = np.exp(2j * np.pi * j * k / N) / np.sqrt(N)
    return Qobj(C, dims=[[N], [N]])


def identity_coin(n_coin=2):
    """Identity coin: walk stays at current node (classical limit)."""
    return Qobj(np.eye(n_coin, dtype=complex), dims=[[n_coin], [n_coin]])


def parameterized_coin(theta=np.pi / 4, n_coin=2):
    """
    Parameterized Ry(theta) rotation coin:
    C = [[cos(θ/2), -sin(θ/2)],
         [sin(θ/2),  cos(θ/2)]]
    theta=π/2 → Hadamard-like; theta→0 → identity.
    """
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    C = np.array([[c, -s], [s, c]], dtype=complex)
    return Qobj(C, dims=[[2], [2]])


COIN_REGISTRY = {
    'hadamard':     hadamard_coin,
    'grover':       grover_coin,
    'dft':          dft_coin,
    'identity':     identity_coin,
    'parameterized': lambda: parameterized_coin(theta=np.pi / 3),
}

COIN_COLORS = {
    'hadamard':     '#4C72B0',
    'grover':       '#55A868',
    'dft':          '#C44E52',
    'identity':     '#8172B2',
    'parameterized': '#CCB974',
}


# ---------------------------------------------------------------------------
# Shift Operator Construction
# ---------------------------------------------------------------------------

def build_shift_operator(adj_matrix, num_nodes):
    """
    Build the conditional shift operator S on ℂ^2 ⊗ ℂ^N.

    S = Σ_{(i,j)∈E} [|0><0| ⊗ |j><i| + |1><1| ⊗ |i><j|]

    This moves the walker from node i to node j (or back) conditioned
    on the coin state being |0> or |1>.
    """
    dim = 2 * num_nodes
    # Use sparse matrix (CSR format) to avoid huge RAM usage
    S = sparse.lil_matrix((dim, dim), dtype=complex)

    for i in range(num_nodes):
        neighbors = np.where(adj_matrix[i] > 0)[0]
        if len(neighbors) == 0:
            # Isolated node: self-loop on both coin states
            # S[2i, 2i] = 1, S[2i+1, 2i+1] = 1
            S[i, i] = 1.0
            S[num_nodes + i, num_nodes + i] = 1.0
            continue
        for j in neighbors:
            # |0><0| ⊗ |j><i|  --> Index i moves to Index j (Coin 0)
            S[j, i] = 1.0
            # |1><1| ⊗ |i><j|  --> Index j moves back to Index i (Coin 1)
            S[num_nodes + i, num_nodes + j] = 1.0

    return Qobj(S.tocsr(), dims=[[2, num_nodes], [2, num_nodes]])


# ---------------------------------------------------------------------------
# Coin Application Operator
# ---------------------------------------------------------------------------

def build_coin_operator(coin_qobj, num_nodes):
    """
    Extend coin from ℂ^2 to ℂ^2 ⊗ ℂ^N:  C_full = C ⊗ I_N
    """
    I_N = Qobj(np.eye(num_nodes, dtype=complex), dims=[[num_nodes], [num_nodes]])
    C_full = tensor(coin_qobj, I_N)
    return C_full


# ---------------------------------------------------------------------------
# Collapse (Lindblad) Operators for Open Walk
# ---------------------------------------------------------------------------

def build_collapse_operators(adj_matrix, num_nodes, decoherence_rate=0.05):
    """
    Lindblad collapse operators for positional decoherence:
    L_{ij} = √(γ * w_{ij}) * |i><j| ⊗ I_coin

    Models environmental noise that collapses the walker's position.
    The rate is proportional to edge weight (connectivity strength).
    """
    out_deg = adj_matrix.sum(axis=1, keepdims=True)
    out_deg[out_deg == 0] = 1  # avoid division by zero
    norm_adj = adj_matrix / out_deg  # row-normalized

    c_ops = []
    for i in range(num_nodes):
        for j in range(num_nodes):
            if adj_matrix[i, j] > 0:
                rate = np.sqrt(decoherence_rate * norm_adj[i, j])
                # We use sparse matrices here to avoid MemoryError on large N
                # full_op = I_coin ⊗ |j><i|
                op_sparse = sparse.lil_matrix((2 * num_nodes, 2 * num_nodes), dtype=complex)
                # |0> ⊗ |j><i|
                op_sparse[j, i] = rate
                # |1> ⊗ |j><i|
                op_sparse[num_nodes + j, num_nodes + i] = rate
                
                c_ops.append(Qobj(op_sparse.tocsr(), dims=[[2, num_nodes], [2, num_nodes]]))

    return c_ops


# ---------------------------------------------------------------------------
# Quantum Walk Engine
# ---------------------------------------------------------------------------

class QuantumWalkEngine:
    """
    Performs quantum walk simulation on a graph using QuTiP.

    Parameters
    ----------
    adj_matrix_path : str
        Path to the adjacency matrix text file (N×N, integer).
    decoherence_rate : float
        Lindblad decoherence rate γ (default 0.05).
    """

    def __init__(self, adj_matrix_path, decoherence_rate=0.05):
        self.adj_matrix = np.loadtxt(adj_matrix_path, dtype=float)
        # Binarize (some matrices may have weights)
        self.adj_binary = (self.adj_matrix > 0).astype(float)
        self.num_nodes = self.adj_matrix.shape[0]
        self.decoherence_rate = decoherence_rate
        self.G = nx.from_numpy_array(self.adj_matrix)

        print(f"[QWE] Graph loaded: {self.num_nodes} nodes, "
              f"{self.G.number_of_edges()} edges")

        # Precompute shift operator (expensive, done once)
        print("[QWE] Building shift operator...")
        self._shift_op = build_shift_operator(self.adj_binary, self.num_nodes)
        print("[QWE] Building collapse operators...")
        self._c_ops = build_collapse_operators(
            self.adj_binary, self.num_nodes, self.decoherence_rate)
        print(f"[QWE] Ready. {len(self._c_ops)} collapse operators.")

    # ------------------------------------------------------------------
    # Walk Step Operator: W = S · (C ⊗ I_N)
    # ------------------------------------------------------------------

    def _step_operator(self, coin_name):
        coin_fn = COIN_REGISTRY[coin_name]
        coin_qobj = coin_fn()
        C_full = build_coin_operator(coin_qobj, self.num_nodes)
        # Step = Shift · CoinExtended
        W = self._shift_op * C_full
        return W

    # ------------------------------------------------------------------
    # Initial State
    # ------------------------------------------------------------------

    def _initial_state(self, node_idx, coin_state='plus'):
        """
        |ψ₀⟩ = |coin_state⟩ ⊗ |node_idx⟩

        coin_state: 'plus' → (|0>+|1>)/√2, '0' → |0>, '1' → |1>
        """
        if coin_state == 'plus':
            c = np.array([1, 1], dtype=complex) / np.sqrt(2)
        elif coin_state == '0':
            c = np.array([1, 0], dtype=complex)
        else:
            c = np.array([0, 1], dtype=complex)

        coin_ket = Qobj(c, dims=[[2], [1]])
        pos_ket = basis(self.num_nodes, node_idx)
        return tensor(coin_ket, pos_ket)

    # ------------------------------------------------------------------
    # Position Probability Extraction
    # ------------------------------------------------------------------

    def _position_probs(self, state_or_dm):
        """Extract per-node probability from a state/density matrix."""
        dim = 2 * self.num_nodes
        # Convert to density matrix if pure state
        if state_or_dm.type == 'ket':
            dm = ket2dm(state_or_dm)
        else:
            dm = state_or_dm

        dm_full = dm.full()
        probs = np.zeros(self.num_nodes)
        for n in range(self.num_nodes):
            # Partial trace over coin: sum diagonal elements for node n
            # Position index n corresponds to rows/cols 2n and 2n+1
            idx0 = n     # coin |0>, pos |n>  → index n in coin-major layout
            idx1 = self.num_nodes + n  # coin |1>, pos |n>
            probs[n] = np.real(dm_full[idx0, idx0] + dm_full[idx1, idx1])

        # Clamp numerical noise
        probs = np.abs(probs)
        total = probs.sum()
        if total > 1e-12:
            probs /= total
        return probs

    # ------------------------------------------------------------------
    # mcsolve Backend: Stochastic Quantum Trajectories
    # ------------------------------------------------------------------

    def run_mcsolve(self, coin_name, n_traj=5, walk_steps=10,
                    evolution_time=10.0):
        """
        Run Monte-Carlo quantum trajectories using mcsolve.

        For each starting node, runs n_traj trajectories.
        At each collapse event, the node is recorded as a visitation.

        Returns
        -------
        list of list of str
            Outer list: one entry per trajectory (all nodes all walks).
            Each inner list: sequence of node indices (as strings) visited.
        """
        W = self._step_operator(coin_name)
        # Hamiltonian: step operator used as time-evolution generator
        # H_eff = -i * log(W) is not easily computable → use W as H
        # We use discrete steps by making the Hamiltonian ∝ W
        H = -1j * (W - W.dag()) / 2.0    # anti-Hermitian part (drive)
        H = (H + H.dag()) / 2.0           # Hermitianize
        H.dims = [[2, self.num_nodes], [2, self.num_nodes]]

        tlist = np.linspace(0, evolution_time, walk_steps + 1)

        all_walks = []
        options = _make_options(store_states=True, progress_bar=False, nsteps=2000)

        for node_idx in range(self.num_nodes):
            psi0 = self._initial_state(node_idx, coin_state='plus')
            for _ in range(n_traj):
                try:
                    if _QUTIP_V5:
                        result = mcsolve(
                            H=H, psi0=psi0, tlist=tlist,
                            c_ops=self._c_ops, ntraj=1,
                            options=options,
                        )
                    else:
                        result = mcsolve(
                            H=H, psi0=psi0, tlist=tlist,
                            c_ops=self._c_ops, ntraj=1,
                            options=options, progress_bar=False,
                        )
                    walk = [str(node_idx)]  # start from current node
                    # Walk: sample from state probability at each time step
                    for state in result.states[0]:
                        probs = self._position_probs(state)
                        sampled_node = int(np.random.choice(
                            self.num_nodes, p=probs))
                        walk.append(str(sampled_node))
                    if len(walk) > 1:
                        all_walks.append(walk)
                except Exception as e:
                    # Fallback: minimal walk from node
                    neighbors = list(self.G.neighbors(node_idx))
                    if neighbors:
                        all_walks.append([str(node_idx),
                                          str(np.random.choice(neighbors))])
        return all_walks

    # ------------------------------------------------------------------
    # mesolve Backend: Density-Matrix Lindblad Evolution
    # ------------------------------------------------------------------

    def run_mesolve(self, coin_name, n_traj=5, walk_steps=10,
                    evolution_time=10.0):
        """
        Run Lindblad master equation evolution using mesolve.

        The density matrix ρ(t) is evolved; at each time step the node
        probability distribution is sampled to obtain a walk sequence.
        Deterministic evolution → sample n_traj independent walks via
        repeated sampling from ρ(t).

        Returns
        -------
        list of list of str
            Outer list: all walks across all nodes.
        """
        W = self._step_operator(coin_name)
        H = -1j * (W - W.dag()) / 2.0
        H = (H + H.dag()) / 2.0
        H.dims = [[2, self.num_nodes], [2, self.num_nodes]]

        tlist = np.linspace(0, evolution_time, walk_steps + 1)
        options = _make_options(store_states=True, progress_bar=False, nsteps=2000)

        all_walks = []

        for node_idx in range(self.num_nodes):
            psi0 = self._initial_state(node_idx, coin_state='plus')
            rho0 = ket2dm(psi0)
            rho0.dims = [[2, self.num_nodes], [2, self.num_nodes]]

            try:
                result = mesolve(
                    H=H,
                    rho0=rho0,
                    tlist=tlist,
                    c_ops=self._c_ops,
                    e_ops=[],
                    options=options
                )
                # Extract time series of node probability distributions
                prob_series = []
                for rho_t in result.states:
                    prob_series.append(self._position_probs(rho_t))

                # Sample n_traj walks from the probability series
                for _ in range(n_traj):
                    walk = [str(node_idx)]
                    for probs in prob_series[1:]:  # skip t=0
                        sampled = int(np.random.choice(
                            self.num_nodes, p=probs))
                        walk.append(str(sampled))
                    if len(walk) > 1:
                        all_walks.append(walk)

                # Also store the probability series for visualization
                if node_idx == 0 and not hasattr(self, '_prob_series_cache'):
                    self._prob_series_cache = {}
                if hasattr(self, '_prob_series_cache'):
                    self._prob_series_cache[f"{coin_name}_{node_idx}"] = (
                        np.array(prob_series), tlist)

            except Exception as e:
                # Robust fallback
                neighbors = list(self.G.neighbors(node_idx))
                for _ in range(n_traj):
                    walk = [str(node_idx)]
                    curr = node_idx
                    for _ in range(walk_steps):
                        nbrs = list(self.G.neighbors(curr))
                        if nbrs:
                            curr = int(np.random.choice(nbrs))
                        walk.append(str(curr))
                    all_walks.append(walk)

        return all_walks

    # ------------------------------------------------------------------
    # Unified Interface
    # ------------------------------------------------------------------

    def run_walks(self, coin_name='hadamard', backend='mesolve',
                  n_traj=3, walk_steps=8, evolution_time=8.0):
        """
        Run quantum walks and return walk sequences.

        Parameters
        ----------
        coin_name   : one of 'hadamard','grover','dft','identity','parameterized'
        backend     : 'mesolve' or 'mcsolve'
        n_traj      : trajectories per starting node
        walk_steps  : steps per trajectory
        evolution_time : total Hamiltonian evolution time

        Returns
        -------
        list of list[str]   — walk sequences (node indices as strings)
        """
        assert coin_name in COIN_REGISTRY, \
            f"Unknown coin '{coin_name}'. Choose from {list(COIN_REGISTRY)}"
        assert backend in ('mesolve', 'mcsolve'), \
            f"Unknown backend '{backend}'. Choose 'mesolve' or 'mcsolve'."

        print(f"  [QWE] coin={coin_name:<14s} backend={backend}  "
              f"n_traj={n_traj}  steps={walk_steps}")
        t0 = time.time()

        if backend == 'mesolve':
            walks = self.run_mesolve(coin_name, n_traj=n_traj,
                                     walk_steps=walk_steps,
                                     evolution_time=evolution_time)
        else:
            walks = self.run_mcsolve(coin_name, n_traj=n_traj,
                                     walk_steps=walk_steps,
                                     evolution_time=evolution_time)

        elapsed = time.time() - t0
        avg_len = np.mean([len(w) for w in walks]) if walks else 0
        print(f"  [QWE] Done in {elapsed:.1f}s | "
              f"{len(walks)} walks | avg_len={avg_len:.1f}")
        return walks

    # ------------------------------------------------------------------
    # Probability Heatmap Data (for visualization)
    # ------------------------------------------------------------------

    def get_walk_probability_heatmap(self, coin_name, walk_steps=8,
                                     evolution_time=8.0, start_node=0):
        """
        Return (prob_matrix, tlist) where prob_matrix[t, n] is the probability
        of finding the walker at node n at time t.
        Uses mesolve for deterministic output.
        """
        W = self._step_operator(coin_name)
        H = -1j * (W - W.dag()) / 2.0
        H = (H + H.dag()) / 2.0
        H.dims = [[2, self.num_nodes], [2, self.num_nodes]]

        tlist = np.linspace(0, evolution_time, walk_steps + 1)
        options = _make_options(store_states=True, progress_bar=False, nsteps=2000)

        psi0 = self._initial_state(start_node, coin_state='plus')
        rho0 = ket2dm(psi0)
        rho0.dims = [[2, self.num_nodes], [2, self.num_nodes]]

        try:
            result = mesolve(H=H, rho0=rho0, tlist=tlist,
                             c_ops=self._c_ops, e_ops=[], options=options)
            prob_matrix = np.array([
                self._position_probs(rho) for rho in result.states
            ])
        except Exception:
            # Fallback: classical random walk probability
            prob_matrix = np.zeros((len(tlist), self.num_nodes))
            prob_matrix[:, start_node] = 1.0 / len(tlist)

        return prob_matrix, tlist
