# -*- coding: utf-8 -*-
"""
Created on Mon Mar 24 10:34:35 2025

Quantum Random Walk Embedding with Word2Vec (Optimized)
Implements Algorithm 1 (Quantum-Jumps for HQCW) via QuTiP mcsolve.
"""

import networkx as nx
import numpy as np
from gensim.models import Word2Vec
from qutip import mcsolve, Qobj, basis
import pandas as pd
import time
import os

# Try to enable GPU acceleration if available
try:
    from qutip import settings
    settings.num_cpus = os.cpu_count()  # Use all available CPU cores
    print(f"Using {settings.num_cpus} CPU cores for parallel processing")
except:
    print("Using default CPU settings")

# ---------------------------------------------------------------------------
# Algorithm 1 (Quantum-Jumps for HQCW) -- 17 steps → clustered_quantum.py
# ---------------------------------------------------------------------------
#  Step 1:  t = 0
#  Step 2:  |ψ⟩ = |j⟩  (initial node j)
#  Step 3:  count = 0
#  Step 4:  For all (k,l): p_kl = α * A_lk * Δt * |⟨l|ψ⟩|²
#  Step 5:  P = Σ_kl p_kl
#  Step 6:  Sample r ∈ [0, 1]
#  Step 7:  If r ≥ P → go to Step 15 (coherent evolution)
#  Step 8:  Define index n (map (k,l) to single index)
#  Step 9:  Compute cumulative P_n
#  Step 10: Find n such that P_n ≤ r < P_{n+1}  (which jump (k→l))
#  Step 11: |ψ⟩ = |l⟩  (state collapse to node l)
#  Step 12: Store l as visited site (append to walk)
#  Step 13: count = count + 1
#  Step 14: If count < L_walk go to Step 4; else end trajectory
#  Step 15: Coherent evolution: |ψ⟩ → (1 - iHΔt - decay)|ψ⟩
#  Step 16: Normalize |ψ⟩
#  Step 17: If count < L_walk go to Step 4; else end trajectory
#
# In this file: Steps 1–3, 11–13, 14/17 are explicit; Steps 4–10, 15–16
# are performed inside QuTiP mcsolve (H, c_ops, tlist).
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Helper: Create Hamiltonian and Collapse Operators (for Steps 4, 15–16)
# ---------------------------------------------------------------------------
def prepare_quantum_operators(adj_matrix, alpha):
    """Build H and L_ij (collapse ops) for Algorithm 1. Used by mcsolve for Steps 4–10, 15–16."""
    num_nodes = adj_matrix.shape[0]
    hamiltonian = Qobj(adj_matrix)   # H for coherent evolution (Step 15)

    out_degrees = adj_matrix.sum(axis=1)
    transition_matrix = adj_matrix / out_degrees[:, None]   # for p_kl (Step 4)

    # L_ij = |j⟩⟨i| with rate √(transition i→j): when collapse fires → Step 11 |ψ⟩=|l⟩
    collapse_operators = []
    for i in range(num_nodes):
        for j in range(num_nodes):
            if adj_matrix[i, j] > 0:
                rate = np.sqrt(transition_matrix[i, j])
                L_ij = rate * basis(num_nodes, j) * basis(num_nodes, i).dag()
                collapse_operators.append(L_ij)

    return hamiltonian, collapse_operators

# ---------------------------------------------------------------------------
# Quantum Walk for One Node (Algorithm 1 per trajectory)
# ---------------------------------------------------------------------------
def quantum_jumps_single_node(hamiltonian, collapse_operators, num_nodes, evolution_time, num_traj, alpha, node):
    """Run num_traj trajectories from `node`. Each trajectory = list of nodes (Steps 12, 14, 17)."""
    # Step 11 → land in state l: L_ij has nonzero at (j,i); we need target j (state after jump)
    def find_state_after_jump(L_op):
        mat = L_op.full()
        for row in range(mat.shape[0]):
            for col in range(mat.shape[1]):
                if np.abs(mat[row, col]) > 1e-12:
                    return row  # target node l (ket part of |j⟩⟨i|)
        return 0

    options = {
        'store_states': False,
        'progress_bar': False,
        'num_cpus': os.cpu_count()
    }
    list_states_after_jumps = []

    # Steps 1, 4–10, 15–16: mcsolve runs loop; tlist sets evolution window (Step 14/17)
    tlist = np.linspace(0, evolution_time, int(evolution_time * 10))

    for _ in range(num_traj):
        # Steps 2–3: initial state |ψ⟩=|j⟩, count implicit in number of jumps
        # Steps 4–10, 15–16: inside mcsolve (H, c_ops, r and P, cumulative choice, coherent evolution)
        resultmc = mcsolve(
            H=(1 - alpha) * hamiltonian,
            state=basis(num_nodes, node),   # Step 2: |ψ⟩ = |j⟩
            tlist=tlist,
            c_ops=[np.sqrt(alpha) * L for L in collapse_operators],
            ntraj=1,
            options=options,
        )

        # Steps 11–13: for each collapse event → which l (Step 11), store l (Step 12), count++ (Step 13)
        states_after_jumps = []
        for coll in resultmc.col_which[0]:   # which collapse (k→l) fired (Step 10)
            l = find_state_after_jump(collapse_operators[coll])   # Step 11: |ψ⟩ = |l⟩
            states_after_jumps.append(l)     # Step 12: store visited site l

        list_states_after_jumps.append(states_after_jumps)   # one walk per trajectory (Step 14/17)

    return list_states_after_jumps

# ---------------------------------------------------------------------------
# Main Execution
# ---------------------------------------------------------------------------

import os

# Load the adjacency matrix from the Datasets folder (robust path)
repo_root = os.path.dirname(__file__)
adj_path = os.path.join(repo_root, 'Datasets', 'adjacency_matrix.txt')
adj_matrix = np.loadtxt(adj_path, dtype=int)
G = nx.from_numpy_array(adj_matrix)

print(f"Number of nodes in the graph: {G.number_of_nodes()}")

edges = nx.to_pandas_edgelist(G).rename(columns={'source': 'subject', 'target': 'object'})
nodes = pd.DataFrame({"name": list(G.nodes)})
nodes["type"] = 0  # Optional dummy column

# Parameters
alpha = None
total_time = 14.5
num_traj = 10
num_nodes = adj_matrix.shape[0]

# Iterate a few alpha values (0.1, 0.2, 0.3)
for i in range(1, 4):
    start_time = time.time()

    alpha = 0.1 * i
    evolution_time = total_time
    print(f"Alpha = {alpha:.1f}")
    print(f"Evolution time: {evolution_time:.2f} seconds")

    # Precompute H and c_ops (Algorithm 1: used in Steps 4, 15–16)
    hamiltonian, collapse_operators = prepare_quantum_operators(adj_matrix, alpha)

    # Generate quantum walks: one trajectory per (node, traj) → each walk = [j, l1, l2, ...] (Steps 12, 14, 17)
    Qwalks = []
    for node in G.nodes():
        print(f"[Node {node}]")
        jumps = quantum_jumps_single_node(hamiltonian, collapse_operators, num_nodes, evolution_time, num_traj, alpha, node)
        if jumps:
            # Each trajectory = list of visited sites l (Step 12); initial node implicit per starting node
            Qwalks.extend([[str(n) for n in walk] for walk in jumps])

    total_jumps = sum(len(walk) for walk in Qwalks)
    total_walks = len(Qwalks)
    ave_jumps_per_walk = total_jumps / total_walks if total_walks > 0 else 0
    print(f"\nAverage jumps per walk: {ave_jumps_per_walk:.2f}")

    # write Qwalks to file in repo root
    out_fname = os.path.join(repo_root, f"Qwalks_alpha_{int(alpha*10)}_traj_{num_traj}_j_{int(ave_jumps_per_walk)}.txt")
    with open(out_fname, 'w', encoding='utf-8') as fout:
        for walk in Qwalks:
            fout.write(" ".join(walk) + "\n")

    end_time = time.time()
    print(f"\nExecution time: {end_time - start_time:.2f} seconds")

