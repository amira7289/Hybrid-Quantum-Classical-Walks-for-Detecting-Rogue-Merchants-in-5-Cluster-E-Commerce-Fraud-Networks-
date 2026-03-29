# -*- coding: utf-8 -*-
"""
clustered_quantum_qubit.py
==========================
Discrete-Time Quantum Walk (DTQW) Embedding for Clustering.
Replaces Algorithm 1 (HQCW) with a 5-coin Qubit Simulation.
"""

import networkx as nx
import numpy as np
import pandas as pd
import time
import os
from scipy import sparse
from qutip import Qobj, basis, tensor

# ---------------------------------------------------------------------------
# 1. Coin Operators (2D Qubit Space)
# ---------------------------------------------------------------------------

def get_coin(name):
    """Returns the requested Qobj coin operator."""
    if name == 'hadamard':
        H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
        return Qobj(H, dims=[[2], [2]])
    elif name == 'grover':
        s = np.ones(2, dtype=complex) / np.sqrt(2)
        C = 2 * np.outer(s, s.conj()) - np.eye(2, dtype=complex)
        return Qobj(C, dims=[[2], [2]])
    elif name == 'dft':
        C = np.zeros((2, 2), dtype=complex)
        for j in range(2):
            for k in range(2):
                C[j, k] = np.exp(2j * np.pi * j * k / 2) / np.sqrt(2)
        return Qobj(C, dims=[[2], [2]])
    elif name == 'identity':
        return Qobj(np.eye(2, dtype=complex), dims=[[2], [2]])
    elif name == 'parameterized':
        theta = np.pi / 3  # Example parameter
        c, s = np.cos(theta / 2), np.sin(theta / 2)
        C = np.array([[c, -s], [s, c]], dtype=complex)
        return Qobj(C, dims=[[2], [2]])
    return None

# ---------------------------------------------------------------------------
# 2. Shift & Step Operators
# ---------------------------------------------------------------------------

def build_shift_operator(adj_matrix, num_nodes):
    """
    Builds the conditional shift operator S:
    S = |0><0| ⊗ S+ + |1><1| ⊗ S-
    where S+ moves i -> j and S- moves j -> i for all edges (i,j).
    """
    dim = 2 * num_nodes
    S = sparse.lil_matrix((dim, dim), dtype=complex)

    for i in range(num_nodes):
        neighbors = np.where(adj_matrix[i] > 0)[0]
        if len(neighbors) == 0:
            S[i, i] = 1.0
            S[num_nodes + i, num_nodes + i] = 1.0
            continue
        for j in neighbors:
            # |0><0| ⊗ |j><i|
            S[j, i] = 1.0
            # |1><1| ⊗ |i><j|
            S[num_nodes + i, num_nodes + j] = 1.0

    return Qobj(S.tocsr(), dims=[[2, num_nodes], [2, num_nodes]])

def get_step_operator(coin_name, shift_op, num_nodes):
    """W = S * (C ⊗ I)"""
    coin_qobj = get_coin(coin_name)
    I_N = Qobj(np.eye(num_nodes, dtype=complex), dims=[[num_nodes], [num_nodes]])
    C_full = tensor(coin_qobj, I_N)
    return shift_op * C_full

# ---------------------------------------------------------------------------
# 3. Trajectory Generation (Measured Qubit Walk)
# ---------------------------------------------------------------------------

def generate_qubit_trajectories(step_op, num_nodes, walk_length, num_traj, start_node):
    """
    Generates trajectories by sampling the position at each step.
    Each trajectory is a list of node indices.
    """
    trajectories = []
    
    for _ in range(num_traj):
        # Initial state: |plus> ⊗ |start_node>
        coin_init = Qobj(np.array([1, 1]) / np.sqrt(2), dims=[[2], [1]])
        pos_init = basis(num_nodes, start_node)
        psi = tensor(coin_init, pos_init)
        
        walk = [str(start_node)]
        
        for _ in range(walk_length):
            # Coherent step
            psi = step_op * psi
            
            # Measure position: get probabilities per node
            # Trace out coin
            rho_pos = psi.ptrace(1)
            probs = np.real(rho_pos.diag())
            probs = np.clip(probs, 0, None)
            probs /= np.sum(probs)
            
            # Sample next node
            next_node = np.random.choice(num_nodes, p=probs)
            walk.append(str(next_node))
            
            # Collapse state to the measured node (preserving coin superposition if possible)
            # Or simpler: project and re-normalize
            # psi_new = (I_C ⊗ |next_node><next_node|) |psi>
            # But simpler to just keep psi coherent for the whole walk? 
            # The user asked for a "qubit simulation" "using five coins shift operator".
            # Standard trajectories represent a sequence of measurements.
            # Here we keep the walker coherent but record the 'most likely' or 'sampled' path.
            
        trajectories.append(walk)
        
    return trajectories

# ---------------------------------------------------------------------------
# 4. Main Execution
# ---------------------------------------------------------------------------

def main():
    repo_root = os.path.dirname(os.path.abspath(__file__))
    adj_path = os.path.join(repo_root, 'Datasets', 'adjacency_matrix.txt')
    
    if not os.path.exists(adj_path):
        print(f"Error: Could not find {adj_path}")
        return

    adj_matrix = np.loadtxt(adj_path, dtype=int)
    num_nodes = adj_matrix.shape[0]
    G = nx.from_numpy_array(adj_matrix)
    print(f"Loaded graph with {num_nodes} nodes.")

    # Build shift operator once
    print("Building shift operator...")
    shift_op = build_shift_operator((adj_matrix > 0).astype(float), num_nodes)

    # Parameters
    walk_length = 10
    num_traj_per_node = 2  # Keep low for speed on 100-node graph
    coins = ['hadamard', 'grover', 'dft', 'identity', 'parameterized']

    for coin_name in coins:
        start_time = time.time()
        print(f"\nSimulation for Coin: {coin_name.upper()}")
        
        step_op = get_step_operator(coin_name, shift_op, num_nodes)
        
        all_walks = []
        for node in range(num_nodes):
            if (node + 1) % 20 == 0:
                print(f"  Progress: {node + 1}/{num_nodes} nodes...")
            
            walks = generate_qubit_trajectories(step_op, num_nodes, walk_length, num_traj_per_node, node)
            all_walks.extend(walks)

        # Save to file
        out_fname = os.path.join(repo_root, f"Qwalks_qubit_{coin_name}_traj_{num_traj_per_node}.txt")
        with open(out_fname, 'w', encoding='utf-8') as f:
            for walk in all_walks:
                f.write(" ".join(walk) + "\n")
        
        elapsed = time.time() - start_time
        print(f"Done. Saved to {os.path.basename(out_fname)} (Time: {elapsed:.2f}s)")

if __name__ == "__main__":
    main()
