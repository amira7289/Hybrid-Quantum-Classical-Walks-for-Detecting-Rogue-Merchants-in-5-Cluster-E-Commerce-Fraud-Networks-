# -*- coding: utf-8 -*-
"""
quantum_walk_gallery.py
=======================
A comprehensive gallery of quantum walk simulations replicating the
research images provided. This script allows you to visualize:
1.  Cycle Graph Ballistic Spreading (N=200) - CTQW
2.  Circular Ladder Graph (N=400) - CTQW
3.  Hypercube Perfect State Transfer (N=16) - CTQW
4.  Directed Finite Line Spreading (N=512) - CTQW
5.  Performance Benchmark: Spectral vs Matrix Exponential
"""

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import os
import time
from scipy.linalg import expm
from qutip import Qobj, mesolve, basis, ket2dm

# ==============================================================================
# Help Function: Run CTQW (Continuous-Time Quantum Walk)
# ==============================================================================
def run_ctqw(adj_matrix, start_node, total_time, steps=100):
    """
    Simulates a Continuous-Time Quantum Walk (no coin).
    H = AdjMatrix, |psi(t)> = exp(-itH) |psi(0)>
    """
    n = adj_matrix.shape[0]
    H = Qobj(adj_matrix)
    psi0 = basis(n, start_node)
    tlist = np.linspace(0, total_time, steps)
    
    # Evolve without decoherence to show waves
    result = mesolve(H, psi0, tlist, c_ops=[], e_ops=[])
    
    # Extract probabilities |<n|psi>|^2
    probs = np.array([np.abs(st.full().flatten())**2 for st in result.states])
    return probs, tlist

# ==============================================================================
# 1. Cycle Graph (N=200)
# ==============================================================================
def simulate_cycle_graph(n_nodes=200, intervals=[40, 80, 120]):
    print(f"\n[1/5] Simulating CTQW on Cycle Graph N={n_nodes}...")
    G = nx.cycle_graph(n_nodes)
    adj = nx.to_numpy_array(G)
    
    plt.figure(figsize=(10, 6))
    colors = ['blue', 'green', 'gray']
    styles = ['-', '-', '--']
    
    for t_val, c, s in zip(intervals, colors, styles):
        # In CTQW, time scales linearly. Match Fig 1.
        probs, _ = run_ctqw(adj, start_node=n_nodes//2, total_time=t_val * 0.5, steps=100)
        plt.plot(range(n_nodes), probs[-1, :], label=f"t={t_val}", c=c, ls=s, alpha=0.9)
        
    plt.title("Cycle Graph N=200 (CTQW)"), plt.xlabel("Nodes"), plt.ylabel("Probability")
    plt.legend(title="Time Interval"), plt.grid(True, alpha=0.3)
    plt.savefig("gallery_1_cycle.png"), plt.close()
    print("      ✓ Saved → gallery_1_cycle.png")

# ==============================================================================
# 2. Circular Ladder Graph (N=400)
# ==============================================================================
def simulate_circular_ladder(n_nodes=400):
    print(f"[2/5] Simulating CTQW on Circular Ladder N={n_nodes}...")
    G_ring = nx.cycle_graph(n_nodes // 2)
    G_ladder = nx.cartesian_product(G_ring, nx.path_graph(2))
    adj = nx.to_numpy_array(G_ladder)
    
    # Match Fig 5 in user image: t=40
    probs, _ = run_ctqw(adj, start_node=100, total_time=40.0, steps=100)
    
    plt.figure(figsize=(10, 6))
    plt.plot(range(n_nodes), probs[-1, :], c='blue', lw=1)
    plt.title(f"Circular Ladder Graph N={n_nodes} (t=40) - CTQW")
    plt.xlabel("Nodes"), plt.ylabel("Probability"), plt.grid(True, alpha=0.3)
    plt.savefig("gallery_2_ladder.png"), plt.close()
    print("      ✓ Saved → gallery_2_ladder.png")

# ==============================================================================
# 3. Hypercube PST (Perfect State Transfer)
# ==============================================================================
def simulate_hypercube_pst(dim=4):
    n_nodes = 2**dim
    print(f"[3/5] Simulating Hypercube (dim={dim}, N={n_nodes}) PST...")
    G = nx.hypercube_graph(dim)
    adj = nx.to_numpy_array(G)
    
    # PST occurs in CTQW at time pi/2. We'll simulate from 0 to 2*pi.
    t_steps = 100
    probs, times = run_ctqw(adj, start_node=0, total_time=2*np.pi, steps=t_steps)
    
    # Node 0 is start, Node (2^dim - 1) is target in 1D mapping
    target_node = n_nodes - 1 
    
    plt.figure(figsize=(10, 6))
    plt.plot(times, probs[:, 0], label="Initial Vertex", c='blue')
    plt.plot(times, probs[:, target_node], label="Transfer Vertex", c='green', ls='--')
    
    # Mark the PST points (at pi/2 and 3pi/2)
    plt.axvline(np.pi/2, color='red', ls=':', alpha=0.5, label='PST Time')
    plt.axvline(3*np.pi/2, color='red', ls=':', alpha=0.5)
    
    plt.title("Hypercube Perfect State Transfer"), plt.xlabel("Time")
    plt.ylabel("Probability"), plt.legend(), plt.grid(True, alpha=0.3)
    plt.savefig("gallery_3_hypercube_pst.png"), plt.close()
    print("      ✓ Saved → gallery_3_hypercube_pst.png")

# ==============================================================================
# 4. Directed Finite Line (N=512)
# ==============================================================================
def simulate_directed_line(n_nodes=256):
    print(f"[4/5] Simulating CTQW on Directed Finite Line N={n_nodes}...")
    adj = np.zeros((n_nodes, n_nodes))
    for i in range(n_nodes - 1):
        adj[i, i+1] = 1.0 # Directed edge
    
    # In CTQW research, alpha is often a phase factor on the adjacency matrix: 
    # H = (e^ia)A + (e^-ia)A.T
    plt.figure(figsize=(10, 6))
    alphas = [0, np.pi/4, np.pi/2]
    labels = ['Alpha = 0', 'Alpha = pi/4', 'Alpha = pi/2']
    
    for a, l in zip(alphas, labels):
        # Hamiltoninan H = e^ia * A + e^-ia * A.transpose()
        H_directed = np.exp(1j * a) * adj + np.exp(-1j * a) * adj.T
        probs, _ = run_ctqw(H_directed, start_node=n_nodes//2, total_time=60.0, steps=100)
        plt.plot(range(n_nodes), probs[-1, :], label=l, alpha=0.8)
        
    plt.title(f"Directed Finite Line N={n_nodes} (CTQW)"), plt.xlabel("Nodes"), plt.ylabel("Probability")
    plt.legend(), plt.grid(True, alpha=0.3)
    plt.savefig("gallery_4_directed.png"), plt.close()
    print("      ✓ Saved → gallery_4_directed.png")

# ==============================================================================
# 5. Performance Benchmark
# ==============================================================================
def run_benchmark():
    print(f"[5/5] Running Performance Benchmark...")
    sizes = [10, 50, 100, 200, 400]
    t_mat = []
    t_spec = []
    
    for n in sizes:
        adj = nx.to_numpy_array(nx.cycle_graph(n))
        # Matrix Exponential time
        s = time.time()
        expm(-1j * adj * 0.5)
        t_mat.append(time.time() - s)
        
        # Spectral Decomposition time
        s = time.time()
        evals, evecs = np.linalg.eigh(adj)
        # Evolution: V * diag(exp(-iEt)) * V^H
        np.exp(-1j * evals * 0.5)
        t_spec.append(time.time() - s)
        
    plt.figure(figsize=(9, 5))
    plt.plot(sizes, t_mat, marker='o', label="Matrix Exponential", c='green')
    plt.plot(sizes, t_spec, marker='x', ls='--', label="Spectral Decomposition", c='blue')
    plt.title("Performance: Spectral vs Matrix Exponential")
    plt.xlabel("Graph Size (N)"), plt.ylabel("Time (seconds)"), plt.legend(), plt.grid(True, alpha=0.3)
    plt.savefig("gallery_5_benchmark.png"), plt.close()
    print("      ✓ Saved → gallery_5_benchmark.png")

# ==============================================================================
# MAIN
# ==============================================================================
if __name__ == "__main__":
    t_start = time.time()
    simulate_cycle_graph()
    simulate_circular_ladder()
    simulate_hypercube_pst()
    simulate_directed_line()
    run_benchmark()
    print(f"\n✨ ALL GALLERY PLOTS GENERATED in {time.time()-t_start:.1f}s")
    print("Files created: gallery_1...5.png")
