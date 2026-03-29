# -*- coding: utf-8 -*-
"""
simulation_demo.py
==================
Standalone demo to replicate the 'Cycle Graph N=200' simulation
seen in the research images. Shows ballistic spreading of a 
Quantum Walk on a cycle (ring) graph.
"""

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import os

# Import the engine from the local file
try:
    from quantum_walk_engine import QuantumWalkEngine
except ImportError:
    print("Error: quantum_walk_engine.py not found in current directory.")
    exit(1)

def run_cycle_simulation(n_nodes=200, time_intervals=[40, 80, 120]):
    print(f"\n[1/3] Creating Cycle Graph with N={n_nodes} nodes...")
    
    # 1. Create a temporary adjacency matrix for a Cycle Graph
    G = nx.cycle_graph(n_nodes)
    adj = nx.to_numpy_array(G)
    adj_path = "temp_cycle_adj.txt"
    np.savetxt(adj_path, adj)
    
    # 2. Initialize the Quantum Walk Engine
    # We use a low decoherence rate to see the "pure" quantum peaks
    engine = QuantumWalkEngine(adj_path, decoherence_rate=0.01)
    
    plt.figure(figsize=(10, 6))
    
    # 3. For each time interval, simulate and plot
    line_styles = ['-', '-', '--']
    colors = ['blue', 'green', 'gray']
    
    print(f"[2/3] Simulating time evolution...")
    for t_val, style, color in zip(time_intervals, line_styles, colors):
        print(f"      - Simulating interval t={t_val}...")
        
        # We start the walker in the middle (node 100) for symmetry
        # (matching the research image where peaks move from center outward)
        start_node = n_nodes // 2
        
        # We evolve the system to the final time
        # 'evolution_time' is the Hamiltonian window.
        # We match t_val to time steps.
        prob_matrix, tlist = engine.get_walk_probability_heatmap(
            coin_name='hadamard',
            walk_steps=t_val, 
            evolution_time=t_val * 0.1, 
            start_node=start_node
        )
        
        # Get the final probability distribution at the end of the interval
        final_probs = prob_matrix[-1, :]
        
        plt.plot(range(n_nodes), final_probs, 
                 label=f"{t_val}", 
                 linestyle=style, 
                 color=color, 
                 linewidth=1.2,
                 alpha=0.9)

    # 4. Formatting to match the research image "Cycle Graph N=200"
    plt.title(f"Cycle Graph N={n_nodes}", fontsize=14, fontweight='bold')
    plt.xlabel("Nodes", fontsize=12)
    plt.ylabel("Probability", fontsize=12)
    plt.legend(title="Time Interval", loc='upper right', frameon=True)
    plt.grid(True, alpha=0.3, linestyle=':')
    
    plt.xlim(0, n_nodes)
    plt.ylim(0, 0.05) # Fixed to match the 0.047 peak in the image
    
    out_path = "cycle_graph_simulation.png"
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    
    # Cleanup temp file
    if os.path.exists(adj_path):
        os.remove(adj_path)
        
    print(f"\n[3/3] ✅ Simulation complete. Result saved to: {out_path}")

if __name__ == "__main__":
    run_cycle_simulation()
