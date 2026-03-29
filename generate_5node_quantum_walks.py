# -*- coding: utf-8 -*-
"""
Generate Quantum Walks for a 5-Node Graph
"""

import networkx as nx
import numpy as np
from qutip import mcsolve, Qobj, basis
import time

# ---------------------------------------------------------------------------
# Helper Function: Create Hamiltonian and Collapse Operators
# ---------------------------------------------------------------------------
def prepare_quantum_operators(adj_matrix, alpha):
    num_nodes = adj_matrix.shape[0]
    hamiltonian = Qobj(adj_matrix)

    out_degrees = adj_matrix.sum(axis=1)
    transition_matrix = adj_matrix / out_degrees[:, None]

    collapse_operators = []
    for i in range(num_nodes):
        for j in range(num_nodes):
            if adj_matrix[i, j] > 0:
                rate = np.sqrt(transition_matrix[i, j])
                L_ij = rate * basis(num_nodes, j) * basis(num_nodes, i).dag()
                collapse_operators.append(L_ij)

    return hamiltonian, collapse_operators

# ---------------------------------------------------------------------------
# Quantum Walk for One Node
# ---------------------------------------------------------------------------
def quantum_jumps_single_node(hamiltonian, collapse_operators, num_nodes, evolution_time, num_traj, alpha, node):
    def find_state_after_jump(matrix):
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                if matrix[i, j] != 0:
                    return j

    options = {
        'store_states': False,
        'progress_bar': False
    }
    list_states_after_jumps = []

    tlist = np.linspace(0, evolution_time, int(evolution_time * 10))

    for _ in range(num_traj):
        resultmc = mcsolve(
            H=(1 - alpha) * hamiltonian,
            state=basis(num_nodes, node),
            tlist=tlist,
            c_ops=[np.sqrt(alpha) * L for L in collapse_operators],
            ntraj=1,
            options=options,
        )

        states_after_jumps = []
        for coll in resultmc.col_which[0]:
            states_after_jumps.append(find_state_after_jump(collapse_operators[coll]))

        list_states_after_jumps.append(states_after_jumps)

    return list_states_after_jumps

# ---------------------------------------------------------------------------
# Main Execution for 100-Node Graph
# ---------------------------------------------------------------------------

# Create a simple 100-node graph (complete graph for demonstration)
# You can modify this to create different topologies
num_nodes = 100

# Complete graph (all nodes connected to all others)
G = nx.complete_graph(num_nodes)

print(f"100-Node Graph Created:")
print(f"  Nodes: {num_nodes} nodes (0 to {num_nodes-1})")
print(f"  Edges: {G.number_of_edges()} edges")
print(f"  Number of edges: {G.number_of_edges()}\n")

# Convert to adjacency matrix
adj_matrix = nx.to_numpy_array(G, dtype=int)
print("Adjacency Matrix:")
print(adj_matrix)
print()

# Parameters
alpha_values = [0.1, 0.2, 0.3]
total_time = 14.5
num_traj = 100

# Generate quantum walks for different alpha values
for alpha in alpha_values:
    start_time = time.time()
    
    print(f"="*60)
    print(f"Generating Quantum Walks with Alpha = {alpha:.1f}")
    print(f"Evolution time: {total_time:.2f} seconds")
    print(f"Number of trajectories per node: {num_traj}")
    print(f"="*60)

    # Precompute Hamiltonian and collapse operators
    hamiltonian, collapse_operators = prepare_quantum_operators(adj_matrix, alpha)

    # Generate quantum walks
    Qwalks = []
    for node in G.nodes():
        print(f"Processing Node {node}...", end=" ")

        jumps = quantum_jumps_single_node(
            hamiltonian, collapse_operators, num_nodes, 
            total_time, num_traj, alpha, node
        )
        
        if jumps:
            Qwalks.extend([[str(n) for n in walk] for walk in jumps])
            print(f"✓ Generated {len(jumps)} walks")

    total_jumps = sum(len(walk) for walk in Qwalks)
    total_walks = len(Qwalks)
    ave_jumps_per_walk = total_jumps / total_walks if total_walks > 0 else 0
    
    print(f"\nStatistics:")
    print(f"  Total walks generated: {total_walks}")
    print(f"  Total jumps: {total_jumps}")
    print(f"  Average jumps per walk: {ave_jumps_per_walk:.2f}")

    # Save to file
    out_fname = f"Qwalks_5node_alpha_{int(alpha*10)}_traj_{num_traj}_j_{int(ave_jumps_per_walk)}.txt"
    with open(out_fname, 'w', encoding='utf-8') as fout:
        for walk in Qwalks:
            fout.write(" ".join(walk) + "\n")
    
    print(f"  Output saved to: {out_fname}")

    end_time = time.time()
    print(f"  Execution time: {end_time - start_time:.2f} seconds\n")

print("="*60)
print("All quantum walks generated successfully!")
print("="*60)
