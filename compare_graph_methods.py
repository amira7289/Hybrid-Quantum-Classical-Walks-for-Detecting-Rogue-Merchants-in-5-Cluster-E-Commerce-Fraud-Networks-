# -*- coding: utf-8 -*-
"""
compare_graph_methods.py
========================
Scientific comparison of Classical vs Quantum graph embeddings for Maritime Analysis.
"""

import pandas as pd
import numpy as np
import networkx as nx
from gensim.models import Word2Vec
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import os
import sys

# Setup directories
repo_root = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(repo_root, 'Datasets')
OUTPUT_DIR = os.path.join(repo_root, 'maritime_analysis')
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

print("="*80)
print("🚢 MARITIME NETWORK COMPARISON - Scientific Analysis")
print("="*80)

# 1. Load Data
print("\n[1/4] Loading maritime network...")
adj_matrix = np.loadtxt(os.path.join(DATA_DIR, 'adjacency_matrix.txt'), dtype=int)
G = nx.from_numpy_array(adj_matrix)
colors_path = os.path.join(DATA_DIR, 'node_colors.txt')

node_colors = {}
if os.path.exists(colors_path):
    with open(colors_path, 'r') as f:
        for line in f:
            if line.strip():
                parts = line.strip().split()
                node_colors[str(parts[0])] = int(parts[1])
else:
    # Dummy colors if missing
    node_colors = {str(i): 0 for i in range(G.number_of_nodes())}

print(f"✓ Network: {G.number_of_nodes()} ports, {G.number_of_edges()} routes")

# 2. Load Walks
print("\n[2/4] Loading walk sequences...")
walks_classical = []
if os.path.exists(os.path.join(repo_root, '2ndRW_walks_2_wl_10.txt')):
    with open(os.path.join(repo_root, '2ndRW_walks_2_wl_10.txt'), 'r') as f:
        walks_classical = [line.strip().split() for line in f if line.strip()]
else:
    print("⚠️ Classical walks missing, generating fallback...")
    # Add simple generator if needed

walks_quantum = []
# Try to find any available quantum walk file
q_files = [f for f in os.listdir(repo_root) if f.startswith('Qwalks_') and f.endswith('.txt')]
if q_files:
    q_file = os.path.join(repo_root, q_files[0])
    with open(q_file, 'r') as f:
        walks_quantum = [line.strip().split() for line in f if line.strip()]
    print(f"✓ Using quantum walks from: {os.path.basename(q_file)}")
else:
    print("⚠️ Quantum walks missing!")

# 3. Train Embeddings
print("\n[3/4] Learning port representations...")
dim = 64
model_c = Word2Vec(walks_classical, vector_size=dim, window=5, min_count=1, sg=1, workers=1, epochs=20)
model_q = Word2Vec(walks_quantum, vector_size=dim, window=5, min_count=1, sg=1, workers=1, epochs=20) if walks_quantum else None

def get_embs(model, nodes):
    return np.array([model.wv[str(n)] if str(n) in model.wv else np.zeros(dim) for n in nodes])

nodes = list(range(G.number_of_nodes()))
emb_c = get_embs(model_c, nodes)
emb_q = get_embs(model_q, nodes) if model_q else None

# 4. Visualization & Comparison
print("\n[4/4] Generating comparison visualizations...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

tsne = TSNE(n_components=2, random_state=42, perplexity=30)
c_cmap = plt.cm.get_cmap('tab10')

# Plot Classical
emb_c_2d = tsne.fit_transform(emb_c)
for c_id in range(max(node_colors.values()) + 1):
    idx = [i for i, n in enumerate(nodes) if node_colors.get(str(n), 0) == c_id]
    ax1.scatter(emb_c_2d[idx, 0], emb_c_2d[idx, 1], label=f'Region {c_id}', s=100, alpha=0.7)
ax1.set_title("Classical Port Embeddings (Node2Vec)", fontweight='bold')
ax1.set_xlabel("t-SNE 1")
ax1.set_ylabel("t-SNE 2")
ax1.legend()

# Plot Quantum
if emb_q is not None:
    emb_q_2d = tsne.fit_transform(emb_q)
    for c_id in range(max(node_colors.values()) + 1):
        idx = [i for i, n in enumerate(nodes) if node_colors.get(str(n), 0) == c_id]
        ax2.scatter(emb_q_2d[idx, 0], emb_q_2d[idx, 1], label=f'Region {c_id}', s=100, alpha=0.7)
    ax2.set_title("Quantum Port Embeddings (HQCW)", fontweight='bold')
    ax2.set_xlabel("t-SNE 1")
    ax1.set_ylabel("t-SNE 2")
    ax2.legend()
else:
    ax2.text(0.5, 0.5, "Quantum Data Missing", ha='center', va='center')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '2_embedding_space_visualization.png'), dpi=300)
print(f"✓ Comparison visualization saved to {OUTPUT_DIR}/2_embedding_space_visualization.png")

print("\n" + "="*80)
print("✅ SCIENTIFIC COMPARISON COMPLETE")
print("="*80)
