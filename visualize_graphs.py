"""
Graph Visualization Script
Generates visualizations for the graph structure, random walks, and embeddings
"""

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from gensim.models import Word2Vec
import os

# Set matplotlib backend for saving figures
plt.switch_backend('Agg')

# Paths
repo_root = os.path.dirname(__file__)
adj_path = os.path.join(repo_root, 'Datasets', 'adjacency_matrix.txt')
output_dir = os.path.join(repo_root, 'graphs_output')
os.makedirs(output_dir, exist_ok=True)

# Load adjacency matrix and create graph
print("Loading graph...")
adj_matrix = np.loadtxt(adj_path, dtype=int)
G = nx.from_numpy_array(adj_matrix)
print(f"Graph loaded: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

# 1. Visualize the graph structure
print("\n1. Creating graph structure visualization...")
plt.figure(figsize=(14, 14))
pos = nx.spring_layout(G, seed=42, k=0.5, iterations=50)
nx.draw_networkx_nodes(G, pos, node_size=100, node_color='lightblue', alpha=0.8)
nx.draw_networkx_edges(G, pos, alpha=0.3, width=0.5)
plt.title("Graph Structure (100 nodes)", fontsize=16)
plt.axis('off')
plt.tight_layout()
output_path = os.path.join(output_dir, 'graph_structure.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"✓ Saved: {output_path}")
plt.close()

# 2. Visualize degree distribution
print("\n2. Creating degree distribution plot...")
degrees = [G.degree(n) for n in G.nodes()]
plt.figure(figsize=(10, 6))
plt.hist(degrees, bins=20, color='steelblue', alpha=0.7, edgecolor='black')
plt.xlabel('Degree', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.title('Node Degree Distribution', fontsize=14)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
output_path = os.path.join(output_dir, 'degree_distribution.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"✓ Saved: {output_path}")
plt.close()

# 3. Train Word2Vec on node2vec walks and visualize embeddings
print("\n3. Training Word2Vec on node2vec walks...")
walks_file = os.path.join(repo_root, '2ndRW_walks_2_wl_10.txt')
if os.path.exists(walks_file):
    # Read walks
    with open(walks_file, 'r') as f:
        walks = [line.strip().split() for line in f]
    
    print(f"   Loaded {len(walks)} walks")
    
    # Train Word2Vec
    model = Word2Vec(sentences=walks, vector_size=64, window=5, min_count=0, 
                     sg=1, workers=4, epochs=10)
    
    # Get embeddings for all nodes
    node_ids = [str(i) for i in range(G.number_of_nodes())]
    embeddings = np.array([model.wv[node] for node in node_ids if node in model.wv])
    
    # Reduce to 2D using PCA
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2)
    embeddings_2d = pca.fit_transform(embeddings)
    
    # Plot embeddings
    plt.figure(figsize=(12, 10))
    scatter = plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], 
                         c=degrees[:len(embeddings_2d)], cmap='viridis', 
                         s=50, alpha=0.6)
    plt.colorbar(scatter, label='Node Degree')
    plt.xlabel('First Principal Component', fontsize=12)
    plt.ylabel('Second Principal Component', fontsize=12)
    plt.title('Node2Vec Embeddings (2D PCA projection)', fontsize=14)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'node2vec_embeddings.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_path}")
    plt.close()
else:
    print(f"   ⚠ Walks file not found: {walks_file}")

# 4. Visualize quantum walks embeddings for different alpha values
print("\n4. Training Word2Vec on quantum walks...")
qwalk_files = [f for f in os.listdir(repo_root) if f.startswith('Qwalks_alpha_')]

if qwalk_files:
    fig, axes = plt.subplots(1, len(qwalk_files), figsize=(6*len(qwalk_files), 5))
    if len(qwalk_files) == 1:
        axes = [axes]
    
    for idx, qfile in enumerate(sorted(qwalk_files)):
        qpath = os.path.join(repo_root, qfile)
        
        # Extract alpha from filename
        alpha_str = qfile.split('_')[2]
        alpha_val = int(alpha_str) / 10.0
        
        # Read walks
        with open(qpath, 'r') as f:
            qwalks = [line.strip().split() for line in f]
        
        print(f"   Processing {qfile}: {len(qwalks)} walks")
        
        # Train Word2Vec
        qmodel = Word2Vec(sentences=qwalks, vector_size=64, window=5, 
                         min_count=0, sg=1, workers=4, epochs=10)
        
        # Get embeddings
        node_ids = [str(i) for i in range(G.number_of_nodes())]
        qembeddings = np.array([qmodel.wv[node] for node in node_ids if node in qmodel.wv])
        
        # Reduce to 2D
        from sklearn.decomposition import PCA
        pca = PCA(n_components=2)
        qembeddings_2d = pca.fit_transform(qembeddings)
        
        # Plot
        scatter = axes[idx].scatter(qembeddings_2d[:, 0], qembeddings_2d[:, 1],
                                   c=degrees[:len(qembeddings_2d)], cmap='plasma',
                                   s=50, alpha=0.6)
        axes[idx].set_xlabel('PC1', fontsize=10)
        axes[idx].set_ylabel('PC2', fontsize=10)
        axes[idx].set_title(f'Quantum Walk α={alpha_val:.1f}', fontsize=12)
        axes[idx].grid(alpha=0.3)
        plt.colorbar(scatter, ax=axes[idx], label='Degree')
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'quantum_walks_embeddings.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_path}")
    plt.close()
else:
    print("   ⚠ No quantum walk files found")

# 5. Compare walk statistics
print("\n5. Creating walk statistics comparison...")
walk_stats = []

# Node2vec stats
if os.path.exists(walks_file):
    with open(walks_file, 'r') as f:
        walks = [line.strip().split() for line in f]
    avg_len = np.mean([len(w) for w in walks])
    walk_stats.append(('Node2Vec', len(walks), avg_len))

# Quantum walk stats
for qfile in sorted(qwalk_files):
    qpath = os.path.join(repo_root, qfile)
    alpha_str = qfile.split('_')[2]
    alpha_val = int(alpha_str) / 10.0
    
    with open(qpath, 'r') as f:
        qwalks = [line.strip().split() for line in f]
    avg_len = np.mean([len(w) for w in qwalks])
    walk_stats.append((f'Quantum α={alpha_val:.1f}', len(qwalks), avg_len))

if walk_stats:
    # Plot walk statistics
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    labels = [s[0] for s in walk_stats]
    num_walks = [s[1] for s in walk_stats]
    avg_lengths = [s[2] for s in walk_stats]
    
    # Number of walks
    ax1.bar(labels, num_walks, color='steelblue', alpha=0.7)
    ax1.set_ylabel('Number of Walks', fontsize=12)
    ax1.set_title('Total Walks Generated', fontsize=14)
    ax1.tick_params(axis='x', rotation=45)
    ax1.grid(axis='y', alpha=0.3)
    
    # Average walk length
    ax2.bar(labels, avg_lengths, color='coral', alpha=0.7)
    ax2.set_ylabel('Average Walk Length', fontsize=12)
    ax2.set_title('Average Walk Length', fontsize=14)
    ax2.tick_params(axis='x', rotation=45)
    ax2.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'walk_statistics.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_path}")
    plt.close()

# 6. Visualize a sample walk on the graph
print("\n6. Visualizing sample walks on graph...")
if os.path.exists(walks_file):
    with open(walks_file, 'r') as f:
        walks = [line.strip().split() for line in f]
    
    # Pick a longer walk for visualization
    sample_walk = max(walks, key=len)[:15]  # Take first 15 steps of longest walk
    
    plt.figure(figsize=(14, 14))
    nx.draw_networkx_nodes(G, pos, node_size=80, node_color='lightgray', alpha=0.3)
    nx.draw_networkx_edges(G, pos, alpha=0.1, width=0.3)
    
    # Highlight walk path
    walk_nodes = [int(n) for n in sample_walk]
    walk_edges = [(walk_nodes[i], walk_nodes[i+1]) for i in range(len(walk_nodes)-1)]
    
    # Draw walk nodes with color gradient
    node_colors = plt.cm.Reds(np.linspace(0.3, 1, len(walk_nodes)))
    for i, node in enumerate(walk_nodes):
        nx.draw_networkx_nodes(G, pos, nodelist=[node], node_size=300, 
                              node_color=[node_colors[i]], alpha=0.9)
    
    # Draw walk edges
    nx.draw_networkx_edges(G, pos, edgelist=walk_edges, width=3, 
                          edge_color='red', alpha=0.7, arrows=True, 
                          arrowsize=20, arrowstyle='->')
    
    # Label walk nodes
    walk_labels = {node: f"{i}" for i, node in enumerate(walk_nodes)}
    nx.draw_networkx_labels(G, pos, labels=walk_labels, font_size=8, 
                           font_color='white', font_weight='bold')
    
    plt.title(f'Sample Node2Vec Walk (length {len(sample_walk)})', fontsize=16)
    plt.axis('off')
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'sample_walk_visualization.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_path}")
    plt.close()

print(f"\n{'='*60}")
print(f"All visualizations completed!")
print(f"Output directory: {output_dir}")
print(f"{'='*60}")
