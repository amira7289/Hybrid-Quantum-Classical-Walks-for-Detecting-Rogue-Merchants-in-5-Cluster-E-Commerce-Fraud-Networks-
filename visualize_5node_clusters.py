"""
Visualize Quantum Walk Trajectories in Clusters for 100-Node Graph
"""

import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from gensim.models import Word2Vec
import warnings
warnings.filterwarnings('ignore')

# Read quantum walks for different alpha values
alpha_configs = [
    (0.1, "Qwalks_alpha_1_traj_10_j_1.txt"),
    (0.2, "Qwalks_alpha_2_traj_10_j_2.txt"),
    (0.3, "Qwalks_alpha_3_traj_10_j_4.txt")
]

walks_data = {}
for alpha, filename in alpha_configs:
    walks = []
    with open(filename, 'r') as f:
        for line in f:
            walk = [str(node) for node in line.strip().split()]
            if len(walk) > 0:  # Only include non-empty walks
                walks.append(walk)
    
    walks_data[alpha] = walks
    print(f"Alpha {alpha:.1f}: Loaded {len(walks)} walks")

print()

# ============================================================================
# 1. Word2Vec Embeddings + Clustering for Each Alpha
# ============================================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Quantum Walk Trajectories Clustered by Similarity (Word2Vec Embeddings)', 
             fontsize=14, fontweight='bold')

for idx, alpha in enumerate([0.1, 0.2, 0.3]):
    walks = walks_data[alpha]
    
    # Train Word2Vec model on walks
    model = Word2Vec(sentences=walks, vector_size=50, window=3, min_count=1, 
                     workers=4, sg=1, epochs=20)
    
    # Get node embeddings
    node_ids = [str(i) for i in range(100)]
    embeddings = []
    for node in node_ids:
        if node in model.wv:
            embeddings.append(model.wv[node])
    embeddings = np.array(embeddings)
    
    # Apply PCA to reduce to 2D
    pca = PCA(n_components=2)
    embeddings_2d = pca.fit_transform(embeddings)
    
    # Cluster nodes
    n_clusters = 5
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(embeddings_2d)
    
    # Plot
    ax = axes[idx]
    colors_map = ['red', 'blue', 'green', 'orange', 'purple']
    
    for cluster_id in range(n_clusters):
        mask = clusters == cluster_id
        ax.scatter(embeddings_2d[mask, 0], embeddings_2d[mask, 1], 
                  c=colors_map[cluster_id], s=50, alpha=0.6, 
                  edgecolors='black', linewidths=0.5, label=f'Cluster {cluster_id}')
    
    ax.set_xlabel('PCA Component 1', fontsize=11)
    ax.set_ylabel('PCA Component 2', fontsize=11)
    ax.set_title(f'Alpha = {alpha:.1f} ({n_clusters} clusters)', 
                fontsize=12, fontweight='bold')
    ax.legend(fontsize=8, loc='best')
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('100node_trajectory_clusters_word2vec.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 100node_trajectory_clusters_word2vec.png")

# ============================================================================
# 2. t-SNE Visualization of Walk Embeddings
# ============================================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Walk Trajectory Clustering (t-SNE Visualization)', 
             fontsize=14, fontweight='bold')

for idx, alpha in enumerate([0.1, 0.2, 0.3]):
    walks = walks_data[alpha]
    
    # Train Word2Vec model
    model = Word2Vec(sentences=walks, vector_size=50, window=3, min_count=1, 
                     workers=4, sg=1, epochs=20)
    
    # Create walk embeddings by averaging node embeddings in each walk
    walk_embeddings = []
    for walk in walks:
        if len(walk) > 0:
            walk_vec = np.mean([model.wv[node] for node in walk], axis=0)
            walk_embeddings.append(walk_vec)
    
    walk_embeddings = np.array(walk_embeddings)
    
    # Apply t-SNE
    if len(walk_embeddings) > 30:
        tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(walk_embeddings)-1))
        embeddings_2d = tsne.fit_transform(walk_embeddings)
        
        # Cluster walks
        n_clusters = 5
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(embeddings_2d)
        
        # Plot
        ax = axes[idx]
        scatter = ax.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], 
                           c=clusters, cmap='viridis', s=30, alpha=0.6, 
                           edgecolors='black', linewidths=0.5)
        
        ax.set_xlabel('t-SNE Component 1', fontsize=11)
        ax.set_ylabel('t-SNE Component 2', fontsize=11)
        ax.set_title(f'Alpha = {alpha:.1f} ({len(walks)} walks, {n_clusters} clusters)', 
                    fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Add colorbar
        plt.colorbar(scatter, ax=ax, label='Cluster')

plt.tight_layout()
plt.savefig('100node_walk_clusters_tsne.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 100node_walk_clusters_tsne.png")

# ============================================================================
# 3. Walk Pattern Clustering by Starting Node
# ============================================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Walk Trajectories Grouped by Starting Node', 
             fontsize=14, fontweight='bold')

for idx, alpha in enumerate([0.1, 0.2, 0.3]):
    walks = walks_data[alpha]
    
    # Train Word2Vec
    model = Word2Vec(sentences=walks, vector_size=50, window=3, min_count=1, 
                     workers=4, sg=1, epochs=20)
    
    # Create walk embeddings grouped by starting node
    walk_by_start = {i: [] for i in range(100)}
    
    for walk in walks:
        if len(walk) > 0:
            start_node = int(walk[0])
            walk_vec = np.mean([model.wv[node] for node in walk], axis=0)
            walk_by_start[start_node].append(walk_vec)
    
    # Collect all embeddings and labels
    all_embeddings = []
    all_labels = []
    for start_node in range(100):
        if len(walk_by_start[start_node]) > 0:
            all_embeddings.extend(walk_by_start[start_node])
            all_labels.extend([start_node] * len(walk_by_start[start_node]))
    
    all_embeddings = np.array(all_embeddings)
    all_labels = np.array(all_labels)
    
    # Apply PCA
    if len(all_embeddings) > 0:
        pca = PCA(n_components=2)
        embeddings_2d = pca.fit_transform(all_embeddings)
        
        # Plot - use cluster coloring instead of individual node colors
        ax = axes[idx]
        
        # Cluster by starting node groups
        kmeans_start = KMeans(n_clusters=5, random_state=42, n_init=10)
        start_clusters = kmeans_start.fit_predict(embeddings_2d)
        
        scatter = ax.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], 
                  c=start_clusters, cmap='viridis', s=30, alpha=0.6, 
                  edgecolors='black', linewidths=0.5)
        
        ax.set_xlabel('PCA Component 1', fontsize=11)
        ax.set_ylabel('PCA Component 2', fontsize=11)
        ax.set_title(f'Alpha = {alpha:.1f} (5 clusters)', fontsize=12, fontweight='bold')
        plt.colorbar(scatter, ax=ax, label='Cluster')
        ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('100node_walks_by_starting_node.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 100node_walks_by_starting_node.png")

# ============================================================================
# 4. Walk Length vs Cluster Visualization
# ============================================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Walk Clustering Colored by Walk Length', 
             fontsize=14, fontweight='bold')

for idx, alpha in enumerate([0.1, 0.2, 0.3]):
    walks = walks_data[alpha]
    
    # Train Word2Vec
    model = Word2Vec(sentences=walks, vector_size=50, window=3, min_count=1, 
                     workers=4, sg=1, epochs=20)
    
    # Create walk embeddings and track lengths
    walk_embeddings = []
    walk_lengths = []
    for walk in walks:
        if len(walk) > 0:
            walk_vec = np.mean([model.wv[node] for node in walk], axis=0)
            walk_embeddings.append(walk_vec)
            walk_lengths.append(len(walk))
    
    walk_embeddings = np.array(walk_embeddings)
    walk_lengths = np.array(walk_lengths)
    
    # Apply PCA
    if len(walk_embeddings) > 0:
        pca = PCA(n_components=2)
        embeddings_2d = pca.fit_transform(walk_embeddings)
        
        # Plot
        ax = axes[idx]
        scatter = ax.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], 
                           c=walk_lengths, cmap='coolwarm', s=30, alpha=0.6, 
                           edgecolors='black', linewidths=0.5)
        
        ax.set_xlabel('PCA Component 1', fontsize=11)
        ax.set_ylabel('PCA Component 2', fontsize=11)
        ax.set_title(f'Alpha = {alpha:.1f}', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Walk Length', fontsize=10)

plt.tight_layout()
plt.savefig('100node_walks_by_length.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 100node_walks_by_length.png")

# ============================================================================
# 5. Combined Alpha Comparison in Single Plot
# ============================================================================
fig, ax = plt.subplots(1, 1, figsize=(12, 10))
fig.suptitle('All Quantum Walks Clustered Together (Colored by Alpha)', 
             fontsize=14, fontweight='bold')

all_walks = []
all_alpha_labels = []

for alpha in [0.1, 0.2, 0.3]:
    walks = walks_data[alpha]
    all_walks.extend(walks)
    all_alpha_labels.extend([alpha] * len(walks))

# Train Word2Vec on all walks
model = Word2Vec(sentences=all_walks, vector_size=50, window=3, min_count=1, 
                 workers=4, sg=1, epochs=20)

# Create walk embeddings
walk_embeddings = []
for walk in all_walks:
    if len(walk) > 0:
        walk_vec = np.mean([model.wv[node] for node in walk], axis=0)
        walk_embeddings.append(walk_vec)

walk_embeddings = np.array(walk_embeddings)
all_alpha_labels = np.array(all_alpha_labels)

# Apply t-SNE
if len(walk_embeddings) > 30:
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(50, len(walk_embeddings)-1))
    embeddings_2d = tsne.fit_transform(walk_embeddings)
    
    # Plot by alpha value
    alpha_colors = {0.1: 'red', 0.2: 'blue', 0.3: 'green'}
    
    for alpha in [0.1, 0.2, 0.3]:
        mask = all_alpha_labels == alpha
        ax.scatter(embeddings_2d[mask, 0], embeddings_2d[mask, 1], 
                  c=alpha_colors[alpha], s=30, alpha=0.5, 
                  label=f'Alpha = {alpha:.1f}', edgecolors='black', linewidths=0.5)
    
    ax.set_xlabel('t-SNE Component 1', fontsize=12)
    ax.set_ylabel('t-SNE Component 2', fontsize=12)
    ax.legend(fontsize=12, loc='best', markerscale=2)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('100node_all_walks_combined.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 100node_all_walks_combined.png")

print("\n" + "="*60)
print("All cluster visualizations completed!")
print("="*60)
