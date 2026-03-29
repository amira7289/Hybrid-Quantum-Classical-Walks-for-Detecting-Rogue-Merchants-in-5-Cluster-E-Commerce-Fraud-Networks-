"""
3D Graph Visualization with Seaborn Styling
"""

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
import os

# Set seaborn style
sns.set_style("darkgrid")
sns.set_context("notebook", font_scale=1.2)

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

# Compute 3D layout using spring layout
print("Computing 3D spring layout...")
pos_3d = nx.spring_layout(G, dim=3, seed=42, k=0.5, iterations=50)

# Extract 3D coordinates
nodes = list(G.nodes())
x_coords = [pos_3d[node][0] for node in nodes]
y_coords = [pos_3d[node][1] for node in nodes]
z_coords = [pos_3d[node][2] for node in nodes]

# Get node degrees for coloring
degrees = np.array([G.degree(n) for n in nodes])

# Create 3D plot
print("Creating 3D visualization...")
fig = plt.figure(figsize=(16, 12))
ax = fig.add_subplot(111, projection='3d')

# Set seaborn color palette
palette = sns.color_palette("viridis", as_cmap=True)

# Draw edges
edge_coords = []
for edge in G.edges():
    x = [pos_3d[edge[0]][0], pos_3d[edge[1]][0]]
    y = [pos_3d[edge[0]][1], pos_3d[edge[1]][1]]
    z = [pos_3d[edge[0]][2], pos_3d[edge[1]][2]]
    ax.plot(x, y, z, color='gray', alpha=0.2, linewidth=0.5)

# Draw nodes
scatter = ax.scatter(x_coords, y_coords, z_coords, 
                    c=degrees, 
                    cmap='viridis',
                    s=100, 
                    alpha=0.8,
                    edgecolors='white',
                    linewidths=0.5)

# Add colorbar
cbar = plt.colorbar(scatter, ax=ax, pad=0.1, shrink=0.8)
cbar.set_label('Node Degree', fontsize=12)

# Labels and title
ax.set_xlabel('X', fontsize=12, labelpad=10)
ax.set_ylabel('Y', fontsize=12, labelpad=10)
ax.set_zlabel('Z', fontsize=12, labelpad=10)
ax.set_title('3D Graph Structure Visualization\n100 Nodes, 236 Edges', 
             fontsize=16, pad=20)

# Remove grid for cleaner look (optional)
ax.grid(True, alpha=0.3)

# Set viewing angle
ax.view_init(elev=20, azim=45)

plt.tight_layout()
output_path = os.path.join(output_dir, 'graph_structure_3d.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"✓ Saved: {output_path}")

# Create a second view from different angle
ax.view_init(elev=30, azim=120)
output_path_2 = os.path.join(output_dir, 'graph_structure_3d_view2.png')
plt.savefig(output_path_2, dpi=300, bbox_inches='tight')
print(f"✓ Saved: {output_path_2}")

# Create a third view (top-down)
ax.view_init(elev=90, azim=0)
output_path_3 = os.path.join(output_dir, 'graph_structure_3d_topview.png')
plt.savefig(output_path_3, dpi=300, bbox_inches='tight')
print(f"✓ Saved: {output_path_3}")

plt.close()

# Create an interactive rotating visualization (multiple angles)
print("\nCreating multi-angle visualization...")
fig = plt.figure(figsize=(20, 12))

angles = [(20, 45), (30, 120), (45, 200), (60, 300)]
for idx, (elev, azim) in enumerate(angles, 1):
    ax = fig.add_subplot(2, 2, idx, projection='3d')
    
    # Draw edges
    for edge in G.edges():
        x = [pos_3d[edge[0]][0], pos_3d[edge[1]][0]]
        y = [pos_3d[edge[0]][1], pos_3d[edge[1]][1]]
        z = [pos_3d[edge[0]][2], pos_3d[edge[1]][2]]
        ax.plot(x, y, z, color='gray', alpha=0.2, linewidth=0.5)
    
    # Draw nodes
    scatter = ax.scatter(x_coords, y_coords, z_coords,
                        c=degrees,
                        cmap='viridis',
                        s=80,
                        alpha=0.8,
                        edgecolors='white',
                        linewidths=0.5)
    
    ax.set_xlabel('X', fontsize=10)
    ax.set_ylabel('Y', fontsize=10)
    ax.set_zlabel('Z', fontsize=10)
    ax.set_title(f'View {idx}: elev={elev}°, azim={azim}°', fontsize=12)
    ax.view_init(elev=elev, azim=azim)
    ax.grid(True, alpha=0.3)

plt.suptitle('3D Graph Structure - Multiple Views', fontsize=16, y=0.98)
plt.tight_layout()
output_path_multi = os.path.join(output_dir, 'graph_structure_3d_multiview.png')
plt.savefig(output_path_multi, dpi=300, bbox_inches='tight')
print(f"✓ Saved: {output_path_multi}")
plt.close()

print("\n" + "="*60)
print("3D visualizations completed!")
print(f"Output directory: {output_dir}")
print("="*60)
