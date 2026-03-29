"""Re-cluster customers into exactly 5 clusters and generate analysis"""
import pandas as pd
import numpy as np
import networkx as nx
from gensim.models import Word2Vec
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import warnings
warnings.filterwarnings('ignore')

import os
# Since this script is already in online_retail_processed, its __file__ dir is exactly the data dir!
DATA_DIR = os.path.dirname(os.path.abspath(__file__))
print("="*80)
print("5-CLUSTER FRAUD DETECTION ANALYSIS - Online Retail II")
print("="*80)

# Load network and data
print("\n[1/5] Loading network and customer data...")
adj_matrix = np.loadtxt(os.path.join(DATA_DIR, 'adjacency_matrix.txt'), dtype=int)
G = nx.from_numpy_array(adj_matrix)
customer_info = pd.read_csv(os.path.join(DATA_DIR, 'customer_info.csv'))
print(f"Network: {G.number_of_nodes()} customers, {G.number_of_edges()} connections")

# Load walks
print("\n[2/5] Loading walk data...")
walks_classical = []
with open(os.path.join(DATA_DIR, 'classical_walks.txt'), 'r') as f:
    for line in f:
        walk = line.strip().split()
        if len(walk) > 1:
            walks_classical.append(walk)
print(f"Classical walks: {len(walks_classical)} sequences")

# Train embeddings
print("\n[3/5] Training embeddings...")
model_classical = Word2Vec(sentences=walks_classical, vector_size=64, window=5, 
                          min_count=1, workers=4, sg=1, epochs=20)

embeddings_classical = []
for i in range(G.number_of_nodes()):
    if str(i) in model_classical.wv:
        embeddings_classical.append(model_classical.wv[str(i)])
    else:
        embeddings_classical.append(np.mean([model_classical.wv[w] for w in model_classical.wv.index_to_key], axis=0))
embeddings_classical = np.array(embeddings_classical)
print(f"Embeddings trained ({embeddings_classical.shape[0]} nodes)")

# Cluster into 5 groups using KMeans
print("\n[4/5] Clustering into 5 groups...")
kmeans = KMeans(n_clusters=5, random_state=42, n_init=20)
clusters = kmeans.fit_predict(embeddings_classical)
print("5 clusters created")

# Update customer info with new clusters
customer_info['Cluster'] = clusters

# Calculate cluster statistics
print("\nCluster Statistics:")
print("-" * 60)
for cluster_id in range(5):
    cluster_customers = customer_info[customer_info['Cluster'] == cluster_id]
    print(f"\nCluster {cluster_id}:")
    print(f"  Size: {len(cluster_customers)} customers")
    print(f"  Avg Spending: ${cluster_customers['TotalSpent'].mean():.2f}")
    print(f"  Avg Orders: {cluster_customers['OrderCount'].mean():.1f}")
    print(f"  Avg Volatility: {cluster_customers['SpendingVolatility'].mean():.2f}")

# Anomaly detection per cluster
print("\n[5/5] Detecting anomalies per cluster...")
scaler = StandardScaler()
embeddings_scaled = scaler.fit_transform(embeddings_classical)

iso_forest = IsolationForest(contamination=0.1, random_state=42)
anomaly_classical = iso_forest.fit_predict(embeddings_scaled)
anomaly_classical_scores = iso_forest.score_samples(embeddings_scaled)

centroid = np.mean(embeddings_classical, axis=0)
distances = np.linalg.norm(embeddings_classical - centroid, axis=1)
distance_threshold = np.mean(distances) + 2 * np.std(distances)
anomaly_distance = distances > distance_threshold

degrees = dict(G.degree())
degree_values = np.array([degrees[i] for i in range(G.number_of_nodes())])
degree_threshold = np.mean(degree_values) + 2 * np.std(degree_values)
anomaly_degree = degree_values > degree_threshold

anomaly_consensus = (anomaly_classical == -1) & anomaly_distance

# Create fraud report with clusters
fraud_report = customer_info.copy()
fraud_report['AnomalyScore_Classical'] = -anomaly_classical_scores
fraud_report['Anomaly_Classical'] = anomaly_classical == -1
fraud_report['Anomaly_Distance'] = anomaly_distance
fraud_report['Anomaly_Degree'] = anomaly_degree
fraud_report['Anomaly_Consensus'] = anomaly_consensus
fraud_report['NetworkDegree'] = degree_values
fraud_report['DistanceFromCenter'] = distances

fraud_report['RiskScore'] = (
    fraud_report['Anomaly_Classical'].astype(int) * 0.3 +
    fraud_report['Anomaly_Distance'].astype(int) * 0.3 +
    fraud_report['Anomaly_Degree'].astype(int) * 0.2 +
    fraud_report['AnomalyScore_Classical'] / fraud_report['AnomalyScore_Classical'].max() * 0.2
)

fraud_report = fraud_report.sort_values('RiskScore', ascending=False)
fraud_report.to_csv(os.path.join(DATA_DIR, 'fraud_detection_5clusters.csv'), index=False)
print("\nFraud report with 5 clusters saved")

# Print anomalies per cluster
print("\nAnomalies by Cluster:")
print("-" * 60)
for cluster_id in range(5):
    cluster_data = fraud_report[fraud_report['Cluster'] == cluster_id]
    n_anomalies = cluster_data['Anomaly_Consensus'].sum()
    print(f"Cluster {cluster_id}: {n_anomalies} high-risk customers out of {len(cluster_data)}")

# Print top suspicious customers per cluster
print("\n" + "="*80)
print("TOP SUSPICIOUS CUSTOMER PER CLUSTER:")
print("="*80)
for cluster_id in range(5):
    cluster_data = fraud_report[fraud_report['Cluster'] == cluster_id]
    if len(cluster_data) > 0:
        top = cluster_data.iloc[0]
        print(f"\nCluster {cluster_id} - Customer {top['OriginalCustomerID']:.0f}:")
        print(f"  Risk Score: {top['RiskScore']:.3f}")
        print(f"  Total Spent: ${top['TotalSpent']:.2f}")
        print(f"  Orders: {top['OrderCount']}")
        flags = []
        if top['Anomaly_Classical']: flags.append('Classical')
        if top['Anomaly_Distance']: flags.append('Distance')
        if top['Anomaly_Degree']: flags.append('Degree')
        if top['Anomaly_Consensus']: flags.append('CONSENSUS')
        print(f"  Flags: {', '.join(flags) if flags else 'None'}")

# Visualization
print("\n[Visualization] Creating 5-cluster analysis plots...")
fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# t-SNE visualization with 5 clusters
tsne = TSNE(n_components=2, random_state=42, perplexity=30)
embeddings_2d = tsne.fit_transform(embeddings_classical)

# Plot 1: Cluster membership
scatter1 = axes[0,0].scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], 
                             c=clusters, cmap='tab10', alpha=0.7, s=60)
axes[0,0].set_title('Customer Clusters (5 Groups)', fontweight='bold', fontsize=12)
plt.colorbar(scatter1, ax=axes[0,0], label='Cluster ID')

# Plot 2: Risk scores
colors_risk = ['red' if x else 'blue' for x in anomaly_consensus]
axes[0,1].scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], 
                 c=colors_risk, alpha=0.6, s=60)
axes[0,1].set_title('High-Risk Customers (Red)', fontweight='bold', fontsize=12)

# Plot 3: Cluster sizes
cluster_counts = [np.sum(clusters == i) for i in range(5)]
axes[0,2].bar(range(5), cluster_counts, color=plt.cm.tab10(range(5)), alpha=0.7, edgecolor='black')
axes[0,2].set_title('Cluster Sizes', fontweight='bold', fontsize=12)
axes[0,2].set_xlabel('Cluster ID')
axes[0,2].set_ylabel('Number of Customers')
axes[0,2].set_xticks(range(5))

# Plot 4: Spending by cluster
cluster_spending = [fraud_report[fraud_report['Cluster']==i]['TotalSpent'].mean() for i in range(5)]
axes[1,0].bar(range(5), cluster_spending, color=plt.cm.tab10(range(5)), alpha=0.7, edgecolor='black')
axes[1,0].set_title('Average Spending by Cluster', fontweight='bold', fontsize=12)
axes[1,0].set_xlabel('Cluster ID')
axes[1,0].set_ylabel('Average Spending ($)')
axes[1,0].set_xticks(range(5))

# Plot 5: Risk distribution by cluster
risk_by_cluster = [fraud_report[fraud_report['Cluster']==i]['RiskScore'].values for i in range(5)]
bp = axes[1,1].boxplot(risk_by_cluster, labels=range(5), patch_artist=True)
for patch, color in zip(bp['boxes'], plt.cm.tab10(range(5))):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
axes[1,1].set_title('Risk Score Distribution by Cluster', fontweight='bold', fontsize=12)
axes[1,1].set_xlabel('Cluster ID')
axes[1,1].set_ylabel('Risk Score')

# Plot 6: Anomalies per cluster
anomaly_counts = [fraud_report[fraud_report['Cluster']==i]['Anomaly_Consensus'].sum() for i in range(5)]
axes[1,2].bar(range(5), anomaly_counts, color='red', alpha=0.7, edgecolor='black')
axes[1,2].set_title('High-Risk Customers per Cluster', fontweight='bold', fontsize=12)
axes[1,2].set_xlabel('Cluster ID')
axes[1,2].set_ylabel('Number of Anomalies')
axes[1,2].set_xticks(range(5))

plt.tight_layout()
plt.savefig(os.path.join(DATA_DIR, 'fraud_5clusters_visualization.png'), dpi=300, bbox_inches='tight')
print("Visualization saved")

print("\n" + "="*80)
print("5-CLUSTER ANALYSIS COMPLETE!")
print("="*80)
print("\nGenerated Files:")
print("  - online_retail_processed/fraud_detection_5clusters.csv")
print("  - online_retail_processed/fraud_5clusters_visualization.png")
print(f"\nSummary:")
print(f"  Total customers: {len(fraud_report)}")
print(f"  Clusters: 5")
print(f"  High-risk customers: {anomaly_consensus.sum()}")
print(f"  Highest risk score: {fraud_report['RiskScore'].max():.3f}")
print("="*80)
