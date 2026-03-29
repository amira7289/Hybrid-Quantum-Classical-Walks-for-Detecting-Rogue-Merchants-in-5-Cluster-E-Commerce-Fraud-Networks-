"""Fraud Detection Analysis for Online Retail II"""
import pandas as pd
import numpy as np
import networkx as nx
from gensim.models import Word2Vec
from sklearn.manifold import TSNE
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("FRAUD DETECTION ANALYSIS - Online Retail II")
print("="*80)

# Load network
print("\n[1/4] Loading network and customer data...")
adj_matrix = np.loadtxt('online_retail_processed/adjacency_matrix.txt', dtype=int)
G = nx.from_numpy_array(adj_matrix)
customer_info = pd.read_csv('online_retail_processed/customer_info.csv')
print(f"Network: {G.number_of_nodes()} customers, {G.number_of_edges()} connections")

# Load walks
print("\n[2/4] Loading walk data...")
walks_classical = []
with open('online_retail_processed/classical_walks.txt', 'r') as f:
    for line in f:
        walk = line.strip().split()
        if len(walk) > 1:
            walks_classical.append(walk)
print(f"Classical walks: {len(walks_classical)} sequences")

# Train embeddings
print("\n[3/4] Training embeddings...")
model_classical = Word2Vec(sentences=walks_classical, vector_size=64, window=5, 
                          min_count=1, workers=4, sg=1, epochs=20)

# Get embeddings for nodes that appear in walks
embeddings_classical = []
for i in range(G.number_of_nodes()):
    if str(i) in model_classical.wv:
        embeddings_classical.append(model_classical.wv[str(i)])
    else:
        # For nodes not in walks, use average embedding
        embeddings_classical.append(np.mean([model_classical.wv[w] for w in model_classical.wv.index_to_key], axis=0))
embeddings_classical = np.array(embeddings_classical)
print(f"Embeddings trained ({embeddings_classical.shape[0]} nodes)")

# Anomaly detection
print("\n[4/4] Detecting anomalies...")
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
n_consensus = np.sum(anomaly_consensus)

print(f"\nAnomaly Detection Results:")
print(f"  Classical method: {np.sum(anomaly_classical == -1)} anomalies")
print(f"  Distance method: {np.sum(anomaly_distance)} anomalies")
print(f"  Degree method: {np.sum(anomaly_degree)} anomalies")
print(f"  Consensus (high confidence): {n_consensus} anomalies")

# Create fraud report
print("\nGenerating fraud report...")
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
fraud_report.to_csv('online_retail_processed/fraud_detection_report.csv', index=False)
print("Fraud report saved")

# Print top suspicious customers
print("\nTOP 10 SUSPICIOUS CUSTOMERS:")
print("-" * 80)
for idx, row in fraud_report.head(10).iterrows():
    print(f"\nCustomer {row['OriginalCustomerID']:.0f} (Node {row['MappedID']}):")
    print(f"  Risk Score: {row['RiskScore']:.3f}")
    print(f"  Total Spent: ${row['TotalSpent']:.2f}")
    print(f"  Orders: {row['OrderCount']}")
    print(f"  Spending Volatility: {row['SpendingVolatility']:.2f}")
    flags = []
    if row['Anomaly_Classical']: flags.append('Classical')
    if row['Anomaly_Distance']: flags.append('Distance')
    if row['Anomaly_Degree']: flags.append('Degree')
    if row['Anomaly_Consensus']: flags.append('CONSENSUS')
    print(f"  Flags: {', '.join(flags) if flags else 'None'}")

# Visualization
print("\nCreating visualizations...")
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# t-SNE visualization
tsne = TSNE(n_components=2, random_state=42, perplexity=30)
embeddings_2d = tsne.fit_transform(embeddings_classical)
colors = ['red' if x else 'blue' for x in anomaly_consensus]
axes[0,0].scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], c=colors, alpha=0.6, s=50)
axes[0,0].set_title('Customer Embeddings (Red = High-Risk)', fontweight='bold')

# Risk score distribution
axes[0,1].hist(fraud_report['RiskScore'], bins=30, color='orange', alpha=0.7, edgecolor='black')
axes[0,1].axvline(fraud_report['RiskScore'].quantile(0.9), color='red', linestyle='--')
axes[0,1].set_title('Risk Score Distribution', fontweight='bold')
axes[0,1].set_xlabel('Risk Score')

# Spending vs Risk
axes[1,0].scatter(fraud_report['TotalSpent'], fraud_report['RiskScore'], alpha=0.6, s=60)
axes[1,0].set_title('Spending vs Risk Score', fontweight='bold')
axes[1,0].set_xlabel('Total Spending ($)')
axes[1,0].set_ylabel('Risk Score')
axes[1,0].set_xscale('log')

# Anomaly methods comparison
methods = ['Classical', 'Distance', 'Degree', 'Consensus']
counts = [np.sum(fraud_report['Anomaly_Classical']), np.sum(fraud_report['Anomaly_Distance']),
          np.sum(fraud_report['Anomaly_Degree']), np.sum(fraud_report['Anomaly_Consensus'])]
axes[1,1].barh(methods, counts, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A'])
axes[1,1].set_title('Anomaly Detection Methods', fontweight='bold')
axes[1,1].set_xlabel('Number of Anomalies')

plt.tight_layout()
plt.savefig('online_retail_processed/fraud_analysis_results.png', dpi=300, bbox_inches='tight')
print("Visualization saved")

print("\n" + "="*80)
print("FRAUD DETECTION COMPLETE!")
print("="*80)
print("\nGenerated Files:")
print("  - online_retail_processed/fraud_detection_report.csv")
print("  - online_retail_processed/fraud_analysis_results.png")
print(f"\nKey Findings:")
print(f"  High-risk customers (consensus): {n_consensus}")
print(f"  Highest risk score: {fraud_report['RiskScore'].max():.3f}")
print("="*80)
