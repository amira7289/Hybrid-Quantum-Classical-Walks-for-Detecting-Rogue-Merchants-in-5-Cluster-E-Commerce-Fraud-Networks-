
import pandas as pd
import numpy as np
import networkx as nx
from gensim.models import Word2Vec
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys

# Dynamic absolute path resolution for wherever the script is run from
if os.path.basename(os.path.dirname(os.path.abspath(__file__))) == 'online_retail_processed':
    DATA_DIR = os.path.dirname(os.path.abspath(__file__))
else:
    DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'online_retail_processed')

print("="*80)
print("🔍 FRAUD DETECTION ANALYSIS - Online Retail II")
print("="*80)

# Load network
print("\n[1/4] Loading network and customer data...")
adj_matrix = np.loadtxt(os.path.join(DATA_DIR, 'adjacency_matrix.txt'), dtype=int)
G = nx.from_numpy_array(adj_matrix)
customer_info = pd.read_csv(os.path.join(DATA_DIR, 'customer_info.csv'))

print(f"✓ Network: {G.number_of_nodes()} customers, {G.number_of_edges()} connections")
print(f"✓ Customer data loaded: {len(customer_info)} records")

# Load walks
print("\n[2/4] Loading walk data...")
walks_classical = []
walks_quantum = {}

if os.path.exists(os.path.join(DATA_DIR, 'classical_walks.txt')):
    with open(os.path.join(DATA_DIR, 'classical_walks.txt'), 'r') as f:
        for line in f:
            walk = line.strip().split()
            if len(walk) > 1:
                walks_classical.append(walk)
    print(f"✓ Classical walks: {len(walks_classical)} sequences")
else:
    print("⚠️  Classical walks not found, generating simple walks...")
    # Generate simple random walks
    for node in G.nodes():
        for _ in range(2):
            walk = [str(node)]
            current = node
            for _ in range(10):
                neighbors = list(G.neighbors(current))
                if neighbors:
                    current = np.random.choice(neighbors)
                    walk.append(str(current))
            walks_classical.append(walk)
    print(f"✓ Generated {len(walks_classical)} classical walks")

# Load quantum walks if available
for alpha_idx in [1, 2, 3]:
    qwalk_file = os.path.join(DATA_DIR, f'qwalks_alpha_{alpha_idx}.txt')
    if os.path.exists(qwalk_file):
        with open(qwalk_file, 'r') as f:
            walks = []
            for line in f:
                walk = line.strip().split()
                if len(walk) > 1:
                    walks.append(walk)
            walks_quantum[f'alpha_{alpha_idx}'] = walks
            print(f"✓ Quantum walks (alpha {alpha_idx/10:.1f}): {len(walks)} sequences")

if not walks_quantum:
    print("⚠️  No quantum walks found, analysis will use classical walks only")

# Train embeddings
print("\n[3/4] Training embeddings...")

# Classical embeddings
model_classical = Word2Vec(sentences=walks_classical, vector_size=64, window=5, 
                          min_count=1, workers=4, sg=1, epochs=20)
print(f"✓ Classical embeddings trained")

embeddings_classical = []
for i in range(G.number_of_nodes()):
    if str(i) in model_classical.wv:
        embeddings_classical.append(model_classical.wv[str(i)])
    else:
        embeddings_classical.append(np.mean([model_classical.wv[w] for w in model_classical.wv.index_to_key], axis=0))
embeddings_classical = np.array(embeddings_classical)

# Quantum embeddings (if available)
embeddings_quantum = {}
for key, walks in walks_quantum.items():
    model = Word2Vec(sentences=walks, vector_size=64, window=5,
                    min_count=1, workers=4, sg=1, epochs=20)
    emb_q = []
    for i in range(G.number_of_nodes()):
        if str(i) in model.wv:
            emb_q.append(model.wv[str(i)])
        else:
            emb_q.append(np.mean([model.wv[w] for w in model.wv.index_to_key], axis=0))
    embeddings_quantum[key] = np.array(emb_q)
    print(f"✓ Quantum embeddings trained ({key})")

# Anomaly detection
print("\n[4/4] Detecting anomalies...")

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# Method 1: Isolation Forest on classical embeddings
scaler = StandardScaler()
embeddings_scaled = scaler.fit_transform(embeddings_classical)

iso_forest = IsolationForest(contamination=0.1, random_state=42)
anomaly_classical = iso_forest.fit_predict(embeddings_scaled)
anomaly_classical_scores = iso_forest.score_samples(embeddings_scaled)

# Method 2: Distance-based anomalies
from scipy.spatial.distance import cdist
centroid = np.mean(embeddings_classical, axis=0)
distances = np.linalg.norm(embeddings_classical - centroid, axis=1)
distance_threshold = np.mean(distances) + 2 * np.std(distances)
anomaly_distance = distances > distance_threshold

# Method 3: Network-based anomalies
degrees = dict(G.degree())
degree_values = np.array([degrees[i] for i in range(G.number_of_nodes())])
degree_threshold = np.mean(degree_values) + 2 * np.std(degree_values)
anomaly_degree = degree_values > degree_threshold

# Consensus anomalies
anomaly_consensus = (anomaly_classical == -1) & anomaly_distance
n_consensus = np.sum(anomaly_consensus)

print(f"\n📊 Anomaly Detection Results:")
print(f"  Classical method: {np.sum(anomaly_classical == -1)} anomalies")
print(f"  Distance method: {np.sum(anomaly_distance)} anomalies")
print(f"  Degree method: {np.sum(anomaly_degree)} anomalies")
print(f"  Consensus (high confidence): {n_consensus} anomalies")

# Create fraud report
print("\n📝 Generating fraud report...")

fraud_report = customer_info.copy()
fraud_report['AnomalyScore_Classical'] = -anomaly_classical_scores
fraud_report['Anomaly_Classical'] = anomaly_classical == -1
fraud_report['Anomaly_Distance'] = anomaly_distance
fraud_report['Anomaly_Degree'] = anomaly_degree
fraud_report['Anomaly_Consensus'] = anomaly_consensus
fraud_report['NetworkDegree'] = degree_values
fraud_report['DistanceFromCenter'] = distances

# Risk scoring
fraud_report['RiskScore'] = (
    fraud_report['Anomaly_Classical'].astype(int) * 0.3 +
    fraud_report['Anomaly_Distance'].astype(int) * 0.3 +
    fraud_report['Anomaly_Degree'].astype(int) * 0.2 +
    fraud_report['AnomalyScore_Classical'] / fraud_report['AnomalyScore_Classical'].max() * 0.2
)

fraud_report = fraud_report.sort_values('RiskScore', ascending=False)

# Save report
fraud_report.to_csv(os.path.join(DATA_DIR, 'fraud_detection_report.csv'), index=False)
print(f"✓ Fraud report saved")

# Print top suspicious customers
print("\n🚨 TOP 10 SUSPICIOUS CUSTOMERS:")
print("-" * 80)
for idx, row in fraud_report.head(10).iterrows():
    print(f"\nCustomer {row['OriginalCustomerID']:.0f} (Node {row['MappedID']}):")
    print(f"  Community: {row['Community']}")
    print(f"  Risk Score: {row['RiskScore']:.3f}")
    print(f"  Total Spent: ${row['TotalSpent']:.2f}")
    print(f"  Orders: {row['OrderCount']}")
    print(f"  Spending Volatility: {row['SpendingVolatility']:.2f}")
    print(f"  Network Degree: {row['NetworkDegree']}")
    print(f"  Flags: ", end='')
    flags = []
    if row['Anomaly_Classical']:
        flags.append('Classical')
    if row['Anomaly_Distance']:
        flags.append('Distance')
    if row['Anomaly_Degree']:
        flags.append('Degree')
    if row['Anomaly_Consensus']:
        flags.append('⚠️ CONSENSUS')
    print(', '.join(flags) if flags else 'None')

# Visualization
print("\n📊 Creating visualizations...")

fig = plt.figure(figsize=(18, 12))
gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

# 1. t-SNE visualization
ax1 = fig.add_subplot(gs[0, :2])
tsne = TSNE(n_components=2, random_state=42, perplexity=30)
embeddings_2d = tsne.fit_transform(embeddings_classical)

colors = ['red' if x else 'blue' for x in anomaly_consensus]
ax1.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], c=colors, alpha=0.6, s=50)
ax1.set_title('Customer Embeddings (t-SNE)\nRed = High-Risk Anomalies', 
             fontsize=14, fontweight='bold')
ax1.set_xlabel('t-SNE Dimension 1')
ax1.set_ylabel('t-SNE Dimension 2')

# 2. Risk score distribution
ax2 = fig.add_subplot(gs[0, 2])
ax2.hist(fraud_report['RiskScore'], bins=30, color='orange', alpha=0.7, edgecolor='black')
ax2.axvline(fraud_report['RiskScore'].quantile(0.9), color='red', 
           linestyle='--', label='90th percentile')
ax2.set_xlabel('Risk Score')
ax2.set_ylabel('Frequency')
ax2.set_title('Risk Score Distribution', fontweight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)

# 3. Spending vs Risk
ax3 = fig.add_subplot(gs[1, 0])
scatter = ax3.scatter(fraud_report['TotalSpent'], fraud_report['RiskScore'],
                     c=fraud_report['Community'], cmap='tab10', alpha=0.6, s=60)
ax3.set_xlabel('Total Spending ($)')
ax3.set_ylabel('Risk Score')
ax3.set_title('Spending vs Risk Score', fontweight='bold')
ax3.set_xscale('log')
plt.colorbar(scatter, ax=ax3, label='Community')
ax3.grid(True, alpha=0.3)

# 4. Network degree vs Risk
ax4 = fig.add_subplot(gs[1, 1])
ax4.scatter(fraud_report['NetworkDegree'], fraud_report['RiskScore'],
           c=fraud_report['Anomaly_Consensus'], cmap='RdYlGn_r', alpha=0.6, s=60)
ax4.set_xlabel('Network Degree (Connections)')
ax4.set_ylabel('Risk Score')
ax4.set_title('Network Activity vs Risk', fontweight='bold')
ax4.grid(True, alpha=0.3)

# 5. Volatility vs Risk
ax5 = fig.add_subplot(gs[1, 2])
ax5.scatter(fraud_report['SpendingVolatility'], fraud_report['RiskScore'],
           alpha=0.6, s=60, c='purple')
ax5.set_xlabel('Spending Volatility')
ax5.set_ylabel('Risk Score')
ax5.set_title('Spending Volatility vs Risk', fontweight='bold')
ax5.grid(True, alpha=0.3)

# 6. Community risk distribution
ax6 = fig.add_subplot(gs[2, 0])
community_risk = fraud_report.groupby('Community')['RiskScore'].mean()
bars = ax6.bar(community_risk.index, community_risk.values, 
              color='steelblue', alpha=0.7, edgecolor='black')
ax6.set_xlabel('Community')
ax6.set_ylabel('Average Risk Score')
ax6.set_title('Risk by Community', fontweight='bold')
ax6.grid(True, alpha=0.3, axis='y')

# 7. Anomaly method Venn-like comparison
ax7 = fig.add_subplot(gs[2, 1])
methods = ['Classical', 'Distance', 'Degree', 'Consensus']
counts = [
    np.sum(fraud_report['Anomaly_Classical']),
    np.sum(fraud_report['Anomaly_Distance']),
    np.sum(fraud_report['Anomaly_Degree']),
    np.sum(fraud_report['Anomaly_Consensus'])
]
bars = ax7.barh(methods, counts, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A'])
ax7.set_xlabel('Number of Anomalies Detected')
ax7.set_title('Anomaly Detection Methods', fontweight='bold')
ax7.grid(True, alpha=0.3, axis='x')

# Add value labels
for bar, count in zip(bars, counts):
    ax7.text(bar.get_width(), bar.get_y() + bar.get_height()/2,
            f' {count}', ha='left', va='center', fontweight='bold')

# 8. Top 10 riskiest customers
ax8 = fig.add_subplot(gs[2, 2])
top10 = fraud_report.head(10)
bars = ax8.barh(range(10), top10['RiskScore'].values, color='crimson', alpha=0.7)
ax8.set_yticks(range(10))
ax8.set_yticklabels([f"C{int(cid)}" for cid in top10['OriginalCustomerID'].values], 
                     fontsize=9)
ax8.set_xlabel('Risk Score')
ax8.set_title('Top 10 Riskiest Customers', fontweight='bold')
ax8.invert_yaxis()
ax8.grid(True, alpha=0.3, axis='x')

plt.savefig(os.path.join(DATA_DIR, 'fraud_analysis_results.png'), 
           dpi=300, bbox_inches='tight')
print("✓ Visualization saved")

print("\n" + "="*80)
print("✅ FRAUD DETECTION ANALYSIS COMPLETE!")
print("="*80)
print("\n📁 Generated Files:")
print("  - fraud_detection_report.csv (Detailed results)")
print("  - fraud_analysis_results.png (Visualization)")
print("\n🎯 Key Findings:")
print(f"  • High-risk customers (consensus): {n_consensus}")
print(f"  • Highest risk score: {fraud_report['RiskScore'].max():.3f}")
print(f"  • Communities analyzed: {fraud_report['Community'].nunique()}")
print("\n💡 Next Steps:")
print("  • Review top suspicious customers in fraud_detection_report.csv")
print("  • Investigate customers with consensus anomalies")
print("  • Monitor high volatility spenders")
print("\n" + "="*80)
