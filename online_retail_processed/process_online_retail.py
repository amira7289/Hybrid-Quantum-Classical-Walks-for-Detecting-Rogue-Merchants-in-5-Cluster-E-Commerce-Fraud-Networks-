"""
Process Online Retail II Dataset for Fraud Detection
Converts transaction data into a merchant/customer network for quantum-classical walk analysis
"""

import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("📊 Online Retail II Dataset Processing for Fraud Detection")
print("="*80)

# ==============================================================================
# Step 1: Load and Explore the Dataset
# ==============================================================================
print("\n[1/7] Loading dataset...")
df = pd.read_excel('online_retail_II.xlsx/online_retail_II.xlsx', sheet_name='Year 2009-2010')

print(f"✓ Loaded {len(df):,} transactions")
print(f"  Columns: {list(df.columns)}")
print(f"\nFirst few rows:")
print(df.head())

print(f"\nDataset Info:")
print(f"  Date range: {df['InvoiceDate'].min()} to {df['InvoiceDate'].max()}")
print(f"  Unique customers: {df['Customer ID'].nunique():,}")
print(f"  Unique invoices: {df['Invoice'].nunique():,}")
print(f"  Unique products: {df['StockCode'].nunique():,}")
print(f"  Countries: {df['Country'].nunique()}")

# ==============================================================================
# Step 2: Data Cleaning
# ==============================================================================
print("\n[2/7] Cleaning data...")

# Remove rows with missing Customer ID
df_clean = df.dropna(subset=['Customer ID'])
print(f"  After removing missing Customer IDs: {len(df_clean):,} rows")

# Keep a copy with cancellations for ReturnRate calculation
df_with_cancels = df_clean.copy()
df_with_cancels['IsCancelled'] = df_with_cancels['Invoice'].astype(str).str.startswith('C')

# Remove cancelled transactions for main analysis
df_clean = df_clean[~df_clean['Invoice'].astype(str).str.startswith('C')]
print(f"  After removing cancellations: {len(df_clean):,} rows")

# Remove invalid quantities and prices
df_clean = df_clean[(df_clean['Quantity'] > 0) & (df_clean['Price'] > 0)]
print(f"  After removing invalid quantities/prices: {len(df_clean):,} rows")

# Add transaction value column
df_clean['TransactionValue'] = df_clean['Quantity'] * df_clean['Price']

# Add transaction hour for HourEntropy
df_clean['InvoiceDate'] = pd.to_datetime(df_clean['InvoiceDate'])
df_clean['Hour'] = df_clean['InvoiceDate'].dt.hour

print(f"\n✓ Clean dataset: {len(df_clean):,} transactions")

# ==============================================================================
# Step 3: Customer Profiling & Anomaly Detection Features
# ==============================================================================
print("\n[3/7] Creating customer profiles...")

# Aggregate customer metrics
customer_metrics = df_clean.groupby('Customer ID').agg({
    'Invoice': 'nunique',  # Number of orders
    'TransactionValue': ['sum', 'mean', 'std'],  # Spending patterns
    'Quantity': ['sum', 'mean'],  # Purchase volume
    'StockCode': 'nunique',  # Product diversity
    'Country': lambda x: x.mode()[0] if len(x) > 0 else 'Unknown'  # Primary country
}).reset_index()

customer_metrics.columns = ['CustomerID', 'OrderCount', 'TotalSpent', 'AvgOrderValue', 
                           'StdOrderValue', 'TotalQuantity', 'AvgQuantity', 
                           'ProductDiversity', 'Country']

# Calculate additional fraud indicators
customer_metrics['SpendingVolatility'] = (
    customer_metrics['StdOrderValue'] / (customer_metrics['AvgOrderValue'] + 1)
)
# FIX: Fill NaN for single-order customers (std is undefined → set 0)
customer_metrics['SpendingVolatility'] = customer_metrics['SpendingVolatility'].fillna(0.0)
customer_metrics['QuantityPerOrder'] = customer_metrics['TotalQuantity'] / customer_metrics['OrderCount']

# ── NEW FRAUD FEATURES ────────────────────────────────────────────────────
# ReturnRate: fraction of a customer's invoices that were cancellations
cancel_counts = (
    df_with_cancels[df_with_cancels['IsCancelled']]
    .groupby('Customer ID')['Invoice']
    .nunique()
    .rename('CancelCount')
)
total_counts = (
    df_with_cancels
    .groupby('Customer ID')['Invoice']
    .nunique()
    .rename('TotalInvoices')
)
customer_metrics = customer_metrics.merge(
    cancel_counts, left_on='CustomerID', right_index=True, how='left'
).merge(
    total_counts, left_on='CustomerID', right_index=True, how='left'
)
customer_metrics['CancelCount']   = customer_metrics['CancelCount'].fillna(0)
customer_metrics['TotalInvoices'] = customer_metrics['TotalInvoices'].fillna(
    customer_metrics['OrderCount'])
customer_metrics['ReturnRate'] = (
    customer_metrics['CancelCount'] / (customer_metrics['TotalInvoices'] + 1e-9)
).clip(0, 1)

# HourEntropy: entropy of transaction hour distribution → high = suspiciously
# active across all hours (bots/automated fraud)
def hour_entropy(hours):
    counts = np.zeros(24)
    for h in hours:
        counts[int(h)] += 1
    p = counts / (counts.sum() + 1e-12)
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p + 1e-12)))

hour_ent = df_clean.groupby('Customer ID')['Hour'].apply(hour_entropy).rename('HourEntropy')
customer_metrics = customer_metrics.merge(
    hour_ent, left_on='CustomerID', right_index=True, how='left'
)
customer_metrics['HourEntropy'] = customer_metrics['HourEntropy'].fillna(0.0)

print(f"✓ Profiled {len(customer_metrics):,} customers (with ReturnRate & HourEntropy)")
print(f"\nCustomer Statistics:")
print(customer_metrics[['TotalSpent','SpendingVolatility','ReturnRate','HourEntropy']].describe())

# ==============================================================================
# Step 4: Build Customer Network (Graph)
# ==============================================================================
print("\n[4/7] Building customer network graph...")

# Method: Connect customers who bought the same products (product-based similarity)
# This creates a network where edges represent shared product purchases

# Get product purchase matrix (customers × products)
product_purchases = df_clean.groupby(['Customer ID', 'StockCode']).size().reset_index(name='count')

# Find customer pairs who bought same products
print("  Finding customer similarities...")
customer_products = product_purchases.groupby('Customer ID')['StockCode'].apply(set).to_dict()

# Build edge list based on product overlap
edges = []
customer_list = list(customer_products.keys())
n_customers = len(customer_list)

# Sample top 100 most active customers for manageable network size
top_customers = customer_metrics.nlargest(100, 'TotalSpent')['CustomerID'].tolist()
print(f"  Using top 100 customers by spending for network construction")

top_customer_products = {cust: customer_products[cust] for cust in top_customers if cust in customer_products}

# Calculate Jaccard similarity for shared products
print("  Calculating customer similarities (this may take a moment)...")
for i, cust1 in enumerate(top_customers):
    if cust1 not in top_customer_products:
        continue
    for cust2 in top_customers[i+1:]:
        if cust2 not in top_customer_products:
            continue
        
        products1 = top_customer_products[cust1]
        products2 = top_customer_products[cust2]
        
        # Jaccard similarity
        intersection = len(products1 & products2)
        union = len(products1 | products2)
        
        if union > 0:
            similarity = intersection / union
            # Only connect if similarity is significant (threshold: 0.05)
            if similarity >= 0.05:
                edges.append((cust1, cust2, similarity))
    
    if (i + 1) % 20 == 0:
        print(f"    Processed {i+1}/{len(top_customers)} customers...")

print(f"✓ Found {len(edges):,} customer connections")

# ==============================================================================
# Step 5: Create NetworkX Graph
# ==============================================================================
print("\n[5/7] Creating network graph...")

G = nx.Graph()

# Get customer data for top customers
top_customers_data = customer_metrics[customer_metrics['CustomerID'].isin(top_customers)].copy()

# Add nodes with attributes
for idx, row in top_customers_data.iterrows():
    if row['CustomerID'] in top_customers:
        G.add_node(row['CustomerID'], 
                  total_spent=row['TotalSpent'],
                  order_count=row['OrderCount'],
                  product_diversity=row['ProductDiversity'],
                  country=row['Country'])

# Add edges
for cust1, cust2, weight in edges:
    G.add_edge(cust1, cust2, weight=weight)

# Map customer IDs to sequential node IDs (0-99)
node_mapping = {cust_id: i for i, cust_id in enumerate(sorted(G.nodes()))}
reverse_mapping = {i: cust_id for cust_id, i in node_mapping.items()}

G_mapped = nx.relabel_nodes(G, node_mapping)

print(f"✓ Network created:")
print(f"  Nodes (customers): {G_mapped.number_of_nodes()}")
print(f"  Edges (connections): {G_mapped.number_of_edges()}")
print(f"  Average degree: {np.mean([d for n, d in G_mapped.degree()]):.2f}")
print(f"  Network density: {nx.density(G_mapped):.4f}")

# ==============================================================================
# Step 6: Detect Communities (Business Clusters)
# ==============================================================================
print("\n[6/7] Detecting business clusters...")

# Use community detection to find natural groupings
from networkx.algorithms import community

# Louvain community detection
communities = community.louvain_communities(G_mapped, seed=42)
print(f"✓ Detected {len(communities)} communities")

# Assign community labels to nodes
node_community = {}
for comm_id, comm_nodes in enumerate(communities):
    for node in comm_nodes:
        node_community[node] = comm_id
    print(f"  Community {comm_id}: {len(comm_nodes)} customers")

# ==============================================================================
# Step 7: Export Data for Quantum-Classical Walk Analysis
# ==============================================================================
print("\n[7/7] Exporting processed data...")

# Create output directory
import os
os.makedirs('online_retail_processed', exist_ok=True)

# 7.1 Export adjacency matrix
adj_matrix = nx.to_numpy_array(G_mapped, dtype=int, weight=None)
np.savetxt('online_retail_processed/adjacency_matrix.txt', adj_matrix, fmt='%d')
print(f"✓ Saved adjacency matrix (100×100)")

# 7.2 Export node colors (community labels)
with open('online_retail_processed/node_colors.txt', 'w') as f:
    for node in sorted(G_mapped.nodes()):
        comm = node_community.get(node, 0)
        f.write(f"{node} {comm}\n")
print(f"✓ Saved community labels")

# 7.3 Export edge list
with open('online_retail_processed/edges.txt', 'w') as f:
    for u, v in G_mapped.edges():
        f.write(f"{u} {v}\n")
print(f"✓ Saved edge list ({G_mapped.number_of_edges()} edges)")

# 7.4 Export customer mapping and metrics
customer_info = []
for mapped_id in sorted(G_mapped.nodes()):
    original_id = reverse_mapping[mapped_id]
    customer_data = customer_metrics[customer_metrics['CustomerID'] == original_id].iloc[0]
    customer_info.append({
        'MappedID': mapped_id,
        'OriginalCustomerID': original_id,
        'Community': node_community.get(mapped_id, 0),
        'TotalSpent': customer_data['TotalSpent'],
        'OrderCount': customer_data['OrderCount'],
        'ProductDiversity': customer_data['ProductDiversity'],
        'Country': customer_data['Country'],
        'AvgOrderValue': customer_data['AvgOrderValue'],
        'SpendingVolatility': customer_data['SpendingVolatility'],  # NaN-free
        'ReturnRate': customer_data.get('ReturnRate', 0.0),
        'HourEntropy': customer_data.get('HourEntropy', 0.0),
    })

customer_info_df = pd.DataFrame(customer_info)
customer_info_df.to_csv('online_retail_processed/customer_info.csv', index=False)
print(f"✓ Saved customer information mapping (with ReturnRate & HourEntropy)")

# Also export a dedicated fraud_features.csv
customer_info_df.to_csv('online_retail_processed/fraud_features.csv', index=False)
print(f"✓ Saved fraud_features.csv")

# ==============================================================================
# Visualization: Network Structure
# ==============================================================================
print("\n[8/7] Creating visualizations...")

fig, axes = plt.subplots(2, 2, figsize=(16, 14))

# Plot 1: Network Graph
ax1 = axes[0, 0]
pos = nx.spring_layout(G_mapped, k=0.5, iterations=50, seed=42)
colors = [node_community.get(node, 0) for node in G_mapped.nodes()]
nx.draw_networkx_nodes(G_mapped, pos, node_color=colors, node_size=100, 
                       cmap='tab10', alpha=0.8, ax=ax1)
nx.draw_networkx_edges(G_mapped, pos, alpha=0.2, ax=ax1)
ax1.set_title('Customer Network (Color = Community)', fontsize=14, fontweight='bold')
ax1.axis('off')

# Plot 2: Degree Distribution
ax2 = axes[0, 1]
degrees = [d for n, d in G_mapped.degree()]
ax2.hist(degrees, bins=20, color='steelblue', alpha=0.7, edgecolor='black')
ax2.set_xlabel('Node Degree (Number of Connections)', fontsize=11)
ax2.set_ylabel('Frequency', fontsize=11)
ax2.set_title('Degree Distribution\n(Outliers may indicate fraud)', fontsize=14, fontweight='bold')
ax2.axvline(np.mean(degrees), color='red', linestyle='--', label=f'Mean: {np.mean(degrees):.1f}')
ax2.axvline(np.mean(degrees) + 2*np.std(degrees), color='orange', linestyle='--', 
           label=f'Mean + 2σ: {np.mean(degrees) + 2*np.std(degrees):.1f}')
ax2.legend()
ax2.grid(True, alpha=0.3)

# Plot 3: Spending Distribution by Community
ax3 = axes[1, 0]
community_spending = customer_info_df.groupby('Community')['TotalSpent'].apply(list)
ax3.boxplot([community_spending[i] if i in community_spending.index else [] 
            for i in range(len(communities))], 
           labels=[f'C{i}' for i in range(len(communities))])
ax3.set_xlabel('Community', fontsize=11)
ax3.set_ylabel('Total Spending ($)', fontsize=11)
ax3.set_title('Spending Distribution by Community', fontsize=14, fontweight='bold')
ax3.grid(True, alpha=0.3)

# Plot 4: Community Size Distribution
ax4 = axes[1, 1]
community_sizes = [len(comm) for comm in communities]
bars = ax4.bar(range(len(communities)), community_sizes, color='teal', alpha=0.7, edgecolor='black')
ax4.set_xlabel('Community ID', fontsize=11)
ax4.set_ylabel('Number of Customers', fontsize=11)
ax4.set_title('Community Size Distribution', fontsize=14, fontweight='bold')
ax4.set_xticks(range(len(communities)))
ax4.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for bar, size in zip(bars, community_sizes):
    height = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width()/2., height,
            f'{int(size)}', ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.savefig('online_retail_processed/network_overview.png', dpi=300, bbox_inches='tight')
print("✓ Saved network visualization")

# ==============================================================================
# Summary Report
# ==============================================================================
print("\n" + "="*80)
print("📊 PROCESSING COMPLETE!")
print("="*80)
print("\n✅ Generated Files:")
print("  📁 online_retail_processed/")
print("     ├── adjacency_matrix.txt       (100×100 network connections)")
print("     ├── node_colors.txt            (Community labels)")
print("     ├── edges.txt                  (Edge list format)")
print("     ├── customer_info.csv          (Customer metrics & mapping)")
print("     └── network_overview.png       (Visualization)")

print("\n📈 Network Statistics:")
print(f"  Customers analyzed: 100 (top spenders)")
print(f"  Communities detected: {len(communities)}")
print(f"  Network connections: {G_mapped.number_of_edges()}")
print(f"  Average connections per customer: {np.mean(degrees):.1f}")
print(f"  Network density: {nx.density(G_mapped):.4f}")

print("\n🎯 Next Steps:")
print("  1. Run quantum-classical walk analysis:")
print("     python run_online_retail_analysis.py")
print("\n  2. Or use existing scripts with new data:")
print("     python main.py --input online_retail_processed/edges.txt")
print("     python generate_5node_quantum_walks.py")
print("     python visualize_5node_clusters.py")

print("\n💡 Fraud Detection:")
print("  Look for customers with:")
print("  • Extremely high/low degree (isolated or over-connected)")
print("  • Unusual spending patterns (high volatility)")
print("  • Community outliers (don't fit any cluster)")
print("  • Consensus anomalies (flagged by both quantum & classical methods)")

print("\n" + "="*80)
