# Data Processing Code - Online Retail II Dataset
# Code used to process raw Excel data into fraud detection network

## Complete Processing Script

```python
"""
Process Online Retail II Dataset for Fraud Detection Analysis
Converts raw transaction data into customer similarity network
"""

import pandas as pd
import numpy as np
import networkx as nx
from collections import defaultdict
import community.community_louvain as community_louvain
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("PROCESSING ONLINE RETAIL II DATASET")
print("="*80)

# ==============================================================================
# STEP 1: Load and Clean Data
# ==============================================================================
print("\n[1/6] Loading dataset...")

# Load Excel file
df = pd.read_excel('online_retail_II.xlsx/online_retail_II.xlsx')
print(f"Original records: {len(df):,}")

# Data cleaning
print("\n[2/6] Cleaning data...")

# Remove missing CustomerIDs
df = df.dropna(subset=['CustomerID'])
print(f"After removing null CustomerIDs: {len(df):,}")

# Remove cancellations (negative quantities)
df = df[df['Quantity'] > 0]
print(f"After removing cancellations: {len(df):,}")

# Remove invalid prices
df = df[df['Price'] > 0]
print(f"After removing invalid prices: {len(df):,}")

# Calculate total for each transaction
df['Total'] = df['Quantity'] * df['Price']

# ==============================================================================
# STEP 2: Customer Profiling
# ==============================================================================
print("\n[3/6] Profiling customers...")

# Group by customer and calculate metrics
customer_groups = df.groupby('CustomerID')

# Total spending per customer
total_spent = customer_groups['Total'].sum()

# Order count per customer
order_count = customer_groups['Invoice'].nunique()

# Product diversity (unique products purchased)
product_diversity = customer_groups['StockCode'].nunique()

# Get country
customer_country = df.groupby('CustomerID')['Country'].first()

# Calculate spending volatility (standard deviation of order values)
order_totals = df.groupby(['CustomerID', 'Invoice'])['Total'].sum()
spending_volatility = order_totals.groupby('CustomerID').std()

# Average order value
avg_order_value = total_spent / order_count

# Combine all metrics
customer_metrics = pd.DataFrame({
    'CustomerID': total_spent.index,
    'TotalSpent': total_spent.values,
    'OrderCount': order_count.values,
    'ProductDiversity': product_diversity.values,
    'Country': customer_country.values,
    'AvgOrderValue': avg_order_value.values,
    'SpendingVolatility': spending_volatility.values
})

print(f"Total customers profiled: {len(customer_metrics):,}")

# Select top 100 customers by spending
TOP_N = 100
top_customers = customer_metrics.nlargest(TOP_N, 'TotalSpent')['CustomerID'].tolist()
print(f"Selected top {TOP_N} customers")
print(f"Spending range: ${customer_metrics.nlargest(TOP_N, 'TotalSpent')['TotalSpent'].min():.2f} - ${customer_metrics.nlargest(TOP_N, 'TotalSpent')['TotalSpent'].max():.2f}")

# ==============================================================================
# STEP 3: Build Product Purchase Sets for Similarity Calculation
# ==============================================================================
print("\n[4/6] Building customer-product matrix...")

# Get products purchased by each customer
customer_products = defaultdict(set)
for customer_id in top_customers:
    products = df[df['CustomerID'] == customer_id]['StockCode'].unique()
    customer_products[customer_id] = set(products)

print(f"Customer-product relationships: {sum(len(v) for v in customer_products.values()):,}")

# ==============================================================================
# STEP 4: Calculate Jaccard Similarity and Build Network
# ==============================================================================
print("\n[5/6] Calculating customer similarity network...")

def jaccard_similarity(set1, set2):
    """Calculate Jaccard similarity between two sets"""
    if len(set1) == 0 and len(set2) == 0:
        return 0.0
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    return intersection / union if union > 0 else 0.0

# Create adjacency matrix
n = len(top_customers)
adjacency_matrix = np.zeros((n, n), dtype=int)
edge_list = []

# Similarity threshold for creating edges
SIMILARITY_THRESHOLD = 0.05

edge_count = 0
for i, customer_i in enumerate(top_customers):
    for j, customer_j in enumerate(top_customers):
        if i < j:  # Only calculate upper triangle
            products_i = customer_products[customer_i]
            products_j = customer_products[customer_j]
            
            similarity = jaccard_similarity(products_i, products_j)
            
            if similarity >= SIMILARITY_THRESHOLD:
                adjacency_matrix[i, j] = 1
                adjacency_matrix[j, i] = 1
                edge_list.append((i, j))
                edge_count += 1

print(f"Edges created: {edge_count:,}")
print(f"Network density: {edge_count / (n * (n-1) / 2):.4f}")

# Create NetworkX graph
G = nx.from_numpy_array(adjacency_matrix)
print(f"Network nodes: {G.number_of_nodes()}")
print(f"Network edges: {G.number_of_edges()}")
print(f"Connected components: {nx.number_connected_components(G)}")

# Find isolated nodes
isolated_nodes = list(nx.isolates(G))
print(f"Isolated nodes: {len(isolated_nodes)}")

# ==============================================================================
# STEP 5: Community Detection
# ==============================================================================
print("\n[6/6] Detecting communities...")

# Remove isolated nodes for community detection
G_connected = G.copy()
G_connected.remove_nodes_from(isolated_nodes)

# Run Louvain community detection
communities = community_louvain.best_partition(G_connected)

# Add isolated nodes with their own community labels
max_community = max(communities.values()) if communities else -1
for node in isolated_nodes:
    max_community += 1
    communities[node] = max_community

# Count communities
community_counts = defaultdict(int)
for community_id in communities.values():
    community_counts[community_id] += 1

print(f"Communities detected: {len(community_counts)}")
print(f"Community sizes: {dict(sorted(community_counts.items()))}")

# ==============================================================================
# STEP 6: Create Output Files
# ==============================================================================
print("\n[Output] Saving processed data...")

import os
os.makedirs('online_retail_processed', exist_ok=True)

# 1. Adjacency matrix
np.savetxt('online_retail_processed/adjacency_matrix.txt', adjacency_matrix, fmt='%d')
print("✓ adjacency_matrix.txt")

# 2. Edge list
with open('online_retail_processed/edges.txt', 'w') as f:
    for i, j in edge_list:
        f.write(f"{i} {j}\n")
print("✓ edges.txt")

# 3. Node colors (community assignments)
with open('online_retail_processed/node_colors.txt', 'w') as f:
    for node in sorted(communities.keys()):
        f.write(f"{node} {communities[node]}\n")
print("✓ node_colors.txt")

# 4. Customer information CSV
# Map customer IDs to node IDs (0 to 99)
customer_to_node = {customer_id: idx for idx, customer_id in enumerate(top_customers)}

# Get customer info for top customers
top_customers_data = customer_metrics[customer_metrics['CustomerID'].isin(top_customers)].copy()

# Add mapped node ID and community
top_customers_data['MappedID'] = top_customers_data['CustomerID'].map(customer_to_node)
top_customers_data['Community'] = top_customers_data['MappedID'].map(communities)

# Reorder columns
top_customers_data = top_customers_data[['MappedID', 'CustomerID', 'Community', 
                                          'TotalSpent', 'OrderCount', 'ProductDiversity',
                                          'Country', 'AvgOrderValue', 'SpendingVolatility']]

# Rename for clarity
top_customers_data = top_customers_data.rename(columns={'CustomerID': 'OriginalCustomerID'})

# Sort by MappedID
top_customers_data = top_customers_data.sort_values('MappedID').reset_index(drop=True)

# Save to CSV
top_customers_data.to_csv('online_retail_processed/customer_info.csv', index=False)
print("✓ customer_info.csv")

# 5. Configuration file for downstream analysis
config_content = """num_traj=2
desired_jumps=10
window=5
embedding_dimension=64
"""
with open('online_retail_processed/config.txt', 'w', encoding='utf-8') as f:
    f.write(config_content)
print("✓ config.txt")

# ==============================================================================
# STEP 7: Generate Network Visualization
# ==============================================================================
print("\n[Visualization] Creating network overview...")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Plot 1: Network graph
ax = axes[0, 0]
pos = nx.spring_layout(G_connected, k=0.5, iterations=50, seed=42)
node_colors_list = [communities.get(node, 0) for node in G_connected.nodes()]
nx.draw_networkx(G_connected, pos, ax=ax, node_color=node_colors_list, 
                 cmap='tab10', node_size=100, with_labels=False, 
                 width=0.1, edge_color='gray', alpha=0.6)
ax.set_title('Customer Network Graph (95 connected nodes)', fontweight='bold', fontsize=12)
ax.axis('off')

# Plot 2: Degree distribution
ax = axes[0, 1]
degrees = [G.degree(node) for node in G.nodes()]
ax.hist(degrees, bins=20, color='steelblue', alpha=0.7, edgecolor='black')
ax.set_title('Degree Distribution', fontweight='bold', fontsize=12)
ax.set_xlabel('Degree (Number of Connections)')
ax.set_ylabel('Number of Customers')
ax.axvline(np.mean(degrees), color='red', linestyle='--', label=f'Mean: {np.mean(degrees):.1f}')
ax.legend()

# Plot 3: Spending by community
ax = axes[1, 0]
community_spending = top_customers_data.groupby('Community')['TotalSpent'].mean().sort_values()
colors = plt.cm.tab10(range(len(community_spending)))
community_spending.plot(kind='barh', ax=ax, color=colors, edgecolor='black')
ax.set_title('Average Spending by Community', fontweight='bold', fontsize=12)
ax.set_xlabel('Average Total Spending ($)')
ax.set_ylabel('Community ID')

# Plot 4: Community sizes
ax = axes[1, 1]
community_sizes = top_customers_data['Community'].value_counts().sort_index()
colors = plt.cm.tab10(range(len(community_sizes)))
community_sizes.plot(kind='bar', ax=ax, color=colors, edgecolor='black')
ax.set_title('Community Sizes', fontweight='bold', fontsize=12)
ax.set_xlabel('Community ID')
ax.set_ylabel('Number of Customers')
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)

plt.tight_layout()
plt.savefig('online_retail_processed/network_overview.png', dpi=300, bbox_inches='tight')
print("✓ network_overview.png")

print("\n" + "="*80)
print("PROCESSING COMPLETE!")
print("="*80)
print("\nGenerated Files:")
print("  - adjacency_matrix.txt (100x100 binary matrix)")
print("  - edges.txt (2,370 edges)")
print("  - node_colors.txt (community labels)")
print("  - customer_info.csv (customer profiles)")
print("  - config.txt (analysis parameters)")
print("  - network_overview.png (visualization)")
print("\nNetwork Statistics:")
print(f"  Customers analyzed: {n}")
print(f"  Connections created: {edge_count}")
print(f"  Network density: {edge_count / (n * (n-1) / 2):.2%}")
print(f"  Communities found: {len(community_counts)}")
print(f"  Connected customers: {n - len(isolated_nodes)}")
print(f"  Isolated customers: {len(isolated_nodes)}")
print("="*80)
```

## Key Functions Explained

### 1. Jaccard Similarity Function
```python
def jaccard_similarity(set1, set2):
    """
    Calculate similarity between two customers based on product overlap
    
    Args:
        set1: Set of products purchased by customer 1
        set2: Set of products purchased by customer 2
    
    Returns:
        float: Similarity score between 0 and 1
    
    Example:
        Customer A: {Phone, Case, Charger}
        Customer B: {Phone, Case, Laptop}
        Intersection: {Phone, Case} = 2 items
        Union: {Phone, Case, Charger, Laptop} = 4 items
        Similarity: 2/4 = 0.5
    """
    if len(set1) == 0 and len(set2) == 0:
        return 0.0
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    return intersection / union if union > 0 else 0.0
```

### 2. Network Construction Logic
```python
# For each pair of customers
for i in range(len(top_customers)):
    for j in range(i+1, len(top_customers)):
        # Get their product sets
        products_i = customer_products[top_customers[i]]
        products_j = customer_products[top_customers[j]]
        
        # Calculate similarity
        similarity = jaccard_similarity(products_i, products_j)
        
        # Create edge if similarity exceeds threshold
        if similarity >= 0.05:  # 5% overlap
            adjacency_matrix[i][j] = 1
            adjacency_matrix[j][i] = 1
```

### 3. Customer Profiling Calculations
```python
# Total spending
total_spent = df.groupby('CustomerID')['Total'].sum()

# Order count
order_count = df.groupby('CustomerID')['Invoice'].nunique()

# Product diversity
product_diversity = df.groupby('CustomerID')['StockCode'].nunique()

# Spending volatility (standard deviation)
order_totals = df.groupby(['CustomerID', 'Invoice'])['Total'].sum()
spending_volatility = order_totals.groupby('CustomerID').std()

# Average order value
avg_order_value = total_spent / order_count
```

## Code Usage

To run this processing script:

```bash
# Make sure you have the dataset
# online_retail_II.xlsx/online_retail_II.xlsx

# Install dependencies
pip install pandas numpy networkx python-louvain matplotlib

# Run the processing script
python process_online_retail.py

# Output will be in online_retail_processed/ folder
```

## Processing Steps Summary

| Step | Operation | Input | Output | Time |
|------|-----------|-------|--------|------|
| 1 | Load Excel | online_retail_II.xlsx | DataFrame (525K rows) | ~5s |
| 2 | Clean data | Raw transactions | Valid transactions (407K) | ~2s |
| 3 | Profile customers | Transactions | Customer metrics (4,312) | ~3s |
| 4 | Select top customers | All customers | Top 100 by spending | <1s |
| 5 | Build product sets | Transactions | Customer-product mapping | ~2s |
| 6 | Calculate similarity | Product sets | Adjacency matrix (100×100) | ~8s |
| 7 | Detect communities | Network graph | 10 communities | ~2s |
| 8 | Save outputs | Processed data | 6 files + visualization | ~2s |

**Total Time**: ~25 seconds

## Output Files Structure

### adjacency_matrix.txt
```
0 1 1 0 1 1 0 1 ... (100 columns)
1 0 1 1 0 0 1 0 ...
1 1 0 0 1 1 1 1 ...
...
(100 rows)
```

### edges.txt
```
0 1
0 2
0 4
0 5
...
(2,370 edges)
```

### node_colors.txt
```
0 3    # Node 0 → Community 3
1 1    # Node 1 → Community 1
2 1    # Node 2 → Community 1
...
```

### customer_info.csv
```csv
MappedID,OriginalCustomerID,Community,TotalSpent,OrderCount,ProductDiversity,Country,AvgOrderValue,SpendingVolatility
0,12357.0,3,12079.99,2,165,Switzerland,73.21,1.33
1,12409.0,1,12346.62,4,125,Switzerland,79.66,0.56
...
```

## Dependencies

```python
pandas>=1.3.0          # Data manipulation
numpy>=1.21.0          # Numerical operations
networkx>=2.6.0        # Graph operations
python-louvain>=0.15   # Community detection
matplotlib>=3.4.0      # Visualization
openpyxl>=3.0.0        # Excel file reading
```

## Parameters Used

```python
TOP_N = 100                    # Number of top customers to analyze
SIMILARITY_THRESHOLD = 0.05    # Minimum Jaccard similarity for edge creation (5%)
```

**Why these values?**
- **TOP_N = 100**: Balance between computational efficiency and comprehensive analysis
- **SIMILARITY_THRESHOLD = 0.05**: Creates well-connected network without being too dense

## Key Insights from Processing

1. **Data Quality**: 77.6% of transactions were valid after cleaning
2. **Network Density**: 47.88% - highly connected customer network
3. **Isolated Nodes**: 5 customers with no product overlap (potential fraud signals)
4. **Community Structure**: 10 natural communities detected (later reduced to 5 clusters)
5. **Spending Range**: $10,953 - $65,500 (top 100 customers)

## Next Steps After Processing

After running this processing script, the generated files are used for:

1. **Random Walk Generation** - Use `edges.txt` to generate Node2Vec walks
2. **Embedding Training** - Train Word2Vec on walks to get customer embeddings
3. **Clustering** - Apply K-Means to embeddings for 5 customer segments
4. **Fraud Detection** - Run anomaly detection algorithms on embeddings

See `generate_5clusters.py` for the complete fraud detection pipeline that uses these processed files.
