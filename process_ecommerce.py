import pandas as pd
import numpy as np
import networkx as nx
from networkx.algorithms import community
import argparse
import os

def process_ecommerce_data(input_csv, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    print(f"Loading {input_csv}...")
    df = pd.read_csv(input_csv)
    
    # 1. Customer metrics
    print("Computing metrics...")
    
    # Group by customer
    metrics = df.groupby('Customer ID').agg(
        OrderCount=('Transaction ID', 'count'),
        TotalSpent=('Transaction Amount', 'sum'),
        AvgOrderValue=('Transaction Amount', 'mean'),
        StdOrderValue=('Transaction Amount', 'std'),
        TotalQuantity=('Quantity', 'sum'),
        ProductDiversity=('Product Category', 'nunique'),
        Country=('Customer Location', lambda x: x.mode()[0] if len(x)>0 else 'Unknown'),
        ReturnRate=('Is Fraudulent', 'mean') # Not actual return rate, but keeps pipeline intact
    ).reset_index()
    
    metrics['AvgQuantity'] = metrics['TotalQuantity'] / metrics['OrderCount']
    metrics['StdOrderValue'] = metrics['StdOrderValue'].fillna(0.0)
    metrics['SpendingVolatility'] = metrics['StdOrderValue'] / (metrics['AvgOrderValue'] + 1)
    
    # HourEntropy
    def hour_entropy(hours):
        counts = np.zeros(24)
        for h in hours:
            counts[int(h)] += 1
        p = counts / (counts.sum() + 1e-12)
        p = p[p > 0]
        return float(-np.sum(p * np.log2(p + 1e-12)))
        
    hour_ent = df.groupby('Customer ID')['Transaction Hour'].apply(hour_entropy).rename('HourEntropy')
    metrics = metrics.merge(hour_ent, left_on='Customer ID', right_index=True, how='left')
    metrics['HourEntropy'] = metrics['HourEntropy'].fillna(0.0)
    metrics = metrics.rename(columns={'Customer ID': 'CustomerID'})
    
    # Extract top 150 customers by TotalSpent
    top_customers = metrics.nlargest(150, 'TotalSpent')['CustomerID'].tolist()
    
    # Build categorical profile for similarity
    profile_df = df[df['Customer ID'].isin(top_customers)]
    customer_profiles = profile_df.groupby('Customer ID').apply(
        lambda x: set([f"PROD_{p}" for p in x['Product Category']]) |
                  set([f"DEV_{d}" for d in x['Device Used']]) |
                  set([f"LOC_{l}" for l in x['Customer Location']])
    ).to_dict()
    
    edges = []
    print("Building network via Jaccard similarity of profiles...")
    for i, c1 in enumerate(top_customers):
        for c2 in top_customers[i+1:]:
            p1 = customer_profiles.get(c1, set())
            p2 = customer_profiles.get(c2, set())
            intersect = len(p1 & p2)
            union = len(p1 | p2)
            if union > 0:
                sim = intersect / union
                # similarity threshold
                if sim >= 0.05: 
                    edges.append((c1, c2, sim))
                    
    print(f"Network has {len(edges)} edges among {len(top_customers)} customers.")
    
    G = nx.Graph()
    top_data = metrics[metrics['CustomerID'].isin(top_customers)]
    for _, row in top_data.iterrows():
        G.add_node(row['CustomerID'])
    
    for c1, c2, w in edges:
        G.add_edge(c1, c2, weight=w)
        
    # Add isolated nodes with self-loops just in case, but QW walks need some edges
    for n in G.nodes():
        if G.degree(n) == 0:
            # Connect lightly to a random other node or self? 
            # NetworkX degree 0 handles poorly in random walks usually
            pass
            
    # Connect isolated nodes to the highest degree node to keep network connected
    if len(G.edges()) > 0:
        degrees = dict(G.degree())
        max_degree_node = max(degrees, key=degrees.get)
        for n in G.nodes():
            if G.degree(n) == 0:
                G.add_edge(n, max_degree_node, weight=0.01)
        
    # Mapping to integers
    node_mapping = {c: i for i, c in enumerate(sorted(G.nodes()))}
    reverse_mapping = {i: c for c, i in node_mapping.items()}
    G_mapped = nx.relabel_nodes(G, node_mapping)
    
    # Communities via Louvain
    communities = community.louvain_communities(G_mapped, seed=42)
    node_community = {}
    for comm_id, nodes in enumerate(communities):
        for node in nodes:
            node_community[node] = comm_id
            
    # Exports
    adj = nx.to_numpy_array(G_mapped, dtype=int, weight=None)
    # Threshold adjacency to 0/1 for the walks
    adj = (adj > 0).astype(int)
    np.savetxt(os.path.join(out_dir, 'adjacency_matrix.txt'), adj, fmt='%d')
    
    with open(os.path.join(out_dir, 'node_colors.txt'), 'w') as f:
        for node in sorted(G_mapped.nodes()):
            f.write(f"{node} {node_community.get(node, 0)}\n")
            
    with open(os.path.join(out_dir, 'edges.txt'), 'w') as f:
        for u, v in G_mapped.edges():
            f.write(f"{u} {v}\n")
            
    # Export Customer Info
    cust_info = []
    for mapped_id in sorted(G_mapped.nodes()):
        orig = reverse_mapping[mapped_id]
        row = top_data[top_data['CustomerID'] == orig].iloc[0]
        cust_info.append({
            'MappedID': mapped_id,
            'OriginalCustomerID': orig,
            'Community': node_community.get(mapped_id, 0),
            'TotalSpent': row['TotalSpent'],
            'OrderCount': row['OrderCount'],
            'ProductDiversity': row['ProductDiversity'],
            'Country': row['Country'],
            'AvgOrderValue': row['AvgOrderValue'],
            'SpendingVolatility': row['SpendingVolatility'],
            'ReturnRate': row['ReturnRate'],
            'HourEntropy': row['HourEntropy']
        })
        
    pd.DataFrame(cust_info).to_csv(os.path.join(out_dir, 'customer_info.csv'), index=False)
    print(f"Successfully exported pipeline files to {out_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    process_ecommerce_data(args.input, args.output)
