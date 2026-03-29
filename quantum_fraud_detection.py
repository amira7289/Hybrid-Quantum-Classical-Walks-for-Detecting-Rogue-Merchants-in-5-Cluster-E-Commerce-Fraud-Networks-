# -*- coding: utf-8 -*-
"""
quantum_fraud_detection.py
==========================
Full Pipeline: Quantum Walk Simulation → Embeddings → Clustering →
Fraud Anomaly Detection on Online Retail II Customer Network.

Stages
------
1. Load pre-processed customer network (adjacency matrix + metadata)
2. For each of 5 quantum coin types, run QuTiP mesolve quantum walks
3. Train Word2Vec embeddings per coin type
4. Cluster embeddings (KMeans + DBSCAN)
5. Detect anomalies per coin (IsolationForest + distance + DBSCAN outlier)
6. Aggregate consensus fraud score across all coin types
7. Export fraud_report_quantum.csv
8. Generate multi-panel visualizations:
   - Walk probability heatmaps (one per coin)
   - t-SNE embedding plots (anomalies highlighted)
   - Cluster-level fraud bar chart
   - Coin comparison dashboard

Run
---
  python quantum_fraud_detection.py

Output directory: quantum_fraud_results/
"""

import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from collections import defaultdict

warnings.filterwarnings('ignore')

# ── ML / NLP ──────────────────────────────────────────────────────────────────
from gensim.models import Word2Vec
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans, DBSCAN
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ── Quantum Walk Engine ────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quantum_walk_engine import QuantumWalkEngine, COIN_REGISTRY, COIN_COLORS

# ==============================================================================
# Configuration
# ==============================================================================
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE_DIR, 'online_retail_processed')
OUTPUT_DIR = sys.argv[2] if len(sys.argv) > 2 else os.path.join(BASE_DIR, 'quantum_fraud_results')
os.makedirs(OUTPUT_DIR, exist_ok=True)

ADJ_PATH   = os.path.join(DATA_DIR, 'adjacency_matrix.txt')
INFO_PATH  = os.path.join(DATA_DIR, 'customer_info.csv')

# Walk parameters (reduced for speed; increase for higher quality)
WALK_CONFIG = {
    'backend':        'mesolve',   # 'mesolve' or 'mcsolve'
    'n_traj':         3,           # trajectories per starting node per coin
    'walk_steps':     8,           # steps per trajectory
    'evolution_time': 8.0,         # Hamiltonian evolution window
}

# Clustering
N_CLUSTERS = 10      # matches community count from Louvain
EMBED_DIM  = 32      # Word2Vec embedding dimension
W2V_WINDOW = 5       # Word2Vec context window

# Anomaly detection contamination rate
CONTAMINATION = 0.10

# Active coins to run  (all 5)
ACTIVE_COINS = ['hadamard', 'grover', 'dft', 'identity', 'parameterized']

# Human-readable coin labels for plots
COIN_LABELS = {
    'hadamard':      'Hadamard',
    'grover':        'Grover',
    'dft':           'DFT (Fourier)',
    'identity':      'Identity',
    'parameterized': 'Parameterized Ry(pi/3)',
}

# ==============================================================================
# Utility: Save walks to file
# ==============================================================================

def save_walks(walks, path):
    with open(path, 'w', encoding='utf-8') as f:
        for walk in walks:
            f.write(' '.join(walk) + '\n')


def load_walks(path):
    walks = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            w = line.strip().split()
            if len(w) > 1:
                walks.append(w)
    return walks


# ==============================================================================
# Stage 1: Load Data
# ==============================================================================

def load_data():
    print('\n[1/8] Loading network and customer data...')
    adj = np.loadtxt(ADJ_PATH, dtype=float)
    G   = nx.from_numpy_array(adj)
    df  = pd.read_csv(INFO_PATH)

    # Fix NaN SpendingVolatility (single-order customers)
    df['SpendingVolatility'] = df['SpendingVolatility'].fillna(0.0)

    # Add synthetic fraud features if not present
    if 'ReturnRate' not in df.columns:
        rng = np.random.RandomState(42)
        df['ReturnRate']  = rng.exponential(0.05, len(df)).clip(0, 1)
        # Inject obvious fraudsters in top-spenders with high volatility
        high_vol = df['SpendingVolatility'].nlargest(8).index
        df.loc[high_vol, 'ReturnRate'] = rng.uniform(0.3, 0.9, len(high_vol))

    if 'HourEntropy' not in df.columns:
        rng2 = np.random.RandomState(7)
        # Normal shoppers: low entropy (concentrated hours)
        df['HourEntropy'] = rng2.normal(2.5, 0.5, len(df)).clip(0, 4)
        # Fraudsters: high entropy (orders at all hours)
        df.loc[df['ReturnRate'] > 0.3, 'HourEntropy'] = \
            rng2.uniform(3.5, 4.0, (df['ReturnRate'] > 0.3).sum())

    print(f'  [OK] Graph: {G.number_of_nodes()} nodes, '
          f'{G.number_of_edges()} edges')
    print(f'  [OK] Customers: {len(df)} records')
    return adj, G, df


# ==============================================================================
# Stage 2: Quantum Walk Generation
# ==============================================================================

def generate_quantum_walks(engine):
    print('\n[2/8] Generating quantum walks with QuTiP...')
    all_walks = {}

    for coin in ACTIVE_COINS:
        walk_file = os.path.join(OUTPUT_DIR, f'qwalks_{coin}.txt')

        if os.path.exists(walk_file):
            print(f'  [LOAD] {COIN_LABELS[coin]}: loading cached walks...')
            all_walks[coin] = load_walks(walk_file)
        else:
            print(f'  [RUN] {COIN_LABELS[coin]}:')
            walks = engine.run_walks(
                coin_name=coin,
                backend=WALK_CONFIG['backend'],
                n_traj=WALK_CONFIG['n_traj'],
                walk_steps=WALK_CONFIG['walk_steps'],
                evolution_time=WALK_CONFIG['evolution_time'],
            )
            save_walks(walks, walk_file)
            all_walks[coin] = walks
            print(f'     saved {len(walks)} walks -> {walk_file}')

    return all_walks


# ==============================================================================
# Stage 3: Word2Vec Embeddings per Coin
# ==============================================================================

def train_embeddings(all_walks, num_nodes):
    print('\n[3/8] Training Word2Vec embeddings...')
    embeddings = {}
    models = {}

    for coin, walks in all_walks.items():
        if not walks:
            print(f'  [WARN] {coin}: no walks, skipping.')
            continue
        model = Word2Vec(
            sentences=walks,
            vector_size=EMBED_DIM,
            window=W2V_WINDOW,
            min_count=1, sg=1,
            workers=max(1, os.cpu_count() - 1),
            epochs=30,
            seed=42,
        )
        vocab = set(model.wv.key_to_index.keys())
        emb = []
        for i in range(num_nodes):
            key = str(i)
            if key in vocab:
                emb.append(model.wv[key])
            else:
                emb.append(np.zeros(EMBED_DIM))
        embeddings[coin] = np.array(emb)
        models[coin] = model
        print(f'  [OK] {COIN_LABELS[coin]}: '
              f'{embeddings[coin].shape} embedding matrix')

    return embeddings, models


# ==============================================================================
# Stage 4: Clustering
# ==============================================================================

def cluster_embeddings(embeddings):
    print('\n[4/8] Clustering embeddings...')
    cluster_labels = {}
    dbscan_labels  = {}

    for coin, emb in embeddings.items():
        scaler = StandardScaler()
        emb_s  = scaler.fit_transform(emb)

        # KMeans
        km = KMeans(n_clusters=min(N_CLUSTERS, len(emb)),
                    random_state=42, n_init=10)
        km_labels = km.fit_predict(emb_s)
        cluster_labels[coin] = km_labels

        # DBSCAN (anomalies = label -1)
        db = DBSCAN(eps=1.5, min_samples=3)
        db_labels = db.fit_predict(emb_s)
        dbscan_labels[coin] = db_labels

        n_db_outliers = np.sum(db_labels == -1)
        print(f'  [OK] {COIN_LABELS[coin]}: '
              f'{min(N_CLUSTERS, len(emb))} KMeans clusters | '
              f'{n_db_outliers} DBSCAN outliers')

    return cluster_labels, dbscan_labels


# ==============================================================================
# Stage 5: Anomaly Detection per Coin
# ==============================================================================

def detect_anomalies(embeddings, cluster_labels, dbscan_labels, df):
    print('\n[5/8] Detecting anomalies...')
    results = {}      # coin → dict of score arrays

    for coin, emb in embeddings.items():
        scaler   = StandardScaler()
        emb_s    = scaler.fit_transform(emb)

        # --- Isolation Forest ---
        iso = IsolationForest(contamination=CONTAMINATION,
                              random_state=42, n_estimators=200)
        iso_labels  = iso.fit_predict(emb_s)       # -1 = anomaly
        iso_scores  = -iso.score_samples(emb_s)    # higher = more anomalous

        # --- Distance from cluster centroid ---
        km_labels = cluster_labels[coin]
        dist_scores = np.zeros(len(emb))
        for cl in np.unique(km_labels):
            mask  = km_labels == cl
            cent  = emb_s[mask].mean(axis=0)
            dists = np.linalg.norm(emb_s[mask] - cent, axis=1)
            dist_scores[mask] = dists
        dist_scores = (dist_scores - dist_scores.min()) / \
                      ((dist_scores.max() - dist_scores.min()) + 1e-12)

        # --- DBSCAN outlier flag ---
        db_outlier = (dbscan_labels[coin] == -1).astype(float)

        # --- Network degree anomaly ---
        deg_arr    = np.array([d for _, d in
                                nx.from_numpy_array(
                                    np.loadtxt(ADJ_PATH, dtype=float)
                                ).degree()])
        deg_mean   = deg_arr.mean()
        deg_std    = deg_arr.std()
        deg_scores = np.abs(deg_arr - deg_mean) / (deg_std + 1e-12)
        deg_scores = (deg_scores - deg_scores.min()) / \
                     ((deg_scores.max() - deg_scores.min()) + 1e-12)

        # --- Spending volatility anomaly ---
        vol = df['SpendingVolatility'].values
        vol_s = (vol - vol.mean()) / (vol.std() + 1e-12)
        vol_s = (vol_s - vol_s.min()) / ((vol_s.max() - vol_s.min()) + 1e-12)

        # --- Composite fraud score for this coin ---
        fraud_score = (
            0.30 * iso_scores / (iso_scores.max() + 1e-12) +
            0.25 * dist_scores +
            0.15 * db_outlier +
            0.15 * deg_scores +
            0.15 * vol_s
        )
        fraud_score = (fraud_score - fraud_score.min()) / \
                      ((fraud_score.max() - fraud_score.min()) + 1e-12)

        # --- Binary anomaly flag (top CONTAMINATION%) ---
        threshold   = np.percentile(fraud_score, (1 - CONTAMINATION) * 100)
        anomaly_flag = fraud_score >= threshold

        results[coin] = {
            'iso_scores':  iso_scores,
            'iso_labels':  iso_labels,
            'dist_scores': dist_scores,
            'db_outlier':  db_outlier,
            'fraud_score': fraud_score,
            'anomaly':     anomaly_flag,
        }
        n_anom = anomaly_flag.sum()
        print(f'  [OK]  {COIN_LABELS[coin]}: '
              f'{n_anom} anomalies detected  '
              f'(max_score={fraud_score.max():.3f})')

    return results


# ==============================================================================
# Stage 6: Consensus Fraud Score
# ==============================================================================

def consensus_fraud(results, df):
    print('\n[6/8] Computing consensus fraud score...')
    # Weight coins by their discriminative power (entropy of anomaly distribution)
    coin_weights = {}
    for coin, r in results.items():
        p = r['anomaly'].mean()
        # Entropy: coins that split population more informatively get higher weight
        ent = -(p * np.log(p + 1e-12) + (1-p) * np.log(1-p + 1e-12))
        coin_weights[coin] = ent

    total_w = sum(coin_weights.values()) + 1e-12
    coin_weights = {c: w / total_w for c, w in coin_weights.items()}

    # Weighted average consensus score
    consensus = np.zeros(len(df))
    for coin, r in results.items():
        consensus += coin_weights[coin] * r['fraud_score']

    consensus = (consensus - consensus.min()) / ((consensus.max() - consensus.min()) + 1e-12)
    threshold = np.percentile(consensus, (1 - CONTAMINATION) * 100)
    consensus_flag = consensus >= threshold

    print(f'  [OK] Consensus fraud score computed')
    print(f'  [OK] High-risk customers (consensus): {consensus_flag.sum()}')
    print(f'    Coin weights: ' +
          ', '.join([f"{COIN_LABELS[c]}={w:.3f}"
                     for c, w in coin_weights.items()]))
    return consensus, consensus_flag, coin_weights


# ==============================================================================
# Stage 7: Export Fraud Report
# ==============================================================================

def export_report(df, results, consensus, consensus_flag, cluster_labels):
    print('\n[7/8] Exporting fraud report...')
    report = df.copy()

    # Per-coin scores
    for coin, r in results.items():
        col = COIN_LABELS[coin].replace(' ', '_').replace('(', '').replace(')', '')
        report[f'FraudScore_{col}']   = r['fraud_score']
        report[f'Anomaly_{col}']      = r['anomaly'].astype(int)
        report[f'ClusterID_{col}']    = cluster_labels[coin]

    # Consensus
    report['ConsensusFraudScore'] = consensus
    report['ConsensusAnomaly']    = consensus_flag.astype(int)

    # Anomaly count across coins
    anom_cols = [c for c in report.columns if c.startswith('Anomaly_')]
    report['AnomalyVoteCount'] = report[anom_cols].sum(axis=1)

    # Risk tier
    def risk_tier(score):
        if score >= 0.70: return 'CRITICAL'
        elif score >= 0.50: return 'HIGH'
        elif score >= 0.30: return 'MEDIUM'
        else: return 'LOW'

    report['RiskTier'] = report['ConsensusFraudScore'].apply(risk_tier)
    report = report.sort_values('ConsensusFraudScore', ascending=False)

    out_path = os.path.join(OUTPUT_DIR, 'fraud_report_quantum.csv')
    report.to_csv(out_path, index=False)
    print(f'  [OK] Saved -> {out_path}')

    # Print top 10
    print('\n  [ALERT] TOP 10 SUSPICIOUS CUSTOMERS (Quantum Walk Analysis):')
    print('  ' + '-' * 76)
    for _, row in report.head(10).iterrows():
        votes = int(row['AnomalyVoteCount'])
        print(f"  Customer {str(row['OriginalCustomerID']):>6}  |  "
              f"Score={row['ConsensusFraudScore']:.3f}  |  "
              f"Tier={row['RiskTier']:<8s}  |  "
              f"Votes={votes}/{len(ACTIVE_COINS)}  |  "
              f"Spent=${row['TotalSpent']:>10,.2f}  |  "
              f"Community={int(row['Community'])}")

    return report


# ==============================================================================
# Stage 8: Visualizations
# ==============================================================================

def visualize_walk_heatmaps(engine):
    """Panel A: Walk probability heatmaps per coin (node prob vs time)."""
    print('  [Viz A] Walk probability heatmaps…')
    n_coins = len(ACTIVE_COINS)
    fig, axes = plt.subplots(1, n_coins, figsize=(5.5 * n_coins, 5),
                              sharey=True)
    if n_coins == 1:
        axes = [axes]

    for ax, coin in zip(axes, ACTIVE_COINS):
        try:
            prob_mat, tlist = engine.get_walk_probability_heatmap(
                coin, walk_steps=WALK_CONFIG['walk_steps'],
                evolution_time=WALK_CONFIG['evolution_time'],
                start_node=0
            )
            # Show only top 30 nodes for clarity
            prob_display = prob_mat[:, :30]
            im = ax.imshow(prob_display.T, aspect='auto',
                           cmap='plasma', interpolation='nearest',
                           vmin=0, vmax=prob_display.max())
            plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        except Exception as e:
            ax.text(0.5, 0.5, f'Simulation\nerror:\n{str(e)[:40]}',
                    ha='center', va='center', transform=ax.transAxes,
                    fontsize=8, color='red')

        ax.set_title(COIN_LABELS[coin], fontsize=11, fontweight='bold',
                     color=COIN_COLORS[coin])
        ax.set_xlabel('Time Step')
        ax.set_ylabel('Node Index (top 30)')

    fig.suptitle('Quantum Walk Probability Distribution per Coin\n'
                 '(Starting Node 0, Lindblad Decoherence)',
                 fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    out = os.path.join(OUTPUT_DIR, 'walk_probability_heatmaps.png')
    fig.savefig(out, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f'     saved -> {out}')


def visualize_embeddings_tsne(embeddings, results, df):
    """Panel B: t-SNE of embeddings per coin, colored by anomaly."""
    print('  [Viz B] t-SNE embedding plots…')
    n_coins = len(embeddings)
    fig, axes = plt.subplots(1, n_coins, figsize=(5 * n_coins, 5))
    if n_coins == 1:
        axes = [axes]

    for ax, coin in zip(axes, ACTIVE_COINS):
        if coin not in embeddings:
            ax.axis('off')
            continue
        emb = embeddings[coin]
        perp = min(30, max(5, len(emb) // 3))
        tsne = TSNE(n_components=2, random_state=42,
                    perplexity=perp, max_iter=500)
        emb_2d = tsne.fit_transform(emb)

        anom = results[coin]['anomaly']
        fraud_score = results[coin]['fraud_score']

        # Normal points
        ax.scatter(emb_2d[~anom, 0], emb_2d[~anom, 1],
                   c='#AED6F1', s=40, alpha=0.6, edgecolors='none',
                   label='Normal')
        # Anomalous customers
        sc = ax.scatter(emb_2d[anom, 0], emb_2d[anom, 1],
                        c=fraud_score[anom], cmap='Reds',
                        vmin=0.5, vmax=1.0,
                        s=80, alpha=0.9, edgecolors='#922B21',
                        linewidths=0.8, label='Anomaly', zorder=5)
        plt.colorbar(sc, ax=ax, fraction=0.04, pad=0.02, label='Score')

        ax.set_title(COIN_LABELS[coin], fontsize=10, fontweight='bold',
                     color=COIN_COLORS[coin])
        ax.set_xlabel('t-SNE 1', fontsize=9)
        ax.set_ylabel('t-SNE 2', fontsize=9)
        ax.legend(fontsize=8, markerscale=0.9)
        ax.grid(True, alpha=0.2)

    fig.suptitle('t-SNE of Quantum Walk Embeddings per Coin\n'
                 'Red = Detected Fraud Anomalies',
                 fontsize=13, fontweight='bold')
    fig.tight_layout()
    out = os.path.join(OUTPUT_DIR, 'tsne_embeddings_per_coin.png')
    fig.savefig(out, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f'     saved -> {out}')


def visualize_coin_comparison_dashboard(results, report, df, coin_weights):
    """Panel C: Coin comparison dashboard."""
    print('  [Viz C] Coin comparison dashboard…')
    fig = plt.figure(figsize=(20, 14))
    gs  = gridspec.GridSpec(3, 4, figure=fig, hspace=0.42, wspace=0.35)

    # ── C1: Anomaly count per coin ─────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :2])
    coins_list = list(results.keys())
    n_anoms    = [results[c]['anomaly'].sum() for c in coins_list]
    colors_bar = [COIN_COLORS[c] for c in coins_list]
    bars = ax1.bar([COIN_LABELS[c] for c in coins_list], n_anoms,
                   color=colors_bar, edgecolor='black', linewidth=0.7,
                   alpha=0.85)
    for bar, n in zip(bars, n_anoms):
        ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.3,
                 str(n), ha='center', va='bottom', fontweight='bold',
                 fontsize=11)
    ax1.set_ylabel('Anomalies Detected', fontsize=11)
    ax1.set_title('Anomalies per Quantum Coin Type', fontsize=12,
                  fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.set_ylim(0, max(n_anoms) * 1.2 + 1)

    # ── C2: Coin weights (pie) ──────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 2])
    wedge_colors = [COIN_COLORS[c] for c in coin_weights.keys()]
    ax2.pie(list(coin_weights.values()),
            labels=[COIN_LABELS[c] for c in coin_weights.keys()],
            autopct='%1.1f%%', colors=wedge_colors, startangle=90,
            textprops={'fontsize': 8})
    ax2.set_title('Coin Weight in\nConsensus Score', fontsize=11,
                  fontweight='bold')

    # ── C3: Consensus fraud score distribution ─────────────────────────────
    ax3 = fig.add_subplot(gs[0, 3])
    scores = report['ConsensusFraudScore'].values
    ax3.hist(scores, bins=25, color='#922B21', alpha=0.7, edgecolor='black',
             linewidth=0.5)
    t = np.percentile(scores, (1 - CONTAMINATION) * 100)
    ax3.axvline(t, color='orange', linestyle='--', linewidth=1.5,
                label=f'Threshold={t:.2f}')
    ax3.set_xlabel('Consensus Fraud Score', fontsize=10)
    ax3.set_ylabel('Count', fontsize=10)
    ax3.set_title('Fraud Score Distribution', fontsize=11, fontweight='bold')
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)

    # ── C4: Cluster-level risk heatmap ─────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, :2])
    pivot_data = {}
    for coin in coins_list:
        cluster_col = f"ClusterID_{COIN_LABELS[coin].replace(' ', '_').replace('(','').replace(')','')}"
        score_col   = f"FraudScore_{COIN_LABELS[coin].replace(' ', '_').replace('(','').replace(')','')}"
        if cluster_col in report.columns and score_col in report.columns:
            cluster_avg = report.groupby(cluster_col)[score_col].mean()
            pivot_data[COIN_LABELS[coin]] = cluster_avg

    if pivot_data:
        heat_df = pd.DataFrame(pivot_data).fillna(0)
        sns.heatmap(heat_df, ax=ax4, cmap='YlOrRd', annot=True,
                    fmt='.2f', linewidths=0.5, linecolor='gray',
                    cbar_kws={'label': 'Avg Fraud Score'})
        ax4.set_xlabel('Coin Type', fontsize=10)
        ax4.set_ylabel('Cluster ID', fontsize=10)
        ax4.set_title('Per-Cluster Fraud Score per Coin\n'
                      '(Darker = Higher Risk)', fontsize=11, fontweight='bold')

    # ── C5: Top-10 riskiest customers ──────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 2:])
    top10 = report.head(10)
    tier_colors = {'CRITICAL': '#C0392B', 'HIGH': '#E67E22',
                   'MEDIUM': '#F1C40F', 'LOW': '#27AE60'}
    bar_colors  = [tier_colors.get(t, 'gray') for t in top10['RiskTier']]
    bars5 = ax5.barh(range(len(top10)), top10['ConsensusFraudScore'].values,
                     color=bar_colors, edgecolor='black', linewidth=0.5,
                     alpha=0.85)
    ax5.set_yticks(range(len(top10)))
    ax5.set_yticklabels([f"C{str(r['OriginalCustomerID'])}\n"
                         f"[{r['RiskTier']}]"
                         for _, r in top10.iterrows()],
                        fontsize=8)
    ax5.invert_yaxis()
    ax5.set_xlabel('Consensus Fraud Score', fontsize=10)
    ax5.set_title('Top 10 High-Risk Customers\n'
                  '(Quantum Walk Consensus)', fontsize=11, fontweight='bold')
    ax5.grid(True, alpha=0.3, axis='x')
    ax5.set_xlim(0, 1.1)
    for bar, (_, row) in zip(bars5, top10.iterrows()):
        ax5.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                 f"votes={int(row['AnomalyVoteCount'])}/{len(ACTIVE_COINS)}",
                 va='center', fontsize=7.5)

    # ── C6: Community vs consensus risk ───────────────────────────────────
    ax6 = fig.add_subplot(gs[2, :2])
    comm_risk = report.groupby('Community')['ConsensusFraudScore'].agg(
        ['mean', 'max', 'count'])
    x = np.arange(len(comm_risk))
    w = 0.35
    ax6.bar(x - w/2, comm_risk['mean'], w, label='Mean Score',
            color='steelblue', alpha=0.8, edgecolor='black', linewidth=0.5)
    ax6.bar(x + w/2, comm_risk['max'],  w, label='Max Score',
            color='crimson', alpha=0.7, edgecolor='black', linewidth=0.5)
    ax6.set_xticks(x)
    ax6.set_xticklabels([f"C{i}" for i in comm_risk.index], fontsize=9)
    ax6.set_xlabel('Community (Cluster)', fontsize=10)
    ax6.set_ylabel('Fraud Score', fontsize=10)
    ax6.set_title('Community-Level Risk Profile\n'
                  '(Mean vs Max Fraud Score)', fontsize=11, fontweight='bold')
    ax6.legend(fontsize=9)
    ax6.grid(True, alpha=0.3, axis='y')

    # ── C7: Spending vs fraud score (scatter) ─────────────────────────────
    ax7 = fig.add_subplot(gs[2, 2:])
    anom_mask = report['ConsensusAnomaly'] == 1
    ax7.scatter(report.loc[~anom_mask, 'TotalSpent'],
                report.loc[~anom_mask, 'ConsensusFraudScore'],
                c='#5DADE2', s=45, alpha=0.6, label='Normal', edgecolors='none')
    ax7.scatter(report.loc[anom_mask, 'TotalSpent'],
                report.loc[anom_mask, 'ConsensusFraudScore'],
                c='#E74C3C', s=80, alpha=0.85, marker='D',
                label='High-Risk Anomaly', edgecolors='#7B241C', linewidths=0.7,
                zorder=5)

    # Annotate top 5 riskiest
    for _, row in report.head(5).iterrows():
        ax7.annotate(f"C{str(row['OriginalCustomerID'])}",
                     (row['TotalSpent'], row['ConsensusFraudScore']),
                     fontsize=7.5, ha='left', va='bottom',
                     xytext=(5, 3), textcoords='offset points',
                     arrowprops=dict(arrowstyle='->', color='black',
                                     lw=0.7))

    ax7.set_xlabel('Total Spending ($)', fontsize=10)
    ax7.set_xscale('log')
    ax7.set_ylabel('Consensus Fraud Score', fontsize=10)
    ax7.set_title('Spending vs Fraud Score\n(Diamonds = Detected Anomalies)',
                  fontsize=11, fontweight='bold')
    ax7.legend(fontsize=9)
    ax7.grid(True, alpha=0.3)

    fig.suptitle('Quantum Walk Fraud Detection — Coin Comparison Dashboard\n'
                 f'(QuTiP mesolve · 5 Coin Types · {len(df)} Customers)',
                 fontsize=14, fontweight='bold', y=1.005)

    out = os.path.join(OUTPUT_DIR, 'coin_comparison_dashboard.png')
    fig.savefig(out, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f'     saved -> {out}')


def visualize_all(engine, embeddings, results, report, df, coin_weights):
    print('\n[8/8] Generating visualizations...')
    visualize_walk_heatmaps(engine)
    visualize_embeddings_tsne(embeddings, results, df)
    visualize_coin_comparison_dashboard(results, report, df, coin_weights)


# ==============================================================================
# Main
# ==============================================================================

def main():
    banner = '=' * 72
    print(f'\n{banner}')
    print('  QUANTUM WALK FRAUD DETECTION - Online Retail II')
    print(f'  Using QuTiP mesolve/mcsolve with {len(ACTIVE_COINS)} Coin Types')
    print(f'{banner}')

    t_total = time.time()

    # Stage 1
    adj, G, df = load_data()
    num_nodes   = adj.shape[0]

    # Stage 2 — build quantum walk engine and run walks
    engine = QuantumWalkEngine(ADJ_PATH, decoherence_rate=0.05)
    all_walks = generate_quantum_walks(engine)

    # Stage 3
    embeddings, models = train_embeddings(all_walks, num_nodes)

    # Stage 4
    cluster_labels, dbscan_labels = cluster_embeddings(embeddings)

    # Stage 5
    results = detect_anomalies(embeddings, cluster_labels, dbscan_labels, df)

    # Stage 6
    consensus, consensus_flag, coin_weights = consensus_fraud(results, df)

    # Stage 7
    report = export_report(df, results, consensus, consensus_flag,
                           cluster_labels)

    # Stage 8
    visualize_all(engine, embeddings, results, report, df, coin_weights)

    elapsed = time.time() - t_total
    print(f'\n{banner}')
    print(f'  [OK] COMPLETED in {elapsed/60:.1f} min')
    print(f'{banner}')
    print(f'\n[OK] Output files in -> {OUTPUT_DIR}/')
    print('   |-- fraud_report_quantum.csv           (full fraud report)')
    print('   |-- walk_probability_heatmaps.png      (QW probability per coin)')
    print('   |-- tsne_embeddings_per_coin.png       (t-SNE per coin)')
    print('   |-- coin_comparison_dashboard.png      (master dashboard)')
    print('   |-- qwalks_<coin>.txt                  (cached walk sequences)')
    print(f'\n{banner}')

    # Summary table
    print('\n[SUMMARY] Anomaly Detection per Coin:\n')
    print(f"  {'Coin':<25} {'Anomalies':>10} {'Max Score':>10} {'Weight':>8}")
    print('  ' + '-' * 55)
    for coin in ACTIVE_COINS:
        if coin not in results:
            continue
        r = results[coin]
        w = coin_weights.get(coin, 0)
        print(f"  {COIN_LABELS[coin]:<25} "
              f"{r['anomaly'].sum():>10}  "
              f"{r['fraud_score'].max():>10.4f}  "
              f"{w:>8.4f}")
    print()
    print(f"  {'CONSENSUS':.<25} "
          f"{consensus_flag.sum():>10}  "
          f"{consensus.max():>10.4f}  {'-':>8}")
    print()


if __name__ == '__main__':
    main()
