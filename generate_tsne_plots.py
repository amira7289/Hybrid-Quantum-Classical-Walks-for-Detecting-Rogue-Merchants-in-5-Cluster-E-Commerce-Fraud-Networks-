import numpy as np
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from gensim.models import Word2Vec
import os
import node2vec

# Optional QuTiP for full quantum simulation (falls back to NumPy HQCW if unavailable)
try:
    from qutip import mcsolve, Qobj, basis
    from qutip import settings as qutip_settings
    qutip_settings.num_cpus = os.cpu_count()
    _QUTIP_AVAILABLE = True
except ImportError:
    _QUTIP_AVAILABLE = False

# ---------------------------------------------------------------------------
# 1. Classical Random Walk (2nd Order using Node2Vec)
# ---------------------------------------------------------------------------
def generate_2nd_order_crw(nx_G, num_walks, walk_length, p=3.0, q=0.5):
    print("Generating 2nd Order CRW walks...")
    # Initialize Node2Vec graph
    G = node2vec.Graph(nx_G, is_directed=False, p=p, q=q)
    G.preprocess_transition_probs()
    walks = G.simulate_walks(num_walks, walk_length)
    # Convert nodes to string for Word2Vec
    walks_str = [[str(node) for node in walk] for walk in walks]
    return walks_str


# ---------------------------------------------------------------------------
# 2. HQCW using Algorithm 1 (Quantum Jumps) - OPTIMIZED
# ---------------------------------------------------------------------------
# Algorithm 1 mapping (Quantum-Jumps for HQCW):
#   Step 1: t=0, |ψ⟩=|j⟩ (initial node), count=0
#   Step 2: p_kl = α * A_lk * Δt * |⟨l|ψ⟩|²  for all (k,l)
#   Step 3: P = Σ_kl p_kl
#   Step 4: sample r ∈ [0,1]
#   Step 5: if r < P → choose (k,l), set |ψ⟩=|l⟩, store l, count += 1
#   Step 6: else → coherent evolution then normalize
#   Step 7: if count < L_walk go to Step 2
# ---------------------------------------------------------------------------
def run_hqcw_jumps(adj_matrix, alpha, dt, L_walk, num_traj, initial_node):
    N = adj_matrix.shape[0]
    out_degrees = adj_matrix.sum(axis=1)
    # Hamiltonian H and decay term (for Step 6 coherent evolution)
    H = adj_matrix * (1 - alpha)
    decay = alpha * out_degrees * (dt / 2.0)   # Σ_kl A_lk (Δt/2)|k⟩⟨k| contribution

    walks = []

    for _ in range(num_traj):
        # -------- Algorithm 1 Step 1: Initial settings --------
        psi = np.zeros(N, dtype=np.complex128)
        psi[initial_node] = 1.0   # |ψ⟩ = |j⟩ (initial node j)
        walk = [initial_node]
        count = 0

        while count < L_walk:   # -------- Step 7: loop while count < L_walk --------
            psi_sq = np.real(psi.conj() * psi)   # |⟨l|ψ⟩|² for each node l

            # -------- Algorithm 1 Step 2 & 3: p_kl and P --------
            # Jump prob from node k: α * Δt * |ψ_k|² * out_degree(k)  [sum over l gives A_lk terms]
            jump_probs = alpha * dt * psi_sq * out_degrees
            P_total = np.sum(jump_probs)   # P = Σ_kl p_kl

            # -------- Step 4: uniformly sample r ∈ [0, 1] --------
            r = np.random.rand()
            if r < P_total:
                # -------- Step 5: Jump occurs (r < P) --------
                # Choose node k (jump-from) proportional to jump_probs → then n ≡ (k,l) via cumulative Pn
                if P_total > 0:
                    k = np.random.choice(N, p=(jump_probs / P_total))
                else:
                    k = initial_node
                # From k, choose target l uniformly among neighbors (equivalent to Pn ≤ r < P_{n+1})
                neighbors = np.where(adj_matrix[k] > 0)[0]
                if len(neighbors) > 0:
                    l = np.random.choice(neighbors)
                else:
                    l = k
                # State change: |ψ⟩ = |l⟩; store visited site l; count += 1
                psi.fill(0)
                psi[l] = 1.0
                walk.append(l)
                count += 1
            else:
                # -------- Step 6: No jump → coherent evolution --------
                # |ψ⟩ → (1 - iHΔt - decay) |ψ⟩ then normalize (ħ=1)
                psi -= (1j * dt) * H.dot(psi) + decay * psi
                norm = np.linalg.norm(psi)
                if norm > 0:
                    psi /= norm
                else:
                    psi[initial_node] = 1.0

        walks.append(walk)

    return walks

def generate_hqcw(nx_G, adj_matrix, num_walks, walk_length, alpha=0.8, dt=0.01):
    print(f"Generating HQCW walks (alpha={alpha})...")
    N = adj_matrix.shape[0]
    all_walks = []
    
    for node in nx_G.nodes():
        walks = run_hqcw_jumps(adj_matrix, alpha, dt, walk_length, num_walks, int(node))
        all_walks.extend(walks)
        
    walks_str = [[str(node) for node in walk] for walk in all_walks]
    return walks_str


# ---------------------------------------------------------------------------
# 2b. HQCW using QuTiP (full quantum simulation) - when available
# ---------------------------------------------------------------------------
# QuTiP mcsolve implements the same Algorithm 1 (quantum jumps) under the hood:
#   Step 1: state = basis(num_nodes, node)  (|ψ⟩ = |j⟩)
#   Step 2-4: mcsolve samples jump times and which c_op fires via P and r
#   Step 5: col_which[i] = which collapse (k→l) fired → we set |ψ⟩ = |l⟩
#   Step 6: between jumps, coherent evolution with H and c_ops
#   Step 7: evolution_time controls how many jumps (like L_walk over time)
# ---------------------------------------------------------------------------
def _prepare_quantum_operators(adj_matrix, alpha):
    """Build Hamiltonian and collapse operators for quantum jump simulation."""
    num_nodes = adj_matrix.shape[0]
    hamiltonian = Qobj(adj_matrix)
    out_degrees = adj_matrix.sum(axis=1)
    transition_matrix = np.divide(adj_matrix, out_degrees[:, None], where=out_degrees[:, None] > 0)
    transition_matrix = np.nan_to_num(transition_matrix, 0.0)
    collapse_operators = []
    for i in range(num_nodes):
        if out_degrees[i] <= 0:
            continue
        for j in range(num_nodes):
            if adj_matrix[i, j] > 0:
                rate = np.sqrt(transition_matrix[i, j])
                L_ij = rate * basis(num_nodes, j) * basis(num_nodes, i).dag()
                collapse_operators.append(L_ij)
    return hamiltonian, collapse_operators


def _state_after_jump(collapse_op):
    """Return the node index we land in after the given collapse (L = |j><i| -> j)."""
    mat = collapse_op.full()
    for row in range(mat.shape[0]):
        for col in range(mat.shape[1]):
            if np.abs(mat[row, col]) > 1e-12:
                return row
    return 0


def _quantum_jumps_single_node(hamiltonian, collapse_operators, num_nodes, evolution_time, num_traj, alpha, node):
    """Run num_traj Monte Carlo trajectories from `node`; return list of walks (each = list of node indices)."""
    options = {'store_states': False, 'progress_bar': False, 'num_cpus': os.cpu_count()}
    tlist = np.linspace(0, evolution_time, max(2, int(evolution_time * 10)))
    list_walks = []
    for _ in range(num_traj):
        resultmc = mcsolve(
            H=(1 - alpha) * hamiltonian,
            state=basis(num_nodes, node),
            tlist=tlist,
            c_ops=[np.sqrt(alpha) * L for L in collapse_operators],
            ntraj=1,
            options=options,
        )
        # Step 1: walk starts at initial node j
        walk = [node]
        # Step 5 (QuTiP): each collapse event → state |ψ⟩ = |l⟩; record l as visited site
        for coll in resultmc.col_which[0]:
            j = _state_after_jump(collapse_operators[coll])  # target node l
            walk.append(j)
        list_walks.append(walk)
    return list_walks


def generate_hqcw_qutip(nx_G, adj_matrix, num_walks, evolution_time=14.0, alpha=0.9):
    """Generate HQCW walks using QuTiP mcsolve (full quantum simulation)."""
    print(f"Generating HQCW walks via QuTiP (alpha={alpha}, evolution_time={evolution_time})...")
    num_nodes = adj_matrix.shape[0]
    hamiltonian, collapse_operators = _prepare_quantum_operators(adj_matrix, alpha)
    all_walks = []
    for node in nx_G.nodes():
        walks = _quantum_jumps_single_node(
            hamiltonian, collapse_operators, num_nodes, evolution_time, num_walks, alpha, int(node)
        )
        all_walks.extend(walks)
    walks_str = [[str(n) for n in walk] for walk in all_walks]
    return walks_str


# ---------------------------------------------------------------------------
# 3. Learn Embeddings
# ---------------------------------------------------------------------------
def learn_w2v_embeddings(walks_str, dim):
    # Uses workers=1 to prevent native crashes on Windows
    # epochs=20 to ensure maximum convergence and representation learning
    model = Word2Vec(walks_str, vector_size=dim, window=5, min_count=0, sg=1, workers=1, epochs=20)
    return model

# ---------------------------------------------------------------------------
# Main Execution
# ---------------------------------------------------------------------------
def main():
    # Load dataset
    repo_root = os.path.dirname(os.path.abspath(__file__))
    adj_path = os.path.join(repo_root, 'Datasets', 'adjacency_matrix.txt')
    colors_path = os.path.join(repo_root, 'Datasets', 'node_colors.txt')
    
    adj_matrix = np.loadtxt(adj_path, dtype=int)
    nx_G = nx.from_numpy_array(adj_matrix)
    
    # Load colors
    node_colors = {}
    with open(colors_path, 'r') as f:
        for line in f:
            if line.strip():
                parts = line.strip().split()
                node_colors[str(parts[0])] = int(parts[1])
                
    # Parameters
    walk_length = 30
    num_walks = 15
    dimensions = [16, 32, 64, 128]
    hqcw_alpha = 0.9   # High weight to quantum jumps for better global structure
    evolution_time = 14.0  # For QuTiP: longer time -> more jumps per walk

    # 1. Generate walks
    crw_walks = generate_2nd_order_crw(nx_G, num_walks, walk_length, p=3.0, q=0.5)
    if _QUTIP_AVAILABLE:
        hqcw_walks = generate_hqcw_qutip(nx_G, adj_matrix, num_walks, evolution_time=evolution_time, alpha=hqcw_alpha)
    else:
        print("QuTiP not found; using NumPy HQCW fallback.")
        hqcw_walks = generate_hqcw(nx_G, adj_matrix, num_walks, walk_length, alpha=hqcw_alpha, dt=0.01)
    
    # 2. Setup plotting
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    fig.subplots_adjust(hspace=0.3, wspace=0.3)
    
    # Custom colors to match image
    colors = ['#cc3333', '#1f77b4', '#17becf', '#e377c2']
    color_map = {0: colors[0], 1: colors[1], 2: colors[2], 3: colors[3]}
    
    # 3. Train and Plot
    for i, d in enumerate(dimensions):
        print(f"Processing dimension {d}...")
        
        # --- TOP ROW: CRW ---
        model_crw = learn_w2v_embeddings(crw_walks, d)
        nodes_crw = [str(n) for n in nx_G.nodes()]
        emb_crw = np.array([model_crw.wv[n] for n in nodes_crw])
        
        tsne_crw = TSNE(n_components=2, random_state=42, perplexity=30)
        emb_crw_2d = tsne_crw.fit_transform(emb_crw)
        
        ax = axes[0, i]
        for c_id in range(4):
            idx = [j for j, n in enumerate(nodes_crw) if node_colors[n] == c_id]
            ax.scatter(emb_crw_2d[idx, 0], emb_crw_2d[idx, 1], c=[color_map[c_id]], s=120, edgecolors='white', linewidths=0.5)
            for j in idx:
                ax.text(emb_crw_2d[j, 0], emb_crw_2d[j, 1], nodes_crw[j], fontsize=7, color='white', ha='center', va='center', fontweight='bold')
                
        ax.set_xlabel('t-SNE 1')
        ax.set_ylabel('t-SNE 2')
        if i == 3:
            ax.text(1.15, 0.5, '2nd Order CRWs', transform=ax.transAxes, fontsize=16, va='center')
            
        # --- BOTTOM ROW: HQCW ---
        model_hqcw = learn_w2v_embeddings(hqcw_walks, d)
        nodes_hqcw = [str(n) for n in nx_G.nodes()]
        emb_hqcw = np.array([model_hqcw.wv[n] for n in nodes_hqcw])
        
        tsne_hqcw = TSNE(n_components=2, random_state=42, perplexity=30)
        emb_hqcw_2d = tsne_hqcw.fit_transform(emb_hqcw)
        
        ax = axes[1, i]
        for c_id in range(4):
            idx = [j for j, n in enumerate(nodes_hqcw) if node_colors[n] == c_id]
            ax.scatter(emb_hqcw_2d[idx, 0], emb_hqcw_2d[idx, 1], c=[color_map[c_id]], s=120, edgecolors='white', linewidths=0.5)
            for j in idx:
                ax.text(emb_hqcw_2d[j, 0], emb_hqcw_2d[j, 1], nodes_hqcw[j], fontsize=7, color='white', ha='center', va='center', fontweight='bold')
                
        ax.set_xlabel(f't-SNE 1\n\nd = {d}')
        ax.set_ylabel('t-SNE 2')
        if i == 3:
            hqcw_label = r'HQCW (QuTiP) $\alpha = ' + str(hqcw_alpha) + r'$' if _QUTIP_AVAILABLE else r'HQCW (NumPy) $\alpha = ' + str(hqcw_alpha) + r'$'
            ax.text(1.15, 0.5, hqcw_label, transform=ax.transAxes, fontsize=16, va='center')

    # Remove extra spaces on sides
    plt.tight_layout()
    plt.subplots_adjust(right=0.85)

    plt.savefig('tsne_comparison_new.png', dpi=300, bbox_inches='tight')
    print("Graph saved as tsne_comparison_new.png")

if __name__ == '__main__':
    main()
