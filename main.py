'''
Reference implementation of node2vec. 

Author: Aditya Grover

For more details, refer to the paper:
node2vec: Scalable Feature Learning for Networks
Aditya Grover and Jure Leskovec 
Knowledge Discovery and Data Mining (KDD), 2016
'''

import argparse
import numpy as np
import networkx as nx
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import node2vec
from gensim.models import Word2Vec

# ---------------------------------------------------------------------------
# Read Parameters from Config File
# ---------------------------------------------------------------------------
def read_config(path="config.txt"):
    params = {}
    with open(path, 'r') as f:
        for line in f:
            if "=" in line:
                key, val = line.strip().split("=")
                params[key.strip()] = float(val.strip())
    return int(params["num_traj"]), int(params["desired_jumps"]), int(params["window"]), int(params["embedding_dimension"])

# ---------------------------------------------------------------------------
# Parse CLI Arguments (some will be overwritten by config.txt)
# ---------------------------------------------------------------------------
def parse_args():
	parser = argparse.ArgumentParser(description="Run node2vec.")

	parser.add_argument('--input', nargs='?', default='edges.txt',
                        help='Input graph path')

	parser.add_argument('--output', nargs='?', default='2ndRW_walks.txt',
	                    help='Embeddings path')

	parser.add_argument('--dimensions', type=int, default=128,
	                    help='Number of dimensions. Default is 128.')

	parser.add_argument('--walk-length', type=int, default=12,
	                    help='Length of walk per source.')

	parser.add_argument('--num-walks', type=int, default=2,
	                    help='Number of walks per source.')

	parser.add_argument('--window-size', type=int, default=5,
                    	help='Context size for optimization.')

	parser.add_argument('--iter', default=1, type=int,
                      help='Number of epochs in SGD')

	parser.add_argument('--workers', type=int, default=4,
	                    help='Number of parallel workers.')

	parser.add_argument('--p', type=float, default=3.0,
	                    help='Return hyperparameter.')

	parser.add_argument('--q', type=float, default=0.5,
	                    help='Inout hyperparameter.')

	parser.add_argument('--weighted', dest='weighted', action='store_true',
	                    help='Graph is weighted. Default is unweighted.')
	parser.add_argument('--unweighted', dest='unweighted', action='store_false')
	parser.set_defaults(weighted=False)

	parser.add_argument('--directed', dest='directed', action='store_true',
	                    help='Graph is directed. Default is undirected.')
	parser.add_argument('--undirected', dest='undirected', action='store_false')
	parser.set_defaults(directed=False)

	args = parser.parse_args()

	# Overwrite values from config.txt
	num_traj, desired_jumps, window, emb_dims = read_config()
	args.num_walks = num_traj
	args.walk_length = desired_jumps
	args.window_size = window
	args.dimensions = emb_dims

	print("📥 Loaded parameters from config.txt:")
	print(f" - num_walks = {args.num_walks}")
	print(f" - walk_length = {args.walk_length}")
	print(f" - window_size = {args.window_size}")
	print(f" - Embedding dimensions = {args.dimensions}\n")

	return args

# ---------------------------------------------------------------------------
# Read the Graph
# ---------------------------------------------------------------------------
def read_graph():
	if args.weighted:
		G = nx.read_edgelist(args.input, nodetype=int, data=(('weight', float),), create_using=nx.DiGraph())
	else:
		G = nx.read_edgelist(args.input, nodetype=int, create_using=nx.DiGraph())
		for edge in G.edges():
			G[edge[0]][edge[1]]['weight'] = 1

	if not args.directed:
		G = G.to_undirected()

	return G

# ---------------------------------------------------------------------------
# Learn Embeddings
# ---------------------------------------------------------------------------
def write_walks(walks, path):
    with open(path, 'w', encoding='utf-8') as f:
        for walk in walks:
            # each walk is a list of ints; convert to str
            f.write(" ".join(map(str, walk)) + "\n")
    print(f"✅ {len(walks)} walks written to {path}")

def learn_embeddings(walks, args):
	'''
	Learn embeddings by optimizing the Skipgram objective using SGD.
	'''
	walks_str = [[str(node) for node in walk] for walk in walks]
	model = Word2Vec(walks_str, vector_size=args.dimensions, window=args.window_size, min_count=0, sg=1, 
	                 workers=args.workers, epochs=args.iter)
	return model

def visualize_embeddings(model, nx_G, output_prefix):
	'''
	Visualize embeddings in 2D using t-SNE
	'''
	import matplotlib.pyplot as plt
	from sklearn.manifold import TSNE
	
	# Get all node embeddings
	node_ids = sorted([str(node) for node in nx_G.nodes()])
	embeddings = np.array([model.wv[node] for node in node_ids])
	
	# Reduce to 2D using t-SNE
	print("🔄 Running t-SNE dimensionality reduction...")
	tsne = TSNE(n_components=2, random_state=42, perplexity=30)
	embeddings_2d = tsne.fit_transform(embeddings)
	
	# Get node degrees for coloring
	degrees = [nx_G.degree(int(node)) for node in node_ids]
	
	# Create visualization
	plt.figure(figsize=(12, 10))
	scatter = plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], 
	                     c=degrees, cmap='viridis', s=100, alpha=0.6, edgecolors='black', linewidth=0.5)
	plt.colorbar(scatter, label='Node Degree')
	plt.xlabel('t-SNE Dimension 1', fontsize=12)
	plt.ylabel('t-SNE Dimension 2', fontsize=12)
	plt.title(f'Node2Vec Embeddings Visualization\n(p={args.p}, q={args.q}, dims={args.dimensions})', fontsize=14)
	plt.grid(alpha=0.3)
	plt.tight_layout()
	
	# Save figure
	output_path = f"{output_prefix}_embeddings_viz.png"
	plt.savefig(output_path, dpi=300, bbox_inches='tight')
	print(f"✅ Embedding visualization saved to {output_path}")
	plt.close()

# ---------------------------------------------------------------------------
# Main Execution
# ---------------------------------------------------------------------------
def main(args):
	nx_G = read_graph()
	G = node2vec.Graph(nx_G, False, args.p, args.q)
	G.preprocess_transition_probs()
	walks = G.simulate_walks(args.num_walks, args.walk_length)
	args.output = f"2ndRW_walks_{args.num_walks}_wl_{args.walk_length}.txt"
	write_walks(walks, args.output)
	
	print("\n🧠 Training Word2Vec embeddings...")
	model = learn_embeddings(walks, args)
	model.wv.save_word2vec_format(f"2ndRW_embeddings_{args.num_walks}_wl_{args.walk_length}.txt")
	print(f"✅ Embeddings saved to 2ndRW_embeddings_{args.num_walks}_wl_{args.walk_length}.txt")
	
	print("\n📊 Creating embedding visualization...")
	visualize_embeddings(model, nx_G, f"2ndRW_{args.num_walks}_wl_{args.walk_length}")

if __name__ == "__main__":
	args = parse_args()
	main(args)
