# 🚢 Hybrid Quantum-Classical Fraud Detection & Maritime Analysis

This project implements a state-of-the-art **Discrete-Time Qubit Walk (DTQW)** and **Continuous-Time Quantum Walk (CTQW)** framework for detecting anomalies in complex customer and maritime networks.

## 🚀 Quick Start
To run the complete analysis pipeline (including classical vs quantum comparison):
```powershell
python RUN_ALL_ANALYSIS.py
```

---

## 🏗️ Project Architecture

### 1. Quantum Walk Engines
- **`clustered_quantum_qubit.py`**: [NEW] Revised implementation that uses a 2D qubit coin space and discrete shift operators to generate node trajectories.
- **`quantum_walk_engine.py`**: Core simulation library supporting Hadamard, Grover, DFT, and Parameterized coins.

### 2. Analysis & Comparison
- **`compare_graph_methods.py`**: [REPAIRED] Scientific comparison of classical Node2Vec vs. Quantum Walk embeddings using t-SNE.
- **`maritime_prediction_system.py`**: [REPAIRED] Production-ready anomaly detector that identifies fraudulent ports and calculates shipment risk.
- **`generate_tsne_plots.py`**: Visual verification of clustering quality across different embedding dimensions.

---

## ❓ Frequently Asked Questions (Q&A)

### Q: Why use 5 different coin operators for the Quantum Walk?
**A:** Each coin (Hadamard, Grover, DFT, Identity, Parameterized) creates a unique interference pattern. For example, the **Hadamard** coin spreads probabilities symmetrically, while the **Grover** coin acts as a perfect reflector on simple cycles. By testing all 5, we can identify which interference pattern most effectively exposes structural anomalies in the network.

### Q: What is the difference between DTQW and CTQW?
**A:** 
- **Discrete-Time (DTQW)**: Evolves in fixed steps ($W = S \cdot C$). It requires an auxiliary "coin" space (qubit) to maintain unitarity on graphs. Best for modeling granular, step-by-step decision processes.
- **Continuous-Time (CTQW)**: Evolves smoothly in time ($e^{-iHt}$) without needing a coin. The graph topology directly defines the interference. Best for modeling physical energy flows and rapid ballistic spreading.

### Q: How do we know the simulation is "Unitary"?
**A:** We verify this by calculating the total probability $\sum p_i$ at every step. In a perfectly unitary simulation, the sum is exactly **1.0000**. Our simulations for all 5 coins and the continuous walk have been verified to stay strictly unitary, ensuring no "leakage" or loss of quantum information.

### Q: Why was the Maritime Pipeline repaired?
**A:** The previous runner script referenced missing scripts (`compare_graph_methods.py`, etc.). We reconstructed these scripts using the robust logic from the original online retail fraud detection scripts, while adapting the terminology for maritime use-cases (e.g., "Customer" $\to$ "Port").

---

## 📊 Sample Results Highlights

### [DTQW] 5-Step Unitary Table (Cycle Graph)
| Step | Hadamard | Grover | Identity |
| :--- | :--- | :--- | :--- |
| **0** | 1.000 (0) | 1.000 (0) | 1.000 (0) |
| **1** | 0.500 (1,4) | 1.000 (4) | 1.000 (1) |
| **5** | 0.531 (3) | 1.000 (4) | 1.000 (0) |

### [CTQW] Revival Table
| Time | Node 0 | Node 1/4 | Node 2/3 |
| :--- | :--- | :--- | :--- |
| **t=1.0** | 0.0503 | 0.3337 | 0.1411 |
| **t=5.0** | **0.6644** | 0.0915 | 0.0763 |
*(Note the 66.4% "Revival" at the origin node by t=5.0)*

## 🌐 GitHub Repository
This project is prepared for: [amira7289](https://github.com/amira7289)

### Personal Push Instructions:
To push this code to your GitHub account, run these commands in your terminal:
1. `git init`
2. `git add .`
3. `git commit -m "Initialize Quantum-Classical Fraud Detection Project"`
4. `git remote add origin https://github.com/amira7289/quantum-fraud-detection.git` (Adjust repo name as needed)
5. `git push -u origin main`

---

## 📜 Documentation Files
- **`QUBIT_WALK_SIMULATION.md`**: Detailed math and probability tables.
- **`README_COMPARISON.md`**: Interpretation guide for results.
- **`MARITIME_ANALYSIS_GUIDE.md`**: Technical implementation details.
