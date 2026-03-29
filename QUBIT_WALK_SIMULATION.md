# 🔬 Qubit-Based Quantum Walk Simulation (DTQW)

This document details the mathematical framework and verified results for a **Discrete-Time Quantum Walk (DTQW)** on a 5-node cycle graph using various coin operators.

## 1. Mathematical Framework

The quantum walk is defined on a Hilbert space $\mathcal{H} = \mathcal{H}_c \otimes \mathcal{H}_p$, where $\mathcal{H}_c$ is the 2D coin space (qubit) and $\mathcal{H}_p$ is the $N$-dimensional position space.

### State Representation
The state of the walker at step $t$ is:
$$|\psi_t\rangle = \sum_{c \in \{0, 1\}} \sum_{n \in \{0, \dots, N-1\}} \alpha_{c, n} |c\rangle \otimes |n\rangle$$

### Unitary Step Operator ($W$)
Each step consists of a **Coin operator ($C$)** followed by a **Shift operator ($S$)**:
$$W = S \cdot (C \otimes I_N)$$

#### Coin Operators ($C$)
The coin operator creates a superposition in the coin space:
1. **Hadamard**: $H = \frac{1}{\sqrt{2}} \begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}$
2. **Grover (2D)**: $G = \begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}$
3. **Identity**: $I = \begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}$
4. **Parameterized**: $R_y(\theta) = \begin{pmatrix} \cos(\theta/2) & -\sin(\theta/2) \\ \sin (\theta/2) & \cos(\theta/2) \end{pmatrix}$
5. **DFT (2D)**: $F_{jk} = \frac{1}{\sqrt{N}} e^{2 \pi i j k / N}$ (Equivalent to Hadamard for $N=2$)

#### Shift Operator ($S$)
The shift operator moves the walker conditioned on the coin state:
$$S = |0\rangle\langle 0| \otimes \sum_{n} |n+1 \pmod N\rangle\langle n| + |1\rangle\langle 1| \otimes \sum_{n} |n-1 \pmod N\rangle\langle n|$$

### Probability Distribution
The probability of finding the walker at node $n$ after step $t$ is:
$$P_t(n) = \sum_{c \in \{0, 1\}} |\langle c, n | \psi_t \rangle|^2$$

---

## 2. Unitary Simulation Results (5 Steps/Units)

### A. Discrete-Time Quantum Walk (DTQW)
*Requires auxiliary coin space. Initial state: $|0, \text{Node } 0\rangle$.*

| Coin Type | Step 0 | Step 1 | Step 2 | Step 3 | Step 4 | Step 5 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **HADAMARD** | 1.000 (0) | 0.500 (1,4) | 0.500 (0) <br> 0.250 (2,3) | 0.625 (1) | 0.625 (2) | 0.531 (3) |
| **GROVER** | 1.000 (0) | 1.000 (4) | 1.000 (0) | 1.000 (4) | 1.000 (0) | 1.000 (4) |
| **IDENTITY** | 1.000 (0) | 1.000 (1) | 1.000 (2) | 1.000 (3) | 1.000 (4) | 1.000 (0) |

### B. Continuous-Time Quantum Walk (CTQW)
*Direct evolution on nodes. Hamiltonian $H = A$ (Adjacency). Initial state: $|\text{Node } 0\rangle$.*

| Time ($t$) | Node 0 | Node 1 | Node 2 | Node 3 | Node 4 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **0** | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| **1** | 0.0503 | 0.3337 | 0.1411 | 0.1411 | 0.3337 |
| **2** | 0.2278 | 0.0581 | 0.3280 | 0.3280 | 0.0581 |
| **3** | 0.5431 | 0.0788 | 0.1496 | 0.1496 | 0.0788 |
| **4** | 0.1401 | 0.3095 | 0.1204 | 0.1204 | 0.3095 |
| **5** | 0.6644 | 0.0915 | 0.0763 | 0.0763 | 0.0915 |

---

## 3. Comparative Summary

| Feature | DTQW | CTQW |
| :--- | :--- | :--- |
| **Space** | $\mathcal{H}_c \otimes \mathcal{H}_p$ (Coin + Position) | $\mathcal{H}_p$ (Position only) |
| **Operator** | Unitary Step $W = S \cdot (C \otimes I)$ | Hamiltonian $H$ where $U(t) = e^{-iHt}$ |
| **Evolution** | Discrete jumps ($t = 0, 1, 2, \dots$) | Continuous flow ($t \in \mathbb{R}$) |
| **Properties** | Interference depends on Coin choice. | Interference depends on Graph Topology. |

---

## 4. How to Reproduce
Run the following scripts:
- **DTQW**: `python /tmp/qw_unitary.py`
- **CTQW**: `python /tmp/ctqw_sim.py`
