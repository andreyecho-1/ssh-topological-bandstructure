# Su–Schrieffer–Heeger (SSH) Model: Bulk Band Structure & Edge States

This project constructs and diagonalizes 1D Su–Schrieffer–Heeger (SSH) tight-binding Hamiltonians under both **Periodic Boundary Conditions (PBC)** and **Open Boundary Conditions (OBC)** to investigate bulk energy bands, band gaps, and topological edge states across trivial and topological parameter regimes.

## Overview

The SSH model is a one-dimensional tight-binding model with two sublattice sites ($A$ and $B$) per unit cell and alternating nearest-neighbour hopping amplitudes:
* $v$: intracell hopping amplitude (between $A_n$ and $B_n$)
* $w$: intercell hopping amplitude (between $B_n$ and $A_{n+1}$)

### 1. Momentum-Space Bloch Hamiltonian (PBC)
Under periodic boundary conditions, applying a discrete Fourier transform in the two-sublattice Bloch basis yields the $2 \times 2$ momentum-space Hamiltonian across the first Brillouin zone ($k \in [-\pi, \pi]$):

$$
H(k) =
\begin{pmatrix}
0 & v + w e^{-ik} \\
v + w e^{ik} & 0
\end{pmatrix}
$$

For real hopping amplitudes $v$ and $w$ (with lattice constant $a = 1$), diagonalizing $H(k)$ yields two symmetric bulk energy bands and a direct band gap $\Delta E$:

$$
E_{\pm}(k) = \pm\sqrt{v^2 + w^2 + 2vw\cos(k)}, \qquad \Delta E = 2|v - w|
$$

### 2. Real-Space Hamiltonian (OBC) & Bulk-Boundary Correspondence
To investigate boundary localization directly, the code constructs the $2N \times 2N$ real-space tight-binding matrix for a finite chain of $N$ dimerized unit cells. Because $H$ couples exclusively between sublattices $A$ and $B$, the system obeys chiral (sublattice) symmetry $\{\Gamma, H\} = 0$, pinning eigenvalues into $\pm E$ pairs and protecting zero-energy mid-gap modes when the lattice is terminated in the topological regime.

---

## Model Regimes Compared

The simulation compares representative parameter sets across the phase diagram:

| Regime | Intracell Hopping ($v$) | Intercell Hopping ($w$) | Phase Criterion | Boundary Behaviour (OBC) |
| :--- | :---: | :---: | :---: | :--- |
| **Trivial Insulator** | $1.0$ | $0.5$ | $v > w$ | Fully gapped; no mid-gap states |
| **Critical Point** | $1.0$ | $1.0$ | $v = w$ | Bulk gap closes ($\Delta E = 0$) at $k = \pm\pi$ |
| **Topological Insulator** | $0.5$ | $1.0$ | $w > v$ | Two degenerate edge states ($E \approx 0$) localized at chain ends |

Notice that under PBC, the trivial ($v=1.0, w=0.5$) and topological ($v=0.5, w=1.0$) regimes produce identical bulk dispersion curves $E_{\pm}(k)$ with a direct gap $\Delta E = 1.0$, because $\cos(k)$ is symmetric in $v$ and $w$. Terminating the chain under OBC breaks translational invariance and distinguishes the two phases via the emergence of boundary-localized zero modes.

---

## Features

* **Momentum-Space & Real-Space Builders:** Constructs both the $2 \times 2$ Bloch Hamiltonian $H(k)$ (PBC) and the $2N \times 2N$ finite-chain matrix $H_{\text{OBC}}$.
* **Hermitian Eigenvalue Routines:** Uses `numpy.linalg.eigvalsh` for vectorized bulk dispersion curves and `numpy.linalg.eigh` to extract full eigenvalues and eigenstates for spatial localization analysis.
* **Automated Numerical Verification:** Includes built-in assertions (`run_verification_tests()`) verifying exact agreement with the analytical dispersion formula, bulk band gap accuracy ($\Delta E = 2|v-w|$), and the presence/absence of zero modes across PBC and OBC regimes.
* **Three-Panel Visualization:** Generates a publication-ready figure saved to `assets/ssh_simulation_results.png`.

---

## Requirements & Execution

### Dependencies
* Python 3.9 or later
* NumPy
* Matplotlib

Install the dependencies with:

```bash
python -m pip install numpy matplotlib
