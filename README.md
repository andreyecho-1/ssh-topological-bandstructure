# 1D Su-Schrieffer-Heeger (SSH) Tight-Binding Simulation

A Python script simulating the 1D Su-Schrieffer-Heeger (SSH) tight-binding model to compare bulk band structure under periodic boundary conditions (PBC) with zero-energy edge states on a finite chain under open boundary conditions (OBC).

![SSH Model Simulation Output](assets/ssh_simulation_results.png)

## Physical Model

The SSH model describes spinless fermions hopping along a 1D dimerized lattice with two sublattice sites ($A$ and $B$) per unit cell, governed by real alternating intracell hopping $v$ and intercell hopping $w$ (with lattice constant $a = 1$, so energies share the units of $v$ and $w$):

$$H = \sum_{j=1}^{N} \left( v\, c_{j,B}^\dagger c_{j,A} + \text{h.c.} \right) + \sum_{j=1}^{N-1} \left( w\, c_{j+1,A}^\dagger c_{j,B} + \text{h.c.} \right)$$

Under periodic boundary conditions, Fourier transforming yields the $2 \times 2$ Bloch Hamiltonian:

$$H(k) = \begin{pmatrix} 0 & v + w e^{-ik} \\ v + w e^{ik} & 0 \end{pmatrix}, \qquad E_{\pm}(k) = \pm \sqrt{v^2 + w^2 + 2vw\cos k}$$

The bulk band gap closes at the topological phase transition $v = w$ at the Brillouin-zone boundary $k = \pm\pi$.

| Regime | Hopping Parameters | Bulk Gap | Finite Chain ($N=40$, OBC) |
| :--- | :---: | :---: | :--- |
| **Trivial** | $v > w$ ($1.0, 0.4$) | $2\Vert{}v - w\Vert{} = 1.2$ | Gapped spectrum; no mid-gap states |
| **Topological** | $v < w$ ($0.4, 1.0$) | $2\Vert{}v - w\Vert{} = 1.2$ | Two near-zero-energy modes localized at chain ends |

## What the Simulation Does

1. **Bulk Band Structure (PBC):** Diagonalizes $H(k)$ across $k \in [-\pi, \pi]$ via `numpy.linalg.eigvalsh` to show that the bulk dispersion depends only on $\vert{}v - w\vert{}$, making the two regimes indistinguishable from bulk energies alone.
2. **Finite-Chain Spectrum (OBC):** Constructs and diagonalizes the $2N \times 2N$ real-space Hamiltonian for $N = 40$ unit cells ($80$ sites), revealing two mid-gap states pinned near $E = 0$ when $w > v$.
3. **Edge-State Localization:** Plots the spatial probability density $\vert{}\psi_i\vert{}^2$ of the two zero-energy eigenstates, showing exponential localization at sites $1$ and $2N$.

## Running and Verifying the Code

Install the required packages and run the script:

```bash
pip install -r requirements.txt
python3 ssh_model.py
```

Before generating the figure, `ssh_model.py` runs built-in numerical checks (`check_numerical_results`) that verify:
* Agreement between the numerical Bloch eigenvalues and the analytical dispersion $E_{\pm}(k)$ to within $10^{-12}$.
* Chiral symmetry $\{\Gamma, H_{\text{OBC}}\} = 0$ on the finite lattice.
* Exact zero-mode counts under open boundaries ($0$ in the trivial regime, $2$ in the topological regime).

If all assertions pass, the script prints `Numerical checks passed.` and saves the three-panel figure to `assets/ssh_simulation_results.png`.

## Scope and Limitations

* **Non-interacting, spinless limit:** Treats non-interacting spinless fermions at half-filling; Coulomb interactions and spin degrees of freedom are omitted.
* **Clean lattice:** Hopping amplitudes $v$ and $w$ are uniform across all unit cells without bond or on-site disorder (which would break chiral symmetry).
* **Topological classification:** The trivial and topological regimes are assigned from the dimerization criterion ($v > w$ vs. $v < w$) and verified via OBC edge modes rather than by explicitly integrating the bulk winding number / Zak phase.
* **Finite-size hybridization:** For finite $N = 40$, the two edge states exhibit a small exponentially suppressed splitting ($\sim e^{-N/\xi}$) around $E = 0$ rather than exact analytical degeneracy.

## References

1. W. P. Su, J. R. Schrieffer, and A. J. Heeger, *"Solitons in Polyacetylene,"* Phys. Rev. Lett. **42**, 1698 (1979).
2. J. K. Asbóth, L. Oroszlány, and A. Pályi, *A Short Course on Topological Insulators: Band Structure and Edge States in One and Two Dimensions*, Lecture Notes in Physics **919**, Springer (2016), Chapter 1.
