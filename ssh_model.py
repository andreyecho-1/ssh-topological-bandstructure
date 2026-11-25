import os
import numpy as np
import matplotlib.pyplot as plt


def generate_ssh_bands(v: float, w: float, k_points: int = 300):
    """Computes 1D SSH bulk dispersion E(k) and direct band gap under PBC."""
    k_array = np.linspace(-np.pi, np.pi, k_points)
    off_diag = v + w * np.exp(-1j * k_array)

    # Vectorized construction and diagonalization of (k_points, 2, 2) Bloch matrices
    H_k = np.zeros((k_points, 2, 2), dtype=np.complex128)
    H_k[:, 0, 1] = off_diag
    H_k[:, 1, 0] = np.conj(off_diag)

    evals = np.linalg.eigvalsh(H_k)
    band_gap = float(np.min(evals[:, 1]) - np.max(evals[:, 0]))
    return k_array, evals[:, 0], evals[:, 1], band_gap


def build_real_space_hamiltonian(n_cells: int, v: float, w: float, periodic: bool = False) -> np.ndarray:
    """Constructs the 2N x 2N real-space tight-binding Hamiltonian for N unit cells."""
    hoppings = np.tile([v, w], n_cells)[:-1]
    H = np.diag(hoppings, k=1) + np.diag(hoppings, k=-1)

    if periodic and n_cells > 1:
        H[0, -1] = H[-1, 0] = w

    return H


def solve_finite_chain(n_cells: int, v: float, w: float, periodic: bool = False):
    """Diagonalizes the 2N x 2N real-space SSH Hamiltonian."""
    H = build_real_space_hamiltonian(n_cells, v, w, periodic=periodic)
    return np.linalg.eigh(H)


def run_verification_tests():
    """Verifies analytical dispersion, chiral symmetry, and topological zero modes."""
    v, w, n_cells = 0.5, 1.0, 40
    k_arr, e_minus, e_plus, gap = generate_ssh_bands(v, w, k_points=501)

    # 1. Verify Bloch eigenvalues & band gap against exact analytical formulas
    exact = np.sqrt(v**2 + w**2 + 2 * v * w * np.cos(k_arr))
    assert np.allclose(e_plus, exact) and np.allclose(e_minus, -exact)
    assert np.isclose(gap, 2 * abs(v - w))

    # 2. Verify chiral (sublattice) symmetry {Gamma, H_OBC} = 0
    H_obc = build_real_space_hamiltonian(n_cells, v, w, periodic=False)
    gamma = np.diag(np.tile([1.0, -1.0], n_cells))
    assert np.allclose(gamma @ H_obc + H_obc @ gamma, 0.0)

    # 3. Verify PBC vs OBC zero-energy edge modes
    evals_pbc, _ = solve_finite_chain(n_cells, v, w, periodic=True)
    evals_obc, _ = solve_finite_chain(n_cells, v, w, periodic=False)
    assert np.sum(np.abs(evals_pbc) < 1e-4) == 0
    assert np.sum(np.abs(evals_obc) < 1e-4) == 2


def plot_simulation_results(n_cells: int = 40, output_path: str = "assets/ssh_simulation_results.png"):
    """Generates 3-panel plot: bulk dispersion, OBC spectrum, and edge-state density."""
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    k_arr, em_gap, ep_gap, gap = generate_ssh_bands(v=1.0, w=0.5)
    _, em_crit, ep_crit, _ = generate_ssh_bands(v=1.0, w=1.0)

    evals_triv, _ = solve_finite_chain(n_cells, v=1.0, w=0.5, periodic=False)
    evals_topo, evecs_topo = solve_finite_chain(n_cells, v=0.5, w=1.0, periodic=False)

    idx1, idx2 = n_cells - 1, n_cells
    states = np.arange(1, 2 * n_cells + 1)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.5))

    # Panel A: Bulk Dispersion
    for band in (ep_gap, em_gap):
        ax1.plot(k_arr, band, color="#1f77b4", lw=2)
    for band in (ep_crit, em_crit):
        ax1.plot(k_arr, band, color="#d62728", lw=1.6, ls="--")
    ax1.plot([], [], color="#1f77b4", lw=2, label=f"Gapped ($v \\neq w, \\Delta E={gap:.1f}$)")
    ax1.plot([], [], color="#d62728", lw=1.6, ls="--", label="Critical ($v = w = 1.0$)")
    ax1.set(title="A. Bulk Dispersion $E(k)$ (PBC)", xlabel="Momentum $k$", ylabel="Energy $E$")

    # Panel B: OBC Eigenvalue Spectrum
    ax2.scatter(states, evals_triv, s=16, color="#7f7f7f", label="Trivial ($v > w$)")
    ax2.scatter(states, evals_topo, s=16, color="#1f77b4", label="Topological ($v < w$)")
    ax2.scatter([idx1 + 1, idx2 + 1], evals_topo[[idx1, idx2]], s=55, color="#d62728", zorder=5, label="Edge Modes ($E \\approx 0$)")
    ax2.axhline(0, color="k", lw=0.8, ls=":")
    ax2.set(title=f"B. Finite Chain ($N={n_cells}$, OBC)", xlabel="Eigenstate Index", ylabel="Energy $E$")

    # Panel C: Edge-State Spatial Localization
    ax3.plot(states, np.abs(evecs_topo[:, idx1])**2, color="#d62728", lw=1.8, label="Mid-Gap Mode 1")
    ax3.plot(states, np.abs(evecs_topo[:, idx2])**2, color="#2ca02c", lw=1.8, ls="--", label="Mid-Gap Mode 2")
    ax3.set(title="C. Edge Localization ($v < w$)", xlabel="Lattice Site ($1 \\dots 2N$)", ylabel="Density $|\\psi_i|^2$")

    for ax in (ax1, ax2, ax3):
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)


if __name__ == "__main__":
    run_verification_tests()
    plot_simulation_results()
