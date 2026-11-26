import os
import numpy as np
import matplotlib.pyplot as plt


def generate_ssh_bands(v, w, k_points=300):
    """
    Calculates the bulk energy bands and direct band gap for the 1D SSH model
    under periodic boundary conditions using the 2x2 Bloch Hamiltonian H(k).
    """
    k_array = np.linspace(-np.pi, np.pi, k_points)
    energy_plus = []
    energy_minus = []

    for k in k_array:
        # 2x2 Bloch Hamiltonian: H(k) = [[0, v + w*exp(-ik)], [v + w*exp(ik), 0]]
        off_diag = v + w * np.exp(-1j * k)
        H_k = np.array([[0, off_diag],
                        [np.conj(off_diag), 0]])

        eigenvalues = np.linalg.eigvalsh(H_k)
        energy_minus.append(eigenvalues[0])
        energy_plus.append(eigenvalues[1])

    energy_minus = np.array(energy_minus)
    energy_plus = np.array(energy_plus)
    band_gap = np.min(energy_plus) - np.max(energy_minus)

    return k_array, energy_minus, energy_plus, band_gap


def build_real_space_hamiltonian(n_cells, v, w, periodic=False):
    """
    Builds the 2N x 2N real-space tight-binding matrix for a chain of N unit cells.
    Sites are ordered as [A_1, B_1, A_2, B_2, ..., A_N, B_N].
    """
    # Alternating intracell (v) and intercell (w) hoppings along the off-diagonals
    hoppings = np.tile([v, w], n_cells)[:-1]
    H = np.diag(hoppings, k=1) + np.diag(hoppings, k=-1)

    # Connect the last B site back to the first A site for periodic boundaries
    if periodic and n_cells > 1:
        H[0, -1] = w
        H[-1, 0] = w

    return H


def solve_finite_chain(n_cells, v, w, periodic=False):
    """Diagonalizes the real-space SSH Hamiltonian and returns energies and states."""
    H = build_real_space_hamiltonian(n_cells, v, w, periodic=periodic)
    eigenvalues, eigenvectors = np.linalg.eigh(H)
    return eigenvalues, eigenvectors


def check_numerical_results():
    """Sanity checks against exact analytical formulas and symmetry properties."""
    v, w, n_cells = 0.5, 1.0, 40
    k_arr, e_minus, e_plus, gap = generate_ssh_bands(v, w, k_points=500)

    # 1. Compare numerical Bloch bands against analytical E(k) = +/- sqrt(v^2 + w^2 + 2vw cos(k))
    exact_plus = np.sqrt(v**2 + w**2 + 2 * v * w * np.cos(k_arr))
    assert np.allclose(e_plus, exact_plus)
    assert np.allclose(e_minus, -exact_plus)
    assert np.isclose(gap, 2 * abs(v - w))

    # 2. Check chiral (sublattice) symmetry: {Gamma, H_OBC} = 0
    H_obc = build_real_space_hamiltonian(n_cells, v, w, periodic=False)
    gamma = np.diag(np.tile([1.0, -1.0], n_cells))
    assert np.allclose(gamma @ H_obc + H_obc @ gamma, 0.0)

    # 3. Confirm zero-energy edge states appear only under open boundaries when w > v
    evals_pbc, _ = solve_finite_chain(n_cells, v, w, periodic=True)
    evals_obc, _ = solve_finite_chain(n_cells, v, w, periodic=False)
    assert np.sum(np.abs(evals_pbc) < 1e-4) == 0
    assert np.sum(np.abs(evals_obc) < 1e-4) == 2

    print("Numerical checks passed.")


def plot_results(n_cells=40, output_path="assets/ssh_simulation_results.png"):
    os.makedirs("assets", exist_ok=True)

    # Bulk bands (PBC)
    k_arr, em_gap, ep_gap, gap = generate_ssh_bands(v=1.0, w=0.5)
    _, em_crit, ep_crit, _ = generate_ssh_bands(v=1.0, w=1.0)

    # Finite chain spectra (OBC)
    evals_triv, _ = solve_finite_chain(n_cells, v=1.0, w=0.5, periodic=False)
    evals_topo, evecs_topo = solve_finite_chain(n_cells, v=0.5, w=1.0, periodic=False)

    # The two mid-gap eigenstates sit at indices N-1 and N
    idx1, idx2 = n_cells - 1, n_cells
    states = np.arange(1, 2 * n_cells + 1)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.5))

    # 1. Momentum-space bulk dispersion
    ax1.plot(k_arr, ep_gap, 'b-', label=f'Insulating ($v \\neq w, \\Delta E={gap:.1f}$)')
    ax1.plot(k_arr, em_gap, 'b-')
    ax1.plot(k_arr, ep_crit, 'r--', label='Critical ($v = w = 1.0$)')
    ax1.plot(k_arr, em_crit, 'r--')
    ax1.set_title('Bulk Dispersion $E(k)$ (PBC)')
    ax1.set_xlabel('Wavevector $k$')
    ax1.set_ylabel('Energy $E$')
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.5)

    # 2. Finite chain energy spectrum (OBC)
    ax2.scatter(states, evals_triv, s=16, color='gray', label='Trivial ($v=1.0, w=0.5$)')
    ax2.scatter(states, evals_topo, s=16, color='blue', label='Topological ($v=0.5, w=1.0$)')
    ax2.scatter([idx1 + 1, idx2 + 1], evals_topo[[idx1, idx2]], s=50, color='red', zorder=5, label='Edge States ($E \\approx 0$)')
    ax2.axhline(0, color='black', lw=0.8, ls=':')
    ax2.set_title(f'Finite Chain Spectrum ($N={n_cells}$, OBC)')
    ax2.set_xlabel('Eigenstate Index')
    ax2.set_ylabel('Energy $E$')
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5)

    # 3. Probability density of the two mid-gap states
    ax3.plot(states, np.abs(evecs_topo[:, idx1])**2, 'r-', label='Mid-Gap State 1')
    ax3.plot(states, np.abs(evecs_topo[:, idx2])**2, 'g--', label='Mid-Gap State 2')
    ax3.set_title('Edge State Localization ($w > v$)')
    ax3.set_xlabel('Lattice Site ($1 \\dots 2N$)')
    ax3.set_ylabel('Probability Density $|\\psi_i|^2$')
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    print(f"Plot saved to {output_path}")


if __name__ == "__main__":
    check_numerical_results()
    plot_results()
