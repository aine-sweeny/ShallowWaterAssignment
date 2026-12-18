import matplotlib.pyplot as plt
import numpy as np
from diagnostics import refinement_error
from pathlib import Path
from experiments import run_scheme

def all_schemes_convergence(schemes,nx_values,nx_reference,L,H,g,amplitude,t_end,courant=0.5,
        save=True):
    """
    Compare the grid convergence of multiple shallow-water
    schemes against their own high-resolution reference
    solutions. Calculate normalised L2 errors and observed
    convergence orders, and produce a combined log-log plot.

    Parameters
    ----------
    schemes : dict
        Dictionary of scheme names and their time-stepping
        functions and numerical methods.
    nx_values : array-like
        Grid resolutions used in the convergence test.
    nx_reference : int
        Number of grid cells in the high-resolution
        reference simulations.
    L : float
        Length of the computational domain.
    H : float
        Undisturbed mean water depth.
    g : float
        Gravitational acceleration.
    amplitude : float
        Initial perturbation amplitude.
    t_end : float
        Final simulation time.
    courant : float, optional
        Courant number used in the simulations. Default is 0.5.
    save : bool, optional
        Whether to save the convergence plot. Default is True.

    Returns
    -------
    results : dict
        Dictionary containing the grid spacings, normalised
        L2 errors and observed convergence orders for each
        numerical scheme.
    """

    results = {}

    nx_values = np.asarray(nx_values, dtype=int)

    if np.any(nx_values < 4):
        raise ValueError("nx must be at least 4.")

    if np.any(nx_reference % nx_values != 0):
        raise ValueError(
            "Reference grid must be divisible by every nx."
        )

    if np.any(np.diff(nx_values) <= 0):
        raise ValueError(
            "nx_values must be in increasing order."
        )

    for name, (timestep_function, method) in schemes.items():

        print(f"\n{name} Convergence Test")
        print("-" * 45)

        reference = run_scheme(
            nx=nx_reference,
            L=L,
            H=H,
            g=g,
            amplitude=amplitude,
            t_end=t_end,
            courant=courant,
            timestep_function=timestep_function,
            method=method,
            track=False
        )

        h_reference = reference["h"]

        errors = []
        dx_values = []

        for nx in nx_values:

            simulation = run_scheme(
                nx=int(nx),L=L,H=H,g=g,amplitude=amplitude,t_end=t_end,courant=courant,
                timestep_function=timestep_function,method=method,track=False
            )

            h = simulation["h"]

            dx = L / nx

            ratio = nx_reference // nx

            if method == "nonlinear_conservative":

                # Average fine cells into coarse cells
                h_ref = h_reference.reshape(
                    nx, ratio
                ).mean(axis=1)

            else:

                h_ref = h_reference[::ratio]

            numerator = np.sum(
                (h - h_ref)**2
            )

            denominator = np.sum(
                h_ref**2
            )

            if denominator <= 0:
                raise ValueError(
                    "Reference norm is zero."
                )

            error = np.sqrt(
                numerator / denominator
            )

            errors.append(error)
            dx_values.append(dx)

            print(
                f"nx={nx:<6} "
                f"dx={dx:<12.2f} "
                f"L2={error:.6e}"
            )

        errors = np.asarray(errors)
        dx_values = np.asarray(dx_values)

        if np.any(errors <= 0):
            orders = np.full(
                len(errors) - 1, np.nan
            )
        else:
            orders = (
                np.log(errors[:-1] / errors[1:])
                / np.log(dx_values[:-1] / dx_values[1:])
            )

        print("\nObserved convergence orders:")

        for i, order in enumerate(orders):

            print(
                f"{nx_values[i]} -> "
                f"{nx_values[i+1]}: "
                f"p = {order:.3f}"
            )

        results[name] = {
            "dx": dx_values,
            "errors": errors,
            "orders": orders
        }

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    for name, result in results.items():

        ax.loglog(
            result["dx"],
            result["errors"],
            marker="o",
            linewidth=2,
            markersize=6,
            label=name
        )

    first_result = next(iter(results.values()))

    dx = first_result["dx"]
    errors = first_result["errors"]

    anchor = errors[-1]

    first_order = (
        anchor * dx / dx[-1]
    )

    second_order = (
        anchor * (dx / dx[-1])**2
    )

    ax.loglog(
        dx,
        first_order,
        'k--',
        linewidth=1.5,
        label="First order"
    )

    ax.loglog(
        dx,
        second_order,
        'k:',
        linewidth=1.5,
        label="Second order"
    )

    ax.set_xlabel(
        "Grid spacing, dx (m)"
    )

    ax.set_ylabel(
        "Normalised L2 error"
    )

    ax.set_title(
        "Shallow-Water Scheme Convergence\n"
        f"Initial amplitude = {amplitude:g} m"
    )

    ax.grid(
        True,
        which="both",
        alpha=0.3
    )

    ax.legend()

    fig.tight_layout()

    if save:

        plot_dir = Path("plots")

        plot_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        filename = (
            plot_dir /
            f"all_schemes_convergence_amp{amplitude:g}.png"
        )

        fig.savefig(
            filename,
            dpi=300,
            bbox_inches="tight"
        )

        print(f"\nSaved: {filename}")

    plt.show()

    return results