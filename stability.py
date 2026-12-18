import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from initialconditions import initialise_nonlinear

def run_courant_simulation(nx,L,H,g,amplitude,t_end,courant,timestep_function,method,
        instability_factor=1e4):
    """
    Run a shallow-water simulation using a specified nominal
    gravity-wave Courant number.

    The timestep is calculated from the nominal gravity-wave
    speed and spatial grid spacing. The simulation runs until
    the specified final physical time, using a shortened final
    timestep if necessary.

    The initial conditions are converted into conservative
    variables when the conservative scheme is selected.
    Numerical failure is detected using checks for non-finite
    values, non-positive water depth and excessive solution
    growth.

    Parameters
    ----------
    nx : int
        Number of spatial grid points.
    L : float
        Length of the spatial domain.
    H : float
        Undisturbed mean water depth.
    g : float
        Gravitational acceleration.
    amplitude : float
        Amplitude of the initial height perturbation.
    t_end : float
        Final physical time of the simulation.
    courant : float
        Nominal gravity-wave Courant number used to calculate
        the timestep.
    timestep_function : callable
        Function used to advance the numerical solution by one
        timestep. Must accept q1, q2, H, g, dx and dt.
    method : str
        Identifier specifying the numerical scheme. The value
        "nonlinear_conservative" selects the conservative
        formulation, while other values use height perturbation
        and velocity variables.
    instability_factor : float, optional
        Factor used to define the threshold for excessive
        numerical growth. The threshold is calculated relative
        to the initial perturbation amplitude. Defaults to 1e4.

    Returns
    -------
    numpy.ndarray or None
        Final height perturbation if the simulation completes
        successfully. Returns None if numerical instability
        or another detected numerical failure occurs.
    """

    dx = L / nx
    c = np.sqrt(g * H)

    dt_nominal = courant * dx / c

    h0, u0 = initialise_nonlinear(
        nx, L, amplitude
    )

    if method == "nonlinear_conservative":

        q1 = H + h0
        q2 = (H + h0) * u0

    else:

        q1 = h0.copy()
        q2 = u0.copy()

    t = 0.0

    threshold = (
        instability_factor
        * max(amplitude, 1.0)
    )

    while t < t_end:
        dt = min(
            dt_nominal,
            t_end - t
        )

        # Numerical timestep
        with np.errstate(
            over="ignore",
            invalid="ignore",
            divide="ignore"):

            try:

                q1, q2 = timestep_function(
                    q1, q2, H, g, dx, dt
                )

            except (FloatingPointError, ValueError,
                    OverflowError, ZeroDivisionError):

                return None

        # Check for non-finite results
        if not (
            np.all(np.isfinite(q1))
            and np.all(np.isfinite(q2))
        ):
            return None

        # Convert to physical variables
        if method == "nonlinear_conservative":

            D = q1

            if np.any(D <= 0):
                return None

            h = D - H
            u = q2 / D

        else:

            h = q1
            u = q2

            if method == "nonlinear_advective":
                if np.any(H + h <= 0):
                    return None

        # Detect excessive numerical growth
        if (
            np.max(np.abs(h)) > threshold
            or np.max(np.abs(u)) > threshold
        ):
            return None

        t += dt

    return h.copy()

def courant_stability_test(schemes,courant_values,nx,L,H, g,amplitude,t_end,reference_courant=0.05,
        save=True):
    """
    Investigate the stability of different shallow-water schemes
    over a range of nominal gravity-wave Courant numbers.

    Each scheme is first run using a small reference Courant
    number to obtain a reference solution. Simulations are then
    repeated at the specified Courant numbers and compared
    against their corresponding reference solutions using the
    normalised L2 error.

    Failed simulations are identified and recorded as unstable.
    A combined plot of normalised L2 error against Courant number
    is produced for all schemes.

    Parameters
    ----------
    schemes : dict
        Dictionary containing the numerical schemes to test.
        Each entry consists of a scheme name mapped to a tuple
        containing its timestep function and method identifier.
    courant_values : array-like
        Courant numbers to investigate.
    nx : int
        Number of spatial grid points.
    L : float
        Length of the spatial domain.
    H : float
        Undisturbed mean water depth.
    g : float
        Gravitational acceleration.
    amplitude : float
        Amplitude of the initial height perturbation.
    t_end : float
        Final physical time used for every simulation.
    reference_courant : float, optional
        Small Courant number used to calculate the reference
        solution for each scheme. Defaults to 0.05.
    save : bool, optional
        If True, save the combined stability plot in the plots
        directory. Defaults to True.

    Returns
    -------
    results : dict
        Dictionary containing the stability results for each
        numerical scheme. Each entry contains:
        
        - "courant": Array of Courant numbers tested.
        - "errors": Array of normalised L2 errors. Failed
          simulations are represented by NaN.
        - "stable": Boolean array indicating whether each
          simulation completed successfully.
    """

    courant_values = np.asarray(
        courant_values, dtype=float
    )

    if (
        nx < 4
        or L <= 0
        or H <= 0
        or g <= 0
        or t_end <= 0
        or amplitude <= 0
        or reference_courant <= 0
        or not np.all(np.isfinite(courant_values))
        or np.any(courant_values <= 0)
    ):
        raise ValueError(
            "Invalid numerical or physical parameters."
        )

    results = {}

    for name, (timestep_function, method) in schemes.items():

        print(f"\n{name} Stability Test")
        print("-" * 50)

        print(
            f"Running reference C = "
            f"{reference_courant}"
        )

        h_reference = run_courant_simulation(
            nx=nx,L=L,H=H,g=g,amplitude=amplitude,t_end=t_end,
            courant=reference_courant,timestep_function=timestep_function,method=method)

        if h_reference is None:
            raise RuntimeError(
                f"Reference simulation failed for {name}"
            )

        errors = []
        stable = []

        for C in courant_values:

            h = run_courant_simulation(nx=nx,L=L, H=H, g=g,amplitude=amplitude,t_end=t_end,
                courant=C,timestep_function=timestep_function,method=method
            )

            if h is None:

                errors.append(np.nan)
                stable.append(False)

                print(
                    f"C={C:.3f}: FAILED"
                )

                continue

            # Normalised L2 error
            numerator = np.sum(
                (h - h_reference)**2
            )

            denominator = np.sum(
                h_reference**2
            )

            if denominator <= 0:
                raise ValueError(
                    "Reference solution has zero norm."
                )

            error = np.sqrt(
                numerator / denominator
            )

            if not np.isfinite(error):

                errors.append(np.nan)
                stable.append(False)

                print(
                    f"C={C:.3f}: FAILED"
                )

                continue

            errors.append(error)
            stable.append(True)

            print(
                f"C={C:.3f}: "
                f"L2={error:.6e}"
            )

        # Store results
        results[name] = {
            "courant": courant_values.copy(),
            "errors": np.array(errors),
            "stable": np.array(stable)
        }

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    colours = [
        "tab:blue",
        "tab:orange",
        "tab:green",
        "tab:red"
    ]

    for i, (name, result) in enumerate(
            results.items()):

        C = result["courant"]
        errors = result["errors"]

        colour = colours[i % len(colours)]
        valid = np.isfinite(errors)

        ax.plot(
            C[valid],
            errors[valid],
            marker="o",
            linewidth=2,
            markersize=5,
            color=colour,
            label=name
        )

    ax.set_yscale("log")

    ax.set_xlabel(
        "Nominal Gravity-Wave Courant Number"
    )

    ax.set_ylabel(
        "Normalised L2 Error"
    )

    ax.set_title(
        "Shallow-Water Scheme Stability Comparison\n"
        f"nx={nx}, amplitude={amplitude:g} m"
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
            f"courant_stability_nx{nx}_"
            f"amp{amplitude:g}.png"
        )

        fig.savefig(
            filename,
            dpi=300,
            bbox_inches="tight"
        )

        print(f"\nSaved: {filename}")

    plt.show()

    return results