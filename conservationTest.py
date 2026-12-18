from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from initialconditions import (
    initialise_nonlinear,
    initialise_conservative
)

from diagnostics import nonlinear_conservation


def run_conservation_simulation(nx,L,H,g,amplitude,t_end,courant,timestep_function,conservative=False,
        n_samples=100):
    """
    Run the nonlinear shallow-water equations and record total mass and momentum at regular physical times.

    Supports both advective and conservative formulations,using adaptive timesteps based on the Courant number.

    Parameters
    ----------
    nx : int
    Number of spatial grid points.
    L : float
    Periodic domain length (m).
    H : float
    Mean fluid depth (m).
    g : float
    Gravitational acceleration (m/s^2).
    amplitude : float
    Initial height perturbation amplitude (m).
    t_end : float
    Total integration time (s).
    courant : float
    Target Courant number.
    timestep_function : callable
    Function used to advance the numerical solution.
    conservative : bool, optional
    True for conservative (D, m) variables;
    False for advective (h, u) variables.
    n_samples : int, optional
    Number of output intervals (default 100).

    Returns
    -------
    times : ndarray
    Physical output times (s).
    mass : ndarray
    Total mass at each output time.
    momentum : ndarray
    Total horizontal momentum at each output time.
    """
    dx = L / nx

    if conservative:

        q1, q2 = initialise_conservative(
            nx, L, H, amplitude
        )

    else:

        q1, q2 = initialise_nonlinear(
            nx, L, amplitude
        )

    times = np.linspace(
        0, t_end, n_samples + 1
    )

    mass = np.zeros(n_samples + 1)
    momentum = np.zeros(n_samples + 1)

    mass[0], momentum[0] = nonlinear_conservation(
        q1, q2, H, dx, conservative
    )

    t = 0.0
    nsteps = 0

    for i in range(1, len(times)):

        target_time = times[i]

        while t < target_time - 1e-10:

            # Determine depth and velocity
            if conservative:

                D = q1
                u = q2 / D

            else:

                D = H + q1
                u = q2

            if (
                np.any(D <= 0)
                or not np.all(np.isfinite(D))
                or not np.all(np.isfinite(u))
            ):
                raise RuntimeError(
                    "Invalid water depth or velocity."
                )

            # Maximum wave speed
            max_speed = np.max(
                np.abs(u) + np.sqrt(g * D)
            )

            # CFL timestep
            dt = min(
                courant * dx / max_speed,
                target_time - t
            )

            # Numerical update
            q1, q2 = timestep_function(
                q1, q2, H, g, dx, dt
            )

            if (
                not np.all(np.isfinite(q1))
                or not np.all(np.isfinite(q2))
            ):
                raise RuntimeError(
                    "Numerical solution became non-finite."
                )

            t += dt
            nsteps += 1

            if nsteps > 1000000:
                raise RuntimeError(
                    "Maximum number of timesteps exceeded."
                )

        mass[i], momentum[i] = nonlinear_conservation(
            q1,q2,H,dx,conservative
        )

    return times, mass, momentum

def nonlinear_conservation_test(nx,L, H,g,amplitude,t_end,courant,advective_timestep,conservative_timestep,
        n_samples=100,save=True):
    """
    Compare mass and momentum conservation between the nonlinear advective and conservative schemes.

    Runs both schemes with identical physical parameters and plots their conservation errors against time.

    Parameters
    ----------
    nx : int
    Number of spatial grid points.
    L : float
    Periodic domain length (m).
    H : float
    Mean fluid depth (m).
    g : float
    Gravitational acceleration (m/s^2).
    amplitude : float
    Initial height perturbation amplitude (m).
    t_end : float
    Total integration time (s).
    courant : float
    Target Courant number.
    advective_timestep : callable
    Advective scheme timestep function.
    conservative_timestep : callable
    Conservative scheme timestep function.
    n_samples : int, optional
    Number of output intervals (default 100).
    save : bool, optional
    Save figures to the plots folder (default True).

    Returns
    -------
    dict
    Contains output times and mass and momentum
    conservation errors for both schemes.

    Figures
    -------
    Two plots comparing both schemes:
    1. Relative mass error against time.
    2. Normalised momentum drift against time.
    """

    times, M_adv, P_adv = run_conservation_simulation(nx=nx,L=L,H=H,g=g,amplitude=amplitude,t_end=t_end,
        courant=courant,timestep_function=advective_timestep,conservative=False,n_samples=n_samples
    )

    print("Running Nonlinear Conservative Scheme")

    times_cons, M_cons, P_cons = run_conservation_simulation(
        nx=nx,L=L,H=H,g=g,amplitude=amplitude,t_end=t_end,courant=courant,timestep_function=conservative_timestep,
        conservative=True,n_samples=n_samples
    )

    mass_error_adv = (
        (M_adv - M_adv[0]) / M_adv[0]
    )

    mass_error_cons = (
        (M_cons - M_cons[0]) / M_cons[0]
    )

    # Normalisation for momentum
    c0 = np.sqrt(g * H)

    momentum_error_adv = (
        (P_adv - P_adv[0]) / (M_adv[0] * c0)
    )

    momentum_error_cons = (
        (P_cons - P_cons[0]) / (M_cons[0] * c0)
    )

    plot_dir = Path("plots")

    if save:
        plot_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    fig1, ax1 = plt.subplots(
        figsize=(9, 5)
    )

    ax1.plot(
        times / 3600,
        mass_error_adv,
        'b-',
        linewidth=2,
        label="Nonlinear Advective"
    )

    ax1.plot(
        times_cons / 3600,
        mass_error_cons,
        'r--',
        linewidth=2,
        label="Nonlinear Conservative"
    )

    ax1.axhline(
        0,
        color="black",
        linestyle=":",
        linewidth=1
    )

    ax1.set_xlabel("Time (hours)")
    ax1.set_ylabel("Relative Mass Change")

    ax1.set_title(
        "Mass Conservation Comparison\n"
        f"nx={nx}, amplitude={amplitude:g} m"
    )

    ax1.legend()
    ax1.grid(alpha=0.3)

    fig1.tight_layout()

    if save:

        filename = (
            plot_dir /
            f"mass_conservation_nx{nx}_"
            f"amp{amplitude:g}.png"
        )

        fig1.savefig(
            filename,
            dpi=300,
            bbox_inches="tight"
        )

        print(f"Saved: {filename}")

    fig2, ax2 = plt.subplots(
        figsize=(9, 5)
    )

    ax2.plot(
        times / 3600,
        momentum_error_adv,
        'b-',
        linewidth=2,
        label="Nonlinear Advective"
    )

    ax2.plot(
        times_cons / 3600,
        momentum_error_cons,
        'r--',
        linewidth=2,
        label="Nonlinear Conservative"
    )

    ax2.axhline(
        0,
        color="black",
        linestyle=":",
        linewidth=1
    )

    ax2.set_xlabel("Time (hours)")

    ax2.set_ylabel(
        "Normalised Momentum Drift"
    )

    ax2.set_title(
        "Momentum Conservation Comparison\n"
        f"nx={nx}, amplitude={amplitude:g} m"
    )

    ax2.legend()
    ax2.grid(alpha=0.3)

    fig2.tight_layout()

    if save:

        filename = (
            plot_dir /
            f"momentum_conservation_nx{nx}_"
            f"amp{amplitude:g}.png"
        )

        fig2.savefig(
            filename,
            dpi=300,
            bbox_inches="tight"
        )

        print(f"Saved: {filename}")

    plt.show()

    print("\nConservation Results")
    print("-" * 65)

    print(
        f"{'Quantity':<25}"
        f"{'Advective':<20}"
        f"{'Conservative':<20}"
    )

    print(
        f"{'Mass drift':<25}"
        f"{mass_error_adv[-1]:<20.6e}"
        f"{mass_error_cons[-1]:<20.6e}"
    )

    print(
        f"{'Momentum drift':<25}"
        f"{momentum_error_adv[-1]:<20.6e}"
        f"{momentum_error_cons[-1]:<20.6e}"
    )


    return {
        "times": times,
        "mass_advective": mass_error_adv,
        "mass_conservative": mass_error_cons,
        "momentum_advective": momentum_error_adv,
        "momentum_conservative": momentum_error_cons
    }

