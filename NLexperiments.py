import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import os

from timestep import forward_backward_colocated
from initialconditions import initialise_colocated
from staggeredTimestep import forward_backward_staggered
from nonlinearTimestep import forward_backward_nonlinear
from initialconditions import initialise_conservative
from diagnostics import conservation_errors

def nonlinear_evolution_test(nx,nt,L,H,g,timestep_function,initialisation_function,amplitude=1.0,
        courant=0.5,method_name="nonlinear",plot=True):
    """
    Run a nonlinear shallow-water simulation and compare the
    initial and final height perturbations.

    The timestep is calculated adaptively at each iteration using
    the maximum local wave speed and the specified Courant number.
    An optional plot of the initial and final height profiles is
    saved to the plots directory.

    Parameters
    ----------
    nx : int
        Number of spatial grid points.
    nt : int
        Number of timesteps to perform.
    L : float
        Length of the spatial domain.
    H : float
        Undisturbed mean water depth.
    g : float
        Gravitational acceleration.
    timestep_function : callable
        Function used to advance the nonlinear shallow-water
        solution by one timestep. Must accept h, u, H, g, dx
        and dt as arguments.
    initialisation_function : callable
        Function used to generate the initial height perturbation
        and velocity. Must accept nx, L and amplitude.
    amplitude : float, optional
        Amplitude of the initial height perturbation. Defaults to 1.0.
    courant : float, optional
        Courant number used to calculate the adaptive timestep.
        Defaults to 0.5.
    method_name : str, optional
        Name of the numerical method, used in plot titles and
        output filenames. Defaults to "nonlinear".
    plot : bool, optional
        If True, save and display a plot comparing the initial
        and final height perturbations. Defaults to True.

    Returns
    -------
    h : numpy.ndarray
        Final height perturbation.
    u : numpy.ndarray
        Final velocity.
    """

    dx = L / nx
    x = np.arange(nx) * dx

    h0, u0 = initialisation_function(
        nx, L, amplitude
    )

    h = h0.copy()
    u = u0.copy()

    max_speed = np.max(
        np.abs(u) + np.sqrt(g * (H + h))
    )

    dt = courant * dx / max_speed

    print("\nNon-linear Shallow Water Test")
    print("----------------------------")
    print(f"nx = {nx}")
    print(f"nt = {nt}")
    print(f"dx = {dx:.2f} m")
    print(f"Initial dt = {dt:.2f} s")
    print(f"Initial Courant = {courant:.3f}")

    t = 0.0

    for n in range(nt):
        depth = H + h

        if np.any(depth <= 0):
            raise ValueError(
                "Non-positive water depth encountered."
            )

        max_speed = np.max(
            np.abs(u) + np.sqrt(g * depth)
        )

        dt = courant * dx / max_speed

        h, u = timestep_function(
            h, u, H, g, dx, dt
        )

        t += dt

        if not np.all(np.isfinite(h)):
            raise RuntimeError(
                "Numerical solution became non-finite."
            )

    print(f"Final time = {t:.2f} s")

    if plot:

        import matplotlib.pyplot as plt
        from pathlib import Path

        Path("plots").mkdir(exist_ok=True)

        fig, ax = plt.subplots(
            figsize=(8, 4)
        )

        ax.plot(
            x/1000,
            h0,
            'k',
            linewidth=2,
            label="Initial"
        )

        ax.plot(
            x/1000,
            h,
            'r--',
            linewidth=2,
            label="Final"
        )

        ax.set_xlabel("Distance (km)")
        ax.set_ylabel("Height perturbation (m)")

        ax.set_title(
            f"{method_name}: Non-linear Shallow Water\n"
            f"nx={nx}, nt={nt}, t={t:.1f} s"
        )

        ax.legend()
        ax.grid()

        filename = (
            f"plots/{method_name}_"
            f"evolution_nx{nx}_nt{nt}_"
            f"amp{amplitude:g}.png"
        )

        fig.savefig(
            filename,
            dpi=300,
            bbox_inches="tight"
        )

        print(f"Saved: {filename}")

        plt.show()

    return h, u

def conservative_evolution_test(nx,nt,L,H,g,timestep_function,amplitude=1.0,courant=0.5,
        method_name="conservative",plot=True):
    """
    Run the nonlinear shallow-water equations in conservative form.

    The simulation evolves total water depth and depth-integrated
    momentum using an adaptive timestep based on the maximum local
    wave speed. Mass conservation and momentum drift are calculated
    at the end of the simulation. An optional plot compares the
    initial and final height perturbations.

    Parameters
    ----------
    nx : int
        Number of spatial grid cells.
    nt : int
        Number of timesteps to perform.
    L : float
        Length of the spatial domain.
    H : float
        Undisturbed mean water depth.
    g : float
        Gravitational acceleration.
    timestep_function : callable
        Function used to advance the conservative solution by one
        timestep. Must accept D, m, H, g, dx and dt as arguments.
    amplitude : float, optional
        Amplitude of the initial height perturbation. Defaults to 1.0.
    courant : float, optional
        Courant number used to calculate the adaptive timestep.
        Defaults to 0.5.
    method_name : str, optional
        Name of the numerical method, used in the plot title
        and output filename. Defaults to "conservative".
    plot : bool, optional
        If True, save and display a plot comparing the initial
        and final height perturbations. Defaults to True.

    Returns
    -------
    h : numpy.ndarray
        Final height perturbation, calculated as D - H.
    u : numpy.ndarray
        Final velocity, calculated as m / D.
    mass_error : float
        Relative mass error between the initial and final states.
    momentum_error : float
        Absolute momentum drift between the initial and final states.
    """
    dx = L / nx

    x = np.arange(nx) * dx

    D0, m0 = initialise_conservative(
        nx,
        L,
        H,
        amplitude
    )

    D = D0.copy()
    m = m0.copy()

    h0 = D0 - H

    t = 0.0

    for n in range(nt):

        u = m / D

        wave_speed = (
            np.abs(u)
            + np.sqrt(g * D)
        )

        max_speed = np.max(wave_speed)

        dt = courant * dx / max_speed

        D, m = timestep_function(D, m, H, g,dx,dt)

        t += dt

    h = D - H
    u = m / D

    mass_error, momentum_error = (
        conservation_errors(D0, m0, D,m,dx)
    )

    print("\nConservative Shallow Water Test")
    print("--------------------------------")
    print(f"nx = {nx}")
    print(f"nt = {nt}")
    print(f"Amplitude = {amplitude}")
    print(f"Final time = {t:.2f} s")
    print(f"Relative mass error = {mass_error:.6e}")
    print(
        f"Absolute momentum drift = "
        f"{momentum_error:.6e}"
    )

    if plot:

        Path("plots").mkdir(exist_ok=True)

        fig, ax = plt.subplots(
            figsize=(8, 4)
        )

        ax.plot(
            x / 1000,
            h0,
            'k',
            linewidth=2,
            label="Initial"
        )

        ax.plot(
            x / 1000,
            h,
            'r--',
            linewidth=2,
            label="Final"
        )

        ax.set_xlabel("Distance (km)")
        ax.set_ylabel("Height perturbation (m)")

        ax.set_title(
            f"{method_name} Flux Form\n"
            f"nx={nx}, nt={nt}, amplitude={amplitude}"
        )

        ax.legend()
        ax.grid()

        filename = (
            f"plots/{method_name}_"
            f"nx{nx}_nt{nt}_"
            f"amp{amplitude:g}.png"
        )

        fig.savefig(
            filename,
            dpi=300,
            bbox_inches="tight"
        )

        plt.show()

    return h, u, mass_error, momentum_error