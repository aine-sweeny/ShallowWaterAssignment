import numpy as np
import matplotlib.pyplot as plt

from timestep import forward_backward_colocated
from diagnostics import l2_error
from initialconditions import initialise_colocated
from staggeredInitialConditions import initialise_staggered
from staggeredTimestep import forward_backward_staggered
import os
from initialconditions import (
    initialise_nonlinear,
    initialise_conservative
)


def one_revolution_test(nx,nt,L,H,g,timestep_function,initialisation_function,method_name="unknown",plot=True):
    """
    Run a shallow-water simulation for one gravity-wave
    revolution and calculate the final normalised L2 error.

    Parameters
    ----------
    nx : int
        Number of spatial grid points.
    nt : int
        Number of time steps.
    L : float
        Length of the computational domain.
    H : float
        Undisturbed mean water depth.
    g : float
        Gravitational acceleration.
    timestep_function : function
        Numerical time-stepping function.
    initialisation_function : function
        Function used to generate the initial height
        perturbation and velocity.
    method_name : str, optional
        Scheme name used in the output filename.
    plot : bool, optional
        Whether to generate and save the comparison plot.

    Returns
    -------
    error : float
        Normalised L2 error after one revolution.
    """

    dx = L / nx
    x = np.arange(nx) * dx
    h0, u0 = initialisation_function(nx,L)
    h = h0.copy()
    u = u0.copy()
    c = np.sqrt(g * H)
    T = L / c
    dt = T / nt
    C = c * dt / dx

    print("\nOne Revolution Test")
    print("-------------------")
    print(f"nx = {nx}")
    print(f"nt = {nt}")
    print(f"dx = {dx:.2f} m")
    print(f"dt = {dt:.2f} s")
    print(f"Courant Number = {C:.3f}")

    for _ in range(nt):

        h, u = timestep_function(
            h,u,H,g,dx,dt
        )

    error = l2_error(h, h0)

    print(f"L2 Error = {error:.6e}")

    if plot:

        os.makedirs("plots", exist_ok=True)
        plt.figure(figsize=(8, 4))

        plt.plot(
            x/1000,
            h0,
            'k',    
            linewidth=2,
            label='Initial'
        )

        plt.plot(
            x/1000,
            h,
            'r--',
            linewidth=2,
            label='After One Revolution'
        )

        plt.xlabel('Distance (km)')
        plt.ylabel('h')

        plt.title(
            f'One Revolution Test\n'
            f'nx={nx}, nt={nt}, L2={error:.3e}'
        )

        plt.legend()
        plt.grid()

        filename = f"plots/{method_name}one_revolution_nx{nx}_nt{nt}.png"

        plt.savefig(
            filename,
            dpi=300,
            bbox_inches='tight'
        )

        print(f"Saved: {filename}")

        plt.show()

    return error

def make_checkerboard(nx):
    """
    Generate an alternating checkerboard height
    perturbation with zero initial velocity.

    Parameters
    ----------
    nx : int
        Number of grid points.

    Returns
    -------
    h : ndarray
        Alternating positive and negative height
        perturbation.
    u : ndarray
        Zero initial velocity.
    """
    h = np.ones(nx)

    h[1::2] = -1.0

    u = np.zeros(nx)

    return h, u

def computational_mode_test(nx,dx,H,g,dt,nsteps,timestep_function, method_name="unknown"):
    """
    Test the computational mode by evolving a
    checkerboard initial condition and comparing the
    initial and final height perturbations.

    Parameters
    ----------
    nx : int
        Number of grid points.
    dx : float
        Spatial grid spacing.
    H : float
        Undisturbed mean water depth.
    g : float
        Gravitational acceleration.
    dt : float
        Time step.
    nsteps : int
        Number of time steps.
    timestep_function : function
        Numerical time-stepping function.
    method_name : str, optional
        Scheme name used in the output filename.

    Returns
    -------
    h : ndarray
        Final height perturbation after the simulation.
    """

    h0, u = make_checkerboard(nx)

    h = h0.copy()

    # Time integration
    for _ in range(nsteps):

        h, u = timestep_function(
            h,u,H,g,dx,dt
        )
    
    os.makedirs("plots", exist_ok=True)

    plt.figure(figsize=(8, 4))

    plt.plot(
        np.arange(20),
        h0[:20],
        'ko-',
        linewidth=2,
        label='Initial'
    )

    plt.plot(
        np.arange(20),
        h[:20],
        'r--o',
        linewidth=2,
        label=f'After {nsteps} Steps'
    )

    plt.xlabel('Grid Index')
    plt.ylabel('h')

    plt.title('Computational Mode Test')

    plt.grid()
    plt.legend()

    plt.savefig(
        f"plots/{method_name}comp_mode_nx{nx}.png",
        dpi=300,
        bbox_inches='tight'
    )

    plt.show()

    return h

def run_nonlinear_model(nx,L,H,g,amplitude,t_end,courant,timestep_function,conservative=False):
    """
    Run a nonlinear shallow-water simulation to a
    specified final time using an adaptive CFL time step.

    Parameters
    ----------
    nx : int
        Number of spatial grid cells.
    L : float
        Length of the computational domain.
    H : float
        Undisturbed mean water depth.
    g : float
        Gravitational acceleration.
    amplitude : float
        Initial height perturbation amplitude.
    t_end : float
        Final physical simulation time.
    courant : float
        Prescribed Courant number.
    timestep_function : function
        Numerical time-stepping function.
    conservative : bool, optional
        Selects the conservative formulation if True;
        otherwise, uses the advective formulation.

    Returns
    -------
    h : ndarray
        Final height perturbation.
    u : ndarray
        Final velocity.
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

    t = 0.0
    nsteps = 0

    while t < t_end:

        if conservative:

            D = q1
            u = q2 / D

        else:

            D = H + q1
            u = q2

        if np.any(D <= 0):
            raise RuntimeError(
                "Non-positive water depth encountered."
            )

        # Maximum characteristic speed
        max_speed = np.max(
            np.abs(u) + np.sqrt(g * D)
        )

        # Adaptive CFL time step
        dt = min(
            courant * dx / max_speed,
            t_end - t
        )

        # Numerical update
        q1, q2 = timestep_function(
            q1, q2, H, g, dx, dt
        )

        if not (
            np.all(np.isfinite(q1))
            and np.all(np.isfinite(q2))
        ):
            raise RuntimeError(
                "Non-finite numerical solution."
            )

        t += dt
        nsteps += 1

    # Convert to height and velocity
    if conservative:

        h = q1 - H
        u = q2 / q1

    else:

        h = q1
        u = q2

    return h, u

def run_scheme(nx,L,H,g,amplitude,t_end,courant,timestep_function,method,n_samples=80,track=True):
    """
    Run a shallow-water scheme to a specified final time
    using an adaptive CFL time step.

    Parameters
    ----------
    nx : int
        Number of spatial grid cells.
    L : float
        Length of the computational domain.
    H : float
        Undisturbed mean water depth.
    g : float
        Gravitational acceleration.
    amplitude : float
        Initial height perturbation amplitude.
    t_end : float
        Final physical simulation time.
    courant : float
        Prescribed Courant number.
    timestep_function : function
        Numerical time-stepping function.
    method : str
        Numerical formulation used, either the nonlinear
        advective or conservative scheme.
    n_samples : int, optional
        Number of equally spaced output intervals.
        Default is 80.
    track : bool, optional
        If True, uses multiple output times; otherwise,
        only the initial and final times are recorded.

    Returns
    -------
    results : dict
        Dictionary containing the final height perturbation
        ('h') and output times ('times').
    """

    if nx < 4 or courant <= 0 or courant > 0.5:
        raise ValueError(
            "Require nx >= 4 and 0 < courant <= 0.5."
        )

    dx = L / nx

    h0, u0 = initialise_nonlinear(
        nx, L, amplitude
    )

    if method == "nonlinear_conservative":

        q1 = H + h0
        q2 = (H + h0) * u0
    else:

        q1 = h0.copy()
        q2 = u0.copy()

    if track:
        times = np.linspace(
            0.0, t_end, n_samples + 1
        )
    else:
        times = np.array([0.0, t_end])

    t = 0.0
    nsteps = 0

    for target_time in times[1:]:

        while t < target_time - 1e-10:

            if method == "nonlinear_conservative":

                D = q1
                u = q2 / D

            else:

                D = H + q1
                u = q2

            if (
                not np.all(np.isfinite(D))
                or not np.all(np.isfinite(u))
                or np.any(D <= 0)
            ):
                raise RuntimeError(
                    f"{method}: invalid water depth "
                    "or velocity."
                )

            # CFL estimate
            max_speed = np.max(
                np.abs(u) + np.sqrt(g * D)
            )

            dt = min(
                courant * dx / max_speed,
                target_time - t
            )

            q1, q2 = timestep_function(
                q1, q2, H, g, dx, dt
            )

            t += dt
            nsteps += 1

            if nsteps > 1000000:
                raise RuntimeError(
                    "Maximum timestep count exceeded."
                )
    # Convert to height perturbation
    if method == "nonlinear_conservative":
        h_final = q1 - H
    else:
        h_final = q1.copy()

    return {
        "h": h_final,
        "times": times,
    }