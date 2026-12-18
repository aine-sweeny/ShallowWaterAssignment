
"""
Main driver for the one-dimensional shallow-water experiments.

Runs the following experiments:
    1. Linear co-located and staggered grid tests.
    2. Nonlinear advective and conservative evolution tests.
    3. Grid-refinement and convergence tests.
    4. Mass and momentum conservation tests.
    5. Courant number stability tests.

All physical and numerical parameters are defined centrally.
"""

import numpy as np

# Linear numerical schemes
from timestep import forward_backward_colocated
from staggeredTimestep import forward_backward_staggered

# Nonlinear numerical schemes
from nonlinearTimestep import forward_backward_nonlinear
from conservativeTimestep import forward_euler_conservative

# Initial conditions
from initialconditions import (
    initialise_colocated,
    initialise_nonlinear
)
from staggeredInitialConditions import initialise_staggered

# Experiment functions
from experiments import (
    one_revolution_test,
    computational_mode_test
)

from NLexperiments import nonlinear_evolution_test
from NLexperiments import conservative_evolution_test

from convergenceTest import all_schemes_convergence
from conservationTest import nonlinear_conservation_test
from stability import courant_stability_test

L = 8.0e6
H = 10000.0
g = 10.0

NX = 140
AMPLITUDE = 100.0
COURANT = 0.5

C = np.sqrt(g * H)
WAVE_PERIOD = L / C

SCHEMES = {
    "Linear Co-located": (
        forward_backward_colocated,
        "linear_colocated"
    ),

    "Linear Staggered": (
        forward_backward_staggered,
        "linear_staggered"
    ),

    "Non-linear Advective": (
        forward_backward_nonlinear,
        "nonlinear_advective"
    ),

    "Non-linear Conservative": (
        forward_euler_conservative,
        "nonlinear_conservative"
    )
}


def run_linear_experiments():
    """
    Run the linear shallow-water experiments.

    Tests the co-located and staggered schemes using the
    one-revolution experiment and investigates the
    computational mode associated with the co-located grid.

    Returns
    -------
    errors : dict
        One-revolution errors for the co-located and staggered
        schemes at the tested resolutions.
    """

    print("\nLinear Shallow-Water Experiments")
    print("=" * 50)

    error_low = one_revolution_test(nx=140,nt=280,L=L,H=H,g=g,timestep_function=forward_backward_colocated,
        initialisation_function=initialise_colocated,method_name="coloc"
    )

    error_high = one_revolution_test(nx=280,nt=560,L=L,H=H,g=g,timestep_function=forward_backward_colocated,
            initialisation_function=initialise_colocated,method_name="coloc"
    )

    print(
        f"Co-located error reduction = "
        f"{error_low / error_high:.2f}"
    )

    error_staggered = one_revolution_test(nx=140,nt=280,L=L,H=H,g=g,timestep_function=forward_backward_staggered,
        initialisation_function=initialise_staggered,method_name="stag"
    )

    computational_mode_test(nx=NX,dx=L / NX,H=H,g=g,dt=300,nsteps=280,
        timestep_function=forward_backward_colocated,method_name="coloc"
    )

    computational_mode_test(nx=NX,dx=L / NX,H=H,g=g,dt=90,nsteps=280,
        timestep_function=forward_backward_staggered, method_name="stag"
    )

    return {
        "colocated_140": error_low,
        "colocated_280": error_high,
        "staggered_140": error_staggered
    }


def run_nonlinear_evolution_experiments():
    """
    Run the nonlinear shallow-water evolution experiments.

    Compares the nonlinear advective and conservative
    formulations using the same initial conditions,
    spatial resolution and nominal Courant number.

    Returns
    -------
    results : dict
        Final height and velocity fields for both schemes,
        together with the conservation errors from the
        conservative simulation.
    """

    print("\nNonlinear Shallow-Water Experiments")
    print("=" * 50)

    nx = NX
    nt = 280
    amplitude = 1000.0

    h_adv, u_adv = nonlinear_evolution_test(nx=nx,nt=nt,L=L,H=H,g=g,
        timestep_function=forward_backward_nonlinear,initialisation_function=initialise_nonlinear,
        amplitude=amplitude,courant=COURANT,method_name="nonlinear_advective"
    )

    h_cons, u_cons, mass_error, momentum_error = (
        conservative_evolution_test(nx=nx, nt=nt, L=L, H=H,g=g,timestep_function=forward_euler_conservative,
            amplitude=amplitude,courant=COURANT,method_name="nonlinear_conservative")
    )

    return {
        "advective": {
            "h": h_adv,
            "u": u_adv
        },
        "conservative": {
            "h": h_cons,
            "u": u_cons,
            "mass_error": mass_error,
            "momentum_error": momentum_error
        }
    }


def run_convergence_experiment():
    """
    Run the grid-refinement study for all four numerical schemes.

    Each scheme is compared against a high-resolution reference
    solution at the same final physical time. The resulting
    normalised L2 errors are used to estimate the convergence
    rates as the spatial resolution increases.

    Returns
    -------
    results : dict
        Grid-refinement errors and convergence orders for
        each numerical scheme.
    """

    print("\nGrid-Refinement Experiments")
    print("=" * 50)

    nx_values = [140, 280, 560, 1120]
    nx_reference = 2240

    # One gravity-wave revolution
    t_end = WAVE_PERIOD

    results = all_schemes_convergence(schemes=SCHEMES,nx_values=nx_values,nx_reference=nx_reference,
        L=L,H=H, g=g,amplitude=AMPLITUDE,t_end=t_end,courant=COURANT,save=True)

    return results


def run_conservation_experiment():
    """
    Test mass and momentum conservation for the nonlinear schemes.

    Compares the nonlinear advective and conservative
    formulations over one gravity-wave revolution.

    Returns
    -------
    results : dict
        Mass and momentum diagnostics for both nonlinear schemes
        over the simulation period.
    """

    print("\nConservation Experiments")
    print("=" * 50)

    results = nonlinear_conservation_test(nx=NX,L=L,H=H,g=g, amplitude=AMPLITUDE,t_end=WAVE_PERIOD,
        courant=COURANT,advective_timestep=forward_backward_nonlinear,
        conservative_timestep=forward_euler_conservative, n_samples=100,save=True)

    return results


def run_stability_experiment():
    """
    Investigate the stability of all four numerical schemes.

    Runs each scheme over a range of nominal gravity-wave
    Courant numbers, using a small-Courant-number reference
    solution for comparison. Reports the largest tested
    Courant number completed successfully and the first
    detected failure, where applicable.

    Returns
    -------
    results : dict
        Normalised L2 errors and stability information for
        each scheme across the tested Courant numbers.
    """

    print("\nStability Experiments")
    print("=" * 50)

    n_revolutions = 5
    t_end = n_revolutions * WAVE_PERIOD

    courant_values = np.array([
        0.1, 0.2, 0.3, 0.4, 0.5,
        0.6, 0.7, 0.8, 0.9, 1.0,
        1.1, 1.2, 1.4, 1.6, 1.8,
        2.0, 2.2, 2.5
    ])

    results = courant_stability_test(schemes=SCHEMES,courant_values=courant_values,nx=NX,
        L=L,H=H,g=g, amplitude=AMPLITUDE, t_end=t_end, reference_courant=0.05,save=True)

    print("\nStability Summary")
    print("-" * 65)

    for name, result in results.items():

        C_values = result["courant"]
        stable = result["stable"]

        completed = C_values[stable]
        failed = C_values[~stable]

        print(f"\n{name}")

        if len(completed) > 0:
            print(
                f"Largest completed C = "
                f"{np.max(completed):.3f}"
            )

        if len(failed) > 0:
            print(
                f"First detected failure C = "
                f"{np.min(failed):.3f}"
            )
        else:
            print(
                "No failure detected in tested range."
            )

    return results


def main():
    """
    Run all shallow-water numerical experiments.

    Executes the linear evolution, nonlinear evolution,
    convergence, conservation and stability experiments.
    The results from each experiment are collected in a
    dictionary and returned.
    
    Returns
    -------
    results : dict
        Results from each group of numerical experiments.
    """

    print("One-Dimensional Shallow-Water Model")
    print("=" * 50)

    print(f"Domain length: {L:.2e} m")
    print(f"Mean water depth: {H:.1f} m")
    print(f"Gravitational acceleration: {g:.1f} m/s^2")
    print(f"Gravity-wave speed: {C:.2f} m/s")
    print(f"Gravity-wave period: {WAVE_PERIOD:.2f} s")
    print(f"Grid resolution: {NX}")
    print(f"Nominal Courant number: {COURANT:.2f}")

    results = {}

    results["linear"] = run_linear_experiments()

    results["nonlinear_evolution"] = (
        run_nonlinear_evolution_experiments()
    )

    results["convergence"] = run_convergence_experiment()

    results["conservation"] = run_conservation_experiment()

    results["stability"] = run_stability_experiment()

    print("\nAll experiments completed.")

    return results


if __name__ == "__main__":
    results = main()
