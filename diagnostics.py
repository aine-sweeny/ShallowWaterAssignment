import numpy as np

def gravity_wave_speed(g, H):
    return np.sqrt(g*H)


def courant_number(g, H, dt, dx):
    c = gravity_wave_speed(g, H)
    return c*dt/dx


def l2_error(numerical, exact):

    return np.sqrt(
        np.sum((numerical - exact)**2) /
        np.sum(exact**2)
    )


def total_mass(h, H, dx):
    """
    Total water volume per unit width.
    """

    return np.sum(H + h) * dx


def relative_mass_error(h_initial,h_final,H,dx):
    """
    Relative change in total mass.
    """

    mass_initial = total_mass(
        h_initial, H, dx
    )

    mass_final = total_mass(
        h_final, H, dx
    )

    return (
        (mass_final - mass_initial)
        / mass_initial
    )

def conservative_diagnostics(D, m, dx):
    """
    Calculate total mass and momentum.
    """

    mass = np.sum(D) * dx

    momentum = np.sum(m) * dx

    return mass, momentum

def conservation_errors(D0,m0,D,m,dx):
    """
    Compare initial and final mass and momentum.
    """

    mass0, momentum0 = conservative_diagnostics(
        D0, m0, dx
    )

    mass, momentum = conservative_diagnostics(
        D, m, dx
    )

    mass_error = (
        (mass - mass0) / mass0
    )
    momentum_error = momentum - momentum0

    return mass_error, momentum_error


def refinement_error(h, h_reference):
    """
    Calculate normalised L2 error against
    a high-resolution reference solution.

    Assumes aligned periodic grids.
    """

    nx = len(h)
    nx_ref = len(h_reference)

    if nx_ref % nx != 0:
        raise ValueError(
            "Reference resolution must be "
            "an integer multiple of nx."
        )

    ratio = nx_ref // nx

    # Sample reference at coarse-grid locations
    h_ref_coarse = h_reference[::ratio]

    numerator = np.sum(
        (h - h_ref_coarse)**2
    )

    denominator = np.sum(
        h_ref_coarse**2
    )

    if denominator == 0:
        raise ValueError(
            "Reference height has zero L2 norm."
        )

    return np.sqrt(
        numerator / denominator
    )

def nonlinear_conservation(q1,q2,H,dx,conservative=False):
    """
    Calculate total mass and momentum.

    Advective scheme:
        q1 = height perturbation h
        q2 = velocity u (staggered)

    Conservative scheme:
        q1 = total depth D
        q2 = momentum m = D*u

    Returns
    -------
    mass : float
    momentum : float
    """

    if conservative:

        D = q1
        m = q2

        mass = np.sum(D) * dx

        momentum = np.sum(m) * dx

    else:

        h = q1
        u = q2

        D = H + h

        # Interpolate depth onto velocity points
        D_u = 0.5 * (
            D + np.roll(D, -1)
        )

        mass = np.sum(D) * dx

        momentum = np.sum(D_u * u) * dx

    return mass, momentum