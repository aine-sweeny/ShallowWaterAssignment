import numpy as np

def shallow_water_flux(D, m, g):
    """
    Calculate the physical mass and momentum fluxes
    for the conservative shallow-water equations.

    Parameters
    ----------
    D : ndarray
        Total water depth.
    m : ndarray
        Depth-integrated momentum.
    g : float
        Gravitational acceleration.

    Returns
    -------
    F_D, F_m : ndarray
        Mass and momentum fluxes.
    """

    if np.any(D <= 0):
        raise ValueError("Water depth must be positive.")

    # Mass flux
    F_D = m

    # Momentum flux
    F_m = m**2 / D + 0.5 * g * D**2

    return F_D, F_m

def rusanov_flux(D, m, g):
    """
    Calculate numerical mass and momentum fluxes at
    cell interfaces using the Rusanov flux and
    periodic boundary conditions.

    Parameters
    ----------
    D : ndarray
        Total water depth.
    m : ndarray
        Depth-integrated momentum.
    g : float
        Gravitational acceleration.

    Returns
    -------
    flux_D, flux_m : ndarray
        Numerical mass and momentum fluxes at interfaces.
    """
    D_L = D
    m_L = m

    D_R = np.roll(D, -1)
    m_R = np.roll(m, -1)

    FD_L, Fm_L = shallow_water_flux(
        D_L, m_L, g
    )

    FD_R, Fm_R = shallow_water_flux(
        D_R, m_R, g
    )

    # Velocities
    u_L = m_L / D_L
    u_R = m_R / D_R

    # Maximum characteristic speed
    a = np.maximum(
        np.abs(u_L) + np.sqrt(g * D_L),
        np.abs(u_R) + np.sqrt(g * D_R)
    )

    # Numerical mass flux
    flux_D = (
        0.5 * (FD_L + FD_R)
        - 0.5 * a * (D_R - D_L)
    )

    # Numerical momentum flux
    flux_m = (
        0.5 * (Fm_L + Fm_R)
        - 0.5 * a * (m_R - m_L)
    )

    return flux_D, flux_m

def forward_euler_conservative(
        D,m,H,g,dx,dt):
    """
    Advance the conservative shallow-water equations
    by one time step using a finite-volume method,
    Rusanov fluxes and forward Euler integration.

    Parameters
    ----------
    D : ndarray
        Total water depth.
    m : ndarray
        Depth-integrated momentum.
    H : float
        Mean water depth (retained for compatibility).
    g : float
        Gravitational acceleration.
    dx : float
        Spatial grid spacing.
    dt : float
        Time step.

    Returns
    -------
    D_new, m_new : ndarray
        Updated total water depth and momentum.
    """

    flux_D, flux_m = rusanov_flux(
        D, m, g
    )

    dFDdx = (
        flux_D - np.roll(flux_D, 1)
    ) / dx

    dFmdx = (
        flux_m - np.roll(flux_m, 1)
    ) / dx

    # Update conserved quantities
    D_new = D - dt * dFDdx

    m_new = m - dt * dFmdx

    if not (
        np.all(np.isfinite(D_new))
        and np.all(np.isfinite(m_new))
    ):
        raise RuntimeError(
            "Non-finite conservative solution."
        )

    if np.any(D_new <= 0):
        raise ValueError(
            "Non-positive water depth encountered."
        )

    return D_new, m_new