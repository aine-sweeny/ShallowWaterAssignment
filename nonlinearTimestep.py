import numpy as np

def forward_backward_nonlinear(h,u,H,g,dx,dt):
    """
    Advance the nonlinear shallow-water equations by one timestep
    using a staggered-grid forward-backward scheme.

    The height perturbation is defined at cell centres, while
    velocity is defined at cell faces. The continuity equation
    is updated first using a centred approximation to the
    mass flux divergence. The momentum equation is then updated
    using an upwind approximation for the velocity advection
    term and a forward difference for the height gradient.

    Periodic boundary conditions are applied using cyclic array
    indexing.

    Parameters
    ----------
    h : numpy.ndarray
        Height perturbation at cell centres.
    u : numpy.ndarray
        Velocity at cell faces.
    H : float
        Undisturbed mean water depth.
    g : float
        Gravitational acceleration.
    dx : float
        Spatial grid spacing.
    dt : float
        Timestep size.

    Returns
    -------
    h_new : numpy.ndarray
        Updated height perturbation at cell centres.
    u_new : numpy.ndarray
        Updated velocity at cell faces.
    """
    depth = H + h

    depth_u = 0.5 * (
        depth + np.roll(depth, -1)
    )

    flux = depth_u * u

    dfluxdx = (
        flux - np.roll(flux, 1)
    ) / dx

    h_new = h - dt * dfluxdx

    dudx_backward = (
        u - np.roll(u, 1)
    ) / dx

    dudx_forward = (
        np.roll(u, -1) - u
    ) / dx

    dudx = np.where(
        u >= 0,
        dudx_backward,
        dudx_forward
    )

    advection = u * dudx

    dhdx = (
        np.roll(h_new, -1) - h_new
    ) / dx

    u_new = (
        u
        - dt * advection
        - dt * g * dhdx
    )

    return h_new, u_new


