import numpy as np

def cosine_bell(x, L):
    """
    Calculate the initial cosine-bell height perturbation.

    The perturbation is defined over the central third of the domain,
    between L/3 and 2L/3, and is zero elsewhere.

    Parameters
    ----------
    x : numpy.ndarray
        Spatial grid coordinates.
    L : float
        Length of the spatial domain.

    Returns
    -------
    numpy.ndarray
        Height perturbation evaluated at each grid point.
    """

    h = np.zeros_like(x)

    mask = (x >= L/3) & (x <= 2*L/3)

    h[mask] = 0.5 * (
        1.0 - np.cos(
            6.0*np.pi*(x[mask] - L/3)/L
        )
    )

    return h


def initialise_colocated(nx, L):
    """
    Initialise the shallow-water variables on a co-located grid.

    The height perturbation is given by the cosine-bell profile,
    with zero initial velocity.

    Parameters
    ----------
    nx : int
        Number of spatial grid points.
    L : float
        Length of the spatial domain.

    Returns
    -------
    h : numpy.ndarray
        Initial height perturbation at the grid points.
    u : numpy.ndarray
        Initial velocity at the grid points, set to zero.
    """
    dx = L/nx

    x = np.arange(nx)*dx

    h = cosine_bell(x, L)

    u = np.zeros(nx)

    return h, u

# for nonlinear shallow water equations
def initialise_nonlinear(nx, L, amplitude=1.0):
    """
    Initialise the nonlinear shallow-water variables.

    A cosine-bell height perturbation is prescribed, with its
    maximum value controlled by the amplitude parameter.
    The initial velocity is set to zero.

    Parameters
    ----------
    nx : int
        Number of spatial grid points.
    L : float
        Length of the spatial domain.
    amplitude : float, optional
        Maximum height perturbation. Defaults to 1.0.

    Returns
    -------
    h : numpy.ndarray
        Initial height perturbation at the grid points.
    u : numpy.ndarray
        Initial velocity at the grid points, set to zero.
    """

    dx = L / nx
    x = np.arange(nx) * dx
    h = np.zeros(nx)

    mask = (
        (x >= L/3) &
        (x <= 2*L/3)
    )

    h[mask] = 0.5 * amplitude * (
        1 - np.cos(
            6*np.pi*(x[mask] - L/3)/L
        )
    )

    u = np.zeros(nx)

    return h, u

def initialise_conservative(nx,L,H,amplitude=1.0):
    """
    Initialise the conservative shallow-water variables.

    The initial height perturbation and velocity are obtained
    from initialise_nonlinear(). These are then converted into
    total water depth and depth-integrated momentum.

    Parameters
    ----------
    nx : int
        Number of spatial grid points.
    L : float
        Length of the spatial domain.
    H : float
        Undisturbed mean water depth.
    amplitude : float, optional
        Maximum height perturbation. Defaults to 1.0.

    Returns
    -------
    D : numpy.ndarray
        Initial total water depth, D = H + h.
    m : numpy.ndarray
        Initial depth-integrated momentum, m = D*u.
    """

    h, u = initialise_nonlinear(
        nx,
        L,
        amplitude
    )

    D = H + h

    m = D * u

    return D, m