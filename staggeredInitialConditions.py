import numpy as np

def initialise_staggered(nx, L):
    dx = L / nx
    xh = np.arange(nx) * dx
    h = np.zeros(nx)

    mask = (
        (xh >= L/3)
        & (xh <= 2*L/3)
    )

    h[mask] = (
        0.5 *
        (1 - np.cos(
            6*np.pi*(xh[mask]-L/3)/L
        ))
    )

    u = np.zeros(nx)

    return h, u