import numpy as np


def forward_backward_colocated(h, u, H, g, dx, dt):
    """
    Equations (2.27) and (2.28)
    """

    dudx_term = (
        np.roll(u, -1) -
        np.roll(u, 1)
    ) / (2.0*dx)

    h_new = h - dt*H*dudx_term

    dhdx_term = (
        np.roll(h_new, -1) -
        np.roll(h_new, 1)
    ) / (2.0*dx)

    u_new = u - dt*g*dhdx_term

    return h_new, u_new