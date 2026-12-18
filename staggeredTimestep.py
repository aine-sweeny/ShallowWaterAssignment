import numpy as np

def forward_backward_staggered(h,u,H,g,dx,dt):
    """
    Staggered-grid forward-backward scheme.
    """

    # Update velocity

    dhdx = (
        np.roll(h, -1)
        - h
    ) / dx

    u_new = u - dt * g * dhdx

    # Update height

    dudx = (
        u_new
        - np.roll(u_new, 1)
    ) / dx

    h_new = h - dt * H * dudx

    return h_new, u_new