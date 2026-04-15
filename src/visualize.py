import json

import numpy as np
import plotly.graph_objects as go


def _safe_log10(array):
    array = np.asarray(array, dtype=np.float64)
    return np.where(array > 0.0, np.log10(array), np.nan)


def visualize_A(grid, A_rz):
    A_rz = np.asarray(A_rz, dtype=np.float64)
    if A_rz.shape != (grid.Nr, grid.Nz):
        raise ValueError(
            f"A_rz must have shape (grid.Nr, grid.Nz) = ({grid.Nr}, {grid.Nz}), got {A_rz.shape}"
        )

    Azrm = np.zeros((grid.Nz, 2 * grid.Nr - 1), dtype=np.float64)
    Azrm[:, grid.Nr - 1 :] = A_rz
    Azrm[:, : grid.Nr] = A_rz[:, ::-1]

    r = np.zeros((2 * grid.Nr - 1), dtype=np.float64)
    r[grid.Nr - 1 :] = grid.r
    r[: grid.Nr] = -grid.r[::-1]

    fig = go.Figure(
        data=go.Heatmap(
            x=r,
            y=grid.z,
            z=_safe_log10(Azrm),
            colorscale='Viridis',
            colorbar=dict(title='Log10 Absorption'),
        )
    )
    fig.update_layout(
        title='Absorption A_rz: radial distance vs depth',
        xaxis_title='Radius r [cm]',
        yaxis_title='Depth z [cm]',
    )
    return fig


def visualize_Rd(grid, Rd_ra):
    Rd_ra = np.asarray(Rd_ra, dtype=np.float64)
    if Rd_ra.shape != (grid.Nr, grid.Na):
        raise ValueError(
            f"Rd_ra must have shape (grid.Nr, grid.Na) = ({grid.Nr}, {grid.Na}), got {Rd_ra.shape}"
        )

    fig = go.Figure(
        data=go.Heatmap(
            x=grid.r,
            y=grid.a,
            z=_safe_log10(Rd_ra.T),
            colorscale='Viridis',
            colorbar=dict(title='Log10 Reflectance'),
        )
    )
    fig.update_layout(
        title='Reflectance Rd_ra: radial distance vs angle',
        xaxis_title='Radius r [cm]',
        yaxis_title='Angle a [rad]',
    )
    return fig


if __name__ == "__main__":
    print(
        "visualize.py is a library module. Use visualize_A(grid, A_rz) or visualize_Rd(grid, Rd_ra)."
    )