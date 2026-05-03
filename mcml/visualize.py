import json

import numpy as np
import plotly.graph_objects as go

from Grid import Grid
from Outputs import Output

PLOTLY_TEMPLATE = "plotly_white"


def _safe_log10(values):
    values = np.asarray(values, dtype=np.float64)
    return np.log10(np.where(values > 0, values, np.nan))

def visualize_A(grid, field):
    field = np.asarray(field, dtype=np.float64)
    if field.shape != (grid.Nr, grid.Nz):
        raise ValueError(
            f"field must have shape (grid.Nr, grid.Nz) = ({grid.Nr}, {grid.Nz}), got {field.shape}"
        )

    field_rx = np.concatenate((field[::-1, :], field), axis=0)
    field_xz = field_rx.T
    
    x = np.concatenate((-grid.r[::-1], grid.r))
    y = grid.z

    fig = go.Figure(
        data=go.Heatmap(
            x=x,
            y=y,
            z=_safe_log10(field_xz),
            colorscale='turbo',
        )
    )
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        xaxis_title='Radius r [cm]',
        yaxis_title='Depth z [cm]',
        width=500,
    )
    fig.update_yaxes(autorange="reversed")
    return fig


def visualize_Rd(grid, Rd_ra):
    Rd_ra = np.asarray(Rd_ra, dtype=np.float64)
    if Rd_ra.shape != (grid.Nr, grid.Na):
        raise ValueError(
            f"Rd_ra must have shape (grid.Nr, grid.Na) = ({grid.Nr}, {grid.Na}), got {Rd_ra.shape}"
        )
    # Rd_ra = Rd_ra.T

    theta = (np.arange(grid.Na) + 0.5) * grid.da
    r, a = np.meshgrid(grid.r, np.degrees(theta), indexing='ij')
    _, da = np.meshgrid(grid.dr, np.degrees(grid.da), indexing='ij')

    fig = go.Figure()

    fig.add_trace(go.Barpolar(
        r = r.flatten(),
        theta = a.flatten(),
        width = da.flatten(),
        marker = dict(
            color = _safe_log10(Rd_ra).flatten(),
            colorscale='Viridis',
            line = dict(width=0)
        )
    ))

    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        polar = dict(
            radialaxis=dict(showticklabels=True),
            angularaxis=dict(direction="counterclockwise")
        )
    )

    return fig

import numpy as np
import plotly.graph_objects as go

def visualize_Rd_rect(grid, Rd_ra):
    Rd_ra = np.asarray(Rd_ra, dtype=np.float64)

    if Rd_ra.shape != (grid.Nr, grid.Na):
        raise ValueError(
            f"Rd_ra must have shape (grid.Nr, grid.Na) = ({grid.Nr}, {grid.Na}), got {Rd_ra.shape}"
        )

    # True physical angle (NOT grid.a)
    theta = (np.arange(grid.Na) + 0.5) * grid.da  # radians

    # Optional: convert to degrees for readability
    theta_deg = np.degrees(theta)

    fig = go.Figure(
        data=go.Heatmap(
            x=theta_deg,          # angle axis
            y=grid.r,             # radial axis
            z=_safe_log10(Rd_ra), # or Rd_ra directly if already scaled
            colorscale='Viridis',
            colorbar=dict(title='log10(Rd)')
        )
    )

    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        xaxis=dict(title='Angle θ (degrees)'),
        yaxis=dict(title='Radius r'),
    )

    return fig

if __name__ == "__main__":
    gridParamsPath = '/Users/yingwan/Documents/_691/691-Project/oximetry/simulationParameters/simulationParams.json'
    with open(gridParamsPath, 'r') as f:
        gridParams = json.load(f)
    grid = Grid(**gridParams["grid"])

    outputPath = '/Users/yingwan/Documents/_691/691-Project/oximetry/outputs/fingertip_lambda660_melanin0.155_oxygenation82_systole.json'
    with open(outputPath, 'r') as f:
        outputData = json.load(f)

    for key in ["Rd_ra", "Tt_ra", "A_rz", "Rd_r", "Rd_a", "Tt_r", "Tt_a", "A_z", "A_l", "Rd_raw", "Tt_raw", "A_raw"]:
        if key in outputData.keys() and outputData[key] is not None:
            outputData[key] = np.array(outputData[key], dtype=np.float64)
        else:
            outputData[key] = None
    output = Output(**outputData)

    fig = visualize_A(grid, output.F_rz)
    fig.show()

    outputPath = '/Users/yingwan/Documents/_691/691-Project/oximetry/outputs/fingertip_lambda660_melanin0.155_oxygenation82_diastole.json'
    with open(outputPath, 'r') as f:
        outputData = json.load(f)

    for key in ["Rd_ra", "Tt_ra", "A_rz", "Rd_r", "Rd_a", "Tt_r", "Tt_a", "A_z", "A_l", "Rd_raw", "Tt_raw", "A_raw"]:
        if key in outputData.keys() and outputData[key] is not None:
            outputData[key] = np.array(outputData[key], dtype=np.float64)
        else:
            outputData[key] = None
    output = Output(**outputData)

    fig = visualize_A(grid, output.F_rz)
    fig.show()
