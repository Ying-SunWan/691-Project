from numba import njit
from numba.core import types
from numba.experimental import structref
import numba as nb
import numpy as np
import copy
from dataclasses import dataclass
import json

@dataclass
class Output:
    Rsp: float
    Rd_ra: np.ndarray
    Tt_ra: np.ndarray
    A_rz: np.ndarray

    Rd_r: np.ndarray | None = None
    Rd_a: np.ndarray | None = None
    Rd: float = 0.0

    Tt_r: np.ndarray | None = None
    Tt_a: np.ndarray | None = None
    Tt: float = 0.0

    A_z: np.ndarray | None = None
    A_l: np.ndarray | None = None
    A: float = 0.0

    F_rz: np.ndarray | None = None
    F_z: np.ndarray | None = None

    @classmethod
    def init(cls, grid, layers):
        n0 = layers[0].n 
        n1 = layers[1].n
        Rsp = ((n0 - n1) / (n0 + n1)) ** 2
        if layers[1].mua == 0.0 and layers[1].mus == 0.0:
            n2 = layers[2].n
            Rsp2 = ((n1 - n2) / (n1 + n2)) ** 2
            Rsp += (1 - Rsp) ** 2 * Rsp2 / (1 - Rsp * Rsp2)

        return cls(
            Rsp = Rsp,
            A_rz = np.zeros((grid.Nr, grid.Nz)),
            Rd_ra = np.zeros((grid.Nr, grid.Na)),
            Tt_ra = np.zeros((grid.Nr, grid.Na)),
        )

    def __add__(self, other: 'Output'):
        assert self.Rsp == other.Rsp
        copied = copy.deepcopy(self)
        copied.Rd_ra += other.Rd_ra
        copied.A_rz += other.A_rz
        copied.Tt_ra += other.Tt_ra
        return copied

@njit
def record2dA(A_rz, photon, grid, dw):
    iz = photon.z / grid.dz
    iz = nb.uint(min(iz, grid.Nz - 1))

    ir = np.sqrt(photon.x**2 + photon.y**2) / grid.dr
    ir = nb.uint(min(ir, grid.Nr - 1))
    
    A_rz[ir][iz] += dw

@njit
def record2dRd(Rd_ra, photon, grid, refl=0.0):
    ir = np.sqrt(photon.x**2 + photon.y**2) / grid.dr
    ir = nb.uint(min(ir, grid.Nr - 1))

    ia = np.arccos(-photon.dz) / grid.da
    ia = nb.uint(min(ia, grid.Na - 1))

    Rd_ra[ir, ia] += photon.w * (1.0 - refl)
    photon.w *= refl

@njit
def record2dTt(Tt_ra, photon, grid, refl=0.0):
    ir = np.sqrt(photon.x**2 + photon.y**2) / grid.dr
    ir = nb.uint(min(ir, grid.Nr - 1))

    ia = np.arccos(photon.dz) / grid.da
    ia = nb.uint(min(ia, grid.Na - 1))

    Tt_ra[ir][ia] += photon.w * (1.0 - refl)
    photon.w *= refl
    
def normalizeRemittance(outputs, grid, numPhotons):
    outputs.Rd_a = outputs.Rd_ra.sum(axis=0) / (numPhotons * grid.domega)
    outputs.Rd_r = outputs.Rd_ra.sum(axis=1) / (numPhotons * grid.darea)
    outputs.Rd = outputs.Rd_ra.sum() / numPhotons

    outputs.Tt_a = outputs.Tt_ra.sum(axis=0) / (numPhotons * grid.domega)
    outputs.Tt_r = outputs.Tt_ra.sum(axis=1) / (numPhotons * grid.darea)
    outputs.Tt = outputs.Tt_ra.sum() / numPhotons

    # outputs.Rd_ra /= grid.darea[:, np.newaxis] * np.cos(grid.a) * grid.domega * numPhotons
    outputs.Rd_ra /= grid.darea[:, np.newaxis] * grid.domega * numPhotons
    # outputs.Tt_ra /= grid.darea[:, np.newaxis] * np.cos(grid.a) * grid.domega * numPhotons
    outputs.Tt_ra /= grid.darea[:, np.newaxis] * grid.domega * numPhotons

def izToLayer(iz, grid, layers) -> int:
    z = (iz + 0.5) * grid.dz
    i = 0
    for l in layers[1:-1]:
        if l.z0 <= z < l.z1:
            return i
        i += 1

def normalizeAbsorption(outputs, layers, grid, numPhotons):
    outputs.A_z = outputs.A_rz.sum(axis=0) / (numPhotons * grid.dz)
    outputs.A_l = np.zeros(len(layers) - 2)
    for iz in grid.iz:
        outputs.A_l[izToLayer(iz, grid, layers)] += outputs.A_z[int(iz)]
    outputs.A_l /= numPhotons

    outputs.A = outputs.A_rz.sum() / numPhotons

    outputs.A_rz /= numPhotons * grid.darea[:, np.newaxis] * grid.dz

# TODO: CHECK
# def getFluence(outputs, layers, grid):
#     mua_z = np.zeros(grid.Nz)
#     for iz in range(grid.Nz):
#         z = (iz + 0.5) * grid.dz
#         for layer in layers[1:-1]:
#             if layer.z0 <= z < layer.z1:
#                 mua_z[iz] = layer.mua
#                 break
#     outputs.Frz = np.where(mua_z[np.newaxis, :] > 0, outputs.Arz / mua_z[np.newaxis, :], 0.0)
#     outputs.Fz = np.where(mua_z > 0, outputs.Az / mua_z, 0.0)

def writeOut(outputs, filename):
    out = {
        "Rsp": outputs.Rsp,
        "Rd": outputs.Rd,
        "A": outputs.A,
        "Tt": outputs.Tt,

        "A_l": outputs.A_l.tolist() if outputs.A_l is not None else None,
        "A_z": outputs.A_z.tolist() if outputs.A_z is not None else None,

        "Rd_r": outputs.Rd_r.tolist() if outputs.Rd_r is not None else None,
        "Rd_a": outputs.Rd_a.tolist() if outputs.Rd_a is not None else None,
        
        "Tt_r": outputs.Tt_r.tolist() if outputs.Tt_r is not None else None,
        "Tt_a": outputs.Tt_a.tolist() if outputs.Tt_a is not None else None,
        
        "A_rz": outputs.A_rz.tolist(),
        "Rd_ra": outputs.Rd_ra.tolist(),
        "Tt_ra": outputs.Tt_ra.tolist(),

        # "Frz": outputs.Frz.tolist() if outputs.Frz is not None else None,
        # "Fz": outputs.Fz.tolist() if outputs.Fz is not None else None,
    }
    json_str = json.dumps(out, indent=4)
    with open(filename, "w") as f:
        f.write(json_str)
    