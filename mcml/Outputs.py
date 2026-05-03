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
    Rd_raw: np.ndarray
    Tt_raw: np.ndarray
    A_raw: np.ndarray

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
            A_raw = np.zeros(1),
            Rd_raw = np.zeros(1),
            Tt_raw = np.zeros(1),
        )

    def __add__(self, other: 'Output'):
        assert self.Rsp == other.Rsp
        copied = copy.deepcopy(self)
        copied.Rd_ra += other.Rd_ra
        copied.A_rz += other.A_rz
        copied.Tt_ra += other.Tt_ra
        copied.Rd_raw += other.Rd_raw
        copied.A_raw += other.A_raw
        copied.Tt_raw += other.Tt_raw
        return copied

    def __iadd__(self, other: 'Output'):
        assert self.Rsp == other.Rsp
        self.Rd_ra += other.Rd_ra
        self.A_rz += other.A_rz
        self.Tt_ra += other.Tt_ra
        self.Rd_raw += other.Rd_raw
        self.A_raw += other.A_raw
        self.Tt_raw += other.Tt_raw
        return self

@njit
def record2dA(A_rz, A_raw, photon, grid, dw):
    ir = np.sqrt(photon.x**2 + photon.y**2) / grid.dr
    iz = photon.z / grid.dz
    A_raw[0] += dw
    
    if 0 <= ir < grid.Nr and 0 <= iz < grid.Nz:
        A_rz[nb.uint(ir), nb.uint(iz)] += dw

@njit
def record2dRd(Rd_ra, Rd_raw, photon, grid):
    ir = np.sqrt(photon.x**2 + photon.y**2) / grid.dr
    ia = np.arccos(-photon.dz) / grid.da
    Rd_raw[0] += photon.w

    if 0 <= ir < grid.Nr and 0 <= ia < grid.Na:
        Rd_ra[nb.uint(ir), nb.uint(ia)] += photon.w

@njit
def record2dTt(Tt_ra, Tt_raw, photon, grid):
    ir = np.sqrt(photon.x**2 + photon.y**2) / grid.dr
    ia = np.arccos(photon.dz) / grid.da
    Tt_raw[0] += photon.w

    if 0 <= ir < grid.Nr and 0 <= ia < grid.Na:
        Tt_ra[nb.uint(ir)][nb.uint(ia)] += photon.w 
    
def normalizeRemittance(outputs, grid, numPhotons):
    outputs.Rd_a = outputs.Rd_ra.sum(axis=0) / (numPhotons * grid.domega)
    outputs.Rd_r = outputs.Rd_ra.sum(axis=1) / (numPhotons * grid.darea)
    outputs.Rd = outputs.Rd_raw[0] / numPhotons

    outputs.Tt_a = outputs.Tt_ra.sum(axis=0) / (numPhotons * grid.domega)
    outputs.Tt_r = outputs.Tt_ra.sum(axis=1) / (numPhotons * grid.darea)
    outputs.Tt = outputs.Tt_raw[0] / numPhotons

    outputs.Rd_ra /= grid.darea[:, np.newaxis] * grid.domega * numPhotons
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

    outputs.A = outputs.A_raw[0] / numPhotons

    outputs.A_rz /= numPhotons * grid.darea[:, np.newaxis] * grid.dz

def getMuaZ(grid, layers) -> int:
    muaZ = np.zeros(grid.Nz)
    for l in layers[1:-1]:
        z0 = nb.uint(l.z0 / grid.dz)
        z1 = nb.uint(l.z1 / grid.dz)
        muaZ[z0:z1] = l.mua
    muaZ[muaZ == 0] = np.nan 
    return muaZ

def getFluence(outputs, layers, grid):
    muaZ = getMuaZ(grid, layers)
    outputs.F_rz = outputs.A_rz / muaZ[np.newaxis, :]
    outputs.F_z = outputs.A_z / muaZ 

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

        "F_rz": outputs.F_rz.tolist() if outputs.F_rz is not None else None,
        "F_z": outputs.F_z.tolist() if outputs.F_z is not None else None,
    }
    json_str = json.dumps(out, indent=4)
    with open(filename, "w") as f:
        f.write(json_str)
    
