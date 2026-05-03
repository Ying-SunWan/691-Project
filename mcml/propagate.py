from numba import njit
from numba.typed import List as NumbaList
import sys
from tqdm import tqdm
import numpy as np
import math

from .Photon import makePhotonIsotropic, makePhotonGaussian, Photon
from .Outputs import *
from .Layer import Layer
from .Grid import Grid


@njit(nogil=True)
def sampleStepAmbient(photon: Photon, layer: Layer):
    dz = photon.dz
    
    if dz > 0.0:
        d = (layer.z1 - photon.z) / dz
    elif dz < 0.0:
        d = (layer.z0 - photon.z) / dz
    else:
        d = 0.0

    photon.s = d


@njit(nogil=True)
def sampleStepTissue(photon: Photon, layer: Layer):
    if photon.s_ == 0.0:
        zeta = np.random.random()
        photon.s = -np.log(zeta) / layer.mut
    else:
        photon.s = photon.s_ / layer.mut
        photon.s_ = 0.0


@njit(nogil=True)
def move(photon: Photon):
    photon.x += photon.dx * photon.s
    photon.y += photon.dy * photon.s
    photon.z += photon.dz * photon.s


@njit(nogil=True)
def samplePolarAngle(g: float) -> float:
    zeta = np.random.random()
    if g == 0.0:
        cosTheta = 2.0 * zeta - 1.0
    else:
        tmp = (1.0 - g**2) / (1.0 - g + 2.0 * g * zeta)
        cosTheta = (1.0 + g**2 - tmp**2) / (2.0 * g)
        cosTheta = max(min(cosTheta, 1.0), -1.0)
    return cosTheta


@njit(nogil=True)
def sampleAzimuthalAngle() -> float:
    zeta = np.random.random()
    psi = 2.0 * np.pi * zeta
    return psi


@njit(nogil=True)
def scatter(g: float, photon: Photon):
    dx, dy, dz = photon.dx, photon.dy, photon.dz

    cosTheta = samplePolarAngle(g)
    sinTheta = np.sqrt(1.0 - cosTheta**2)

    phi = sampleAzimuthalAngle()
    cosPhi = np.cos(phi)
    sinPhi = np.sqrt(1.0 - cosPhi**2)
    if phi > np.pi:
        sinPhi = -sinPhi

    if np.abs(1.0 - dz) < 1e-9:
        photon.dx = sinTheta * cosPhi
        photon.dy = sinTheta * sinPhi
        photon.dz = np.sign(dz) * cosTheta
    else:
        tmp = np.sqrt(1.0 - dz**2) + 1e-9
        photon.dx = sinTheta * (dx * dz * cosPhi - dy * sinPhi) / tmp + dx * cosTheta
        photon.dy = sinTheta * (dy * dz * cosPhi + dx * sinPhi) / tmp + dy * cosTheta
        photon.dz = -tmp * sinTheta * cosPhi + dz * cosTheta


@njit(nogil=True)
def russianRoulette(photon: Photon, m: float=10.0):
    if photon.w == 0.0:
        photon.dead = True
    
    if np.random.random() <= 1 / m:
        photon.w *= m
    else:
        photon.dead = True


@njit(nogil=True)
def hitBoundary(photon: Photon, layer: Layer) -> bool:
    dz = photon.dz

    if dz > 0.0:
        d = (layer.z1 - photon.z) / dz
    elif dz < 0.0:
        d = (layer.z0 - photon.z) / dz
    else:
        d = np.inf

    if dz != 0.0 and photon.s > d:
        photon.s_ = (photon.s - d) * layer.mut
        photon.s = d
        return True

    return False


@njit
def absorb(photon: Photon, grid: Grid, layer: Layer, A_rz: np.ndarray, A_raw: np.ndarray):
    dw = photon.w * layer.mua / layer.mut
    photon.w -= dw

    record2dA(A_rz, A_raw, photon, grid, dw)


@njit
def fresnel(ni: float, nt: float, z: float) -> tuple[float, float]:
    ca2 = 0
    r = 0.0
    if ni == nt:
        # matched boundary
        ca2 = z
        r = 0.0
    elif np.abs(1.0 - z) < 1e-8:
        # normal incidence
        ca2 = z
        r = (nt - ni) / (nt + ni)
        r *= r
    elif np.abs(z) < 1e-8:
        # very slanted
        ca2 = 0.0
        r = 1.0
    else:
        # general
        sa1 = np.sqrt(1 - z * z)
        sa2 = ni * sa1 / nt
        if sa2 >= 1.0:
            # check total internal reflection
            ca2 = 0.0
            r = 1.0
        else:
            ca2 = np.sqrt(1 - sa2 * sa2)
            cap = z * ca2 - sa1 * sa2  # c+ = cc - ss
            cam = z * ca2 + sa1 * sa2  # c- = cc + ss
            sap = sa1 * ca2 + z * sa2  # s+ = sc + cs
            sam = sa1 * ca2 - z * sa2  # s- = sc - cs
            r = (
                0.5
                * sam
                * sam
                * (cam * cam + cap * cap)
                / (sap * sap * cam * cam + 1e-9)
            )

    return r, ca2


@njit
def transmitReflect(
    photon: Photon, 
    grid: Grid, 
    layers: NumbaList[Layer], 
    Rd_ra: np.ndarray,
    Tt_ra: np.ndarray,
    Rd_raw: np.ndarray,
    Tt_raw: np.ndarray,
):
    dz = photon.dz
    dz1 = 0.0 
    Rd = 0.0

    currLayer = photon.layer
    nextLayer = currLayer + 1 if dz > 0 else currLayer - 1
    ni = layers[currLayer].n
    nt = layers[nextLayer].n

    critAngle = layers[currLayer].cosCrit1 if dz > 0 else layers[currLayer].cosCrit0

    if np.abs(dz) <= critAngle:
        Rd = 1.0
    else:
        Rd, dz1 = fresnel(ni, nt, np.abs(dz))

    if np.random.random() <= Rd:
        photon.dz = -dz
    else:
        if nextLayer == 0:
            photon.dz = -dz1
            record2dRd(Rd_ra, Rd_raw, photon, grid)
            photon.dead = True
        elif nextLayer == len(layers) - 1:
            photon.dz = dz1
            record2dTt(Tt_ra, Tt_raw, photon, grid)
            photon.dead = True
        else:
            photon.layer = nextLayer
            photon.dx *= ni / nt
            photon.dy *= ni / nt
            photon.dz = dz1 if dz > 0 else -dz1


@njit
def propagateAmbient(
    photon: Photon,
    grid: Grid,
    layers: NumbaList[Layer],
    rd_ra: np.ndarray,
    tt_ra: np.ndarray,
    rd_raw: np.ndarray,
    tt_raw: np.ndarray,
):
    layer = layers[photon.layer]
    if photon.dz == 0.0:
        photon.dead = True
    else:
        sampleStepAmbient(photon, layer)
        move(photon)
        transmitReflect(photon, grid, layers, rd_ra, tt_ra, rd_raw, tt_raw)


@njit
def propagateTissue(
    photon: Photon,
    grid: Grid,
    layers: NumbaList[Layer],
    a_rz: np.ndarray,
    rd_ra: np.ndarray,
    tt_ra: np.ndarray,
    a_raw: np.ndarray,
    rd_raw: np.ndarray,
    tt_raw: np.ndarray,
):
    layer = layers[photon.layer]
    sampleStepTissue(photon, layer)

    if hitBoundary(photon, layer):
        move(photon)
        transmitReflect(photon, grid, layers, rd_ra, tt_ra, rd_raw, tt_raw)
    else:
        move(photon)
        absorb(photon, grid, layer, a_rz, a_raw)
        scatter(layer.g, photon)


@njit
def propagatePhoton(
    Rsp: float,
    grid: Grid,
    layers: NumbaList[Layer],
    Arz: np.ndarray,
    Rdra: np.ndarray,
    Ttra: np.ndarray,
    Araw: np.ndarray,
    Rdraw: np.ndarray,
    Ttraw: np.ndarray,
    th: float = 0.0001,
    mode: str = 'gaussian',
):
    if mode == 'isotropic':
        photon = makePhotonIsotropic(Rsp)
    elif mode == 'gaussian':
        photon = makePhotonGaussian(Rsp, 0.01, 0.0015)
    else:
        raise ValueError("Invalid mode for photon initialization")
    
    while not photon.dead:
        layer = layers[photon.layer]

        if photon.layer == 0 or photon.layer == len(layers) - 1:
            photon.dead = True
            return

        if layer.mut == 0.0:
            propagateAmbient(photon, grid, layers, Rdra, Ttra, Rdraw, Ttraw)
        else:
            propagateTissue(photon, grid, layers, Arz, Rdra, Ttra, Araw, Rdraw, Ttraw)

        if photon.w < th and not photon.dead:
            russianRoulette(photon)


def propagatePacketWorker(
    n: int, 
    grid: Grid, 
    layers: NumbaList[Layer], 
    bar_position: int, 
    lock
):
    outputs = Output.init(grid, layers)

    with tqdm(
        desc=f"Worker {bar_position}",
        total=n,
        position=bar_position,
        file=sys.stdout,
        leave=False,
    ) as _bar:
        for i in range(n):
            propagatePhoton(
                outputs.Rsp,
                grid,
                layers,
                outputs.A_rz,
                outputs.Rd_ra,
                outputs.Tt_ra,
                outputs.A_raw,
                outputs.Rd_raw,
                outputs.Tt_raw,
            )
            if (i + 1) % 100 == 0:
                with lock:
                    _bar.update(100)
    with lock:
        sys.stdout.flush()

    return outputs


def propagatePacketParallel(
    numPhotons: int, 
    grid: Grid, 
    layers: NumbaList[Layer], 
    n_workers: int, 
    executor, 
    lock,
):
    workerPortion = numPhotons // n_workers
    masterPortion = workerPortion + numPhotons % n_workers

    futures = [
        executor.submit(propagatePacketWorker, workerPortion, grid, layers, i, lock)
        for i in range(1, n_workers)
    ]
    outputs = propagatePacketWorker(masterPortion, grid, layers, 0, lock)
    for f in futures:
        outputs += f.result()
    futures.clear()

    normalizeRemittance(outputs, grid, numPhotons)
    normalizeAbsorption(outputs, layers, grid, numPhotons)
    getFluence(outputs, layers, grid)

    return outputs
