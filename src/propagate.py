from numba import njit
import sys
from tqdm import tqdm
import numpy as np

from .Photon import makePhotonIsotropic
from .Outputs import *

@njit
def sampleStepSize(photon, layer):
    mut = layer.mut

    if  mut == 0.0:
        dz = photon.dz
        if dz > 0.0:
            photon.s = (layer.z1 - photon.z) / dz
        elif dz < 0.0:
            photon.s = (layer.z0 - photon.z) / dz
        else:
            photon.s = 0.0
    else:
        if photon.sLeft == 0.0:
            photon.s = -np.log(np.random.random() + 1e-9) / mut
        else:
            photon.s = photon.sLeft / mut
            photon.sLeft = 0.0

@njit(nogil=True)
def updatePosition(photon):
    photon.x += photon.dx * photon.s
    photon.y += photon.dy * photon.s
    photon.z += photon.dz * photon.s

@njit
def absorb(photon, layer, grid, A_rz):
    dw = photon.w * layer.mua / layer.mut
    photon.w -= dw
    record2dA(A_rz, photon, grid, dw)

@njit(nogil=True)
def samplePolarAngle(g):
    zeta = np.random.random() + 1e-9
    if g == 0.0:
        cosTheta = 2.0 * zeta - 1.0
    else:
        tmp = (1.0 - g**2) / (1.0 - g + 2.0 * g * zeta)
        cosTheta = (1.0 + g**2 - tmp**2) / (2.0 * g)
    cosTheta = max(min(cosTheta, 1.0), -1.0)
    return cosTheta

@njit(nogil=True)
def sampleAzimuthalAngle():
    zeta = np.random.random() + 1e-9
    phi = 2 * np.pi * zeta
    return phi

@njit(nogil=True)
def scatter(photon, layer):
    dx, dy, dz = photon.dx, photon.dy, photon.dz

    cosTheta = samplePolarAngle(layer.g)
    sinTheta = np.sqrt(1.0 - cosTheta**2)
    phi = sampleAzimuthalAngle()
    cosPhi = np.cos(phi)
    sinPhi = np.sin(phi)

    if np.abs(np.abs(dz) - 1.0) < 1e-8:
        photon.dx = sinTheta * cosPhi
        photon.dy = sinTheta * sinPhi
        photon.dz = np.sign(dz) * cosTheta
    else:
        tmp = np.sqrt(1.0 - dz**2) + 1e-9
        photon.dx = sinTheta * (dx * dz * cosPhi - dy * sinPhi) / tmp + dx * cosTheta
        photon.dy = sinTheta * (dy * dz * cosPhi + dx * sinPhi) / tmp + dy * cosTheta
        photon.dz = -tmp * sinTheta * cosPhi + dz * cosTheta

@njit(nogil=True)
def hitBoundary(photon, layer):
    dz = photon.dz
    if dz < 0.0:
        d = (layer.z0 - photon.z) / dz
    elif dz > 0.0:
        d = (layer.z1 - photon.z) / dz
    else:
        d = np.inf

    if dz != 0.0 and photon.s > d:
        photon.sLeft = (photon.s - d) * layer.mut
        photon.s = d
        return True
    return False

@njit
def fresnel(ni, nt, cosAlphai):
    if ni == nt:
        return 0.0, cosAlphai
    elif np.abs(1.0 - cosAlphai) < 1e-8:
        r = ((nt - ni) / (nt + ni))**2
        return r, cosAlphai
    elif np.abs(cosAlphai) < 1e-8:
        return 1.0, 0.0
    else:
        sinAlphai = np.sqrt(1.0 - cosAlphai**2)
        sinAlphat = ni / nt * sinAlphai

        if sinAlphat >= 1.0:
            return 1.0, 0.0
        else:
            cosAlphat = np.sqrt(1.0 - sinAlphat**2)
            cap = cosAlphai * cosAlphat - sinAlphai * sinAlphat
            cam = cosAlphai * cosAlphat + sinAlphai * sinAlphat
            sap = sinAlphai * cosAlphat + cosAlphai * sinAlphat
            sam = sinAlphai * cosAlphat - cosAlphai * sinAlphat
            r = 0.5 * sam**2 * (cap**2 + cam**2) / (sap**2 * cam**2 + 1e-9)
            return r, cosAlphat

@njit
def transmitReflect(photon, layers, grid, Rd_ra, Tt_ra):
    isLower = True if photon.dz > 0.0 else False
    dz = photon.dz if isLower else -photon.dz
    dz1 = 0.0
    r = 0.0

    currLayer = photon.layer
    nextLayer = currLayer + 1 if isLower else currLayer - 1
    ni = layers[currLayer].n
    nt = layers[nextLayer].n

    cosCrit = layers[currLayer].cosCrit1 if isLower else layers[currLayer].cosCrit0
    if dz <= cosCrit:
        r = 1.0
    else:
        r, dz1 = fresnel(ni, nt, dz)
        dz1 = dz1 if isLower else -dz1

    if np.random.random() < r:
        photon.dz = -photon.dz
    elif nextLayer == 0 and not isLower:
        photon.dz = dz1
        record2dRd(Rd_ra, photon, grid)
        photon.dead = True
    elif nextLayer == len(layers) - 1 and isLower:
        photon.dz = dz1
        record2dTt(Tt_ra, photon, grid)
        photon.dead = True
    else:
        photon.layer = nextLayer
        photon.dx *= ni / nt
        photon.dy *= ni / nt
        photon.dz = dz1

@njit(nogil=True)
def russianRoulette(photon, th=0.0001, m=10):
    if photon.w < th:
        if np.random.random() + 1e-9 < 1 / m:
            photon.w *= m
        else:
            photon.dead = True

@njit
def propagatePhoton(layers, grid, Rsp, A_rz, Rd_ra, Tt_ra):
    photon = makePhotonIsotropic(Rsp)

    while not photon.dead:
        layer = layers[photon.layer]
        sampleStepSize(photon, layer)

        if layer.mut == 0.0:
            if photon.dz == 0.0:
                photon.dead = True
            else:
                updatePosition(photon)
                transmitReflect(photon, layers, grid, Rd_ra, Tt_ra)
        else:
            if hitBoundary(photon, layer):
                updatePosition(photon)
                transmitReflect(photon, layers, grid, Rd_ra, Tt_ra)
            else:
                updatePosition(photon)
                absorb(photon, layer, grid, A_rz)
                scatter(photon, layer)
        
        if not photon.dead:
            russianRoulette(photon)

def propagatePacketWorker(numPhotons, workerId, layers, grid, lock):
    outputs = Output.init(grid, layers)

    with tqdm(
        desc = f"Worker {workerId}",
        total = numPhotons,
        position = workerId,
        leave = False,
    ) as _bar:
        for i in range(numPhotons):
            propagatePhoton(layers, grid, outputs.Rsp, outputs.A_rz, outputs.Rd_ra, outputs.Tt_ra)
            if (i + 1) % 100 == 0:
                with lock:
                    _bar.update(100)
    with lock:
        sys.stdout.flush()

    return outputs

def propagatePacketParallel(
    numPhotons, grid, layers, n_workers, executor, lock
):
    workerPortion = numPhotons // n_workers
    masterPortion = workerPortion + numPhotons % n_workers

    futures = [
        executor.submit(propagatePacketWorker, workerPortion, i, layers, grid, lock)
        for i in range(1, n_workers)
    ]
    outputs = propagatePacketWorker(masterPortion, 0, layers, grid, lock)
    for f in futures:
        outputs += f.result()

    normalizeRemittance(outputs, grid, numPhotons)
    normalizeAbsorption(outputs, layers, grid, numPhotons)
    # getFluence(outputs, layers, grid)
    return outputs