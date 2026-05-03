from __future__ import annotations
from numba import njit
from numba.core import types
from numba.experimental import structref
import numpy as np

@njit
def makePhotonIsotropic(Rsp, x=0.0, y=0.0, z=0.0, dx=0.0, dy=0.0, dz=1.0, angle=0) -> Photon:
    if angle > 0:
        theta = np.deg2rad(angle)
        dx += np.sin(theta)
        dz += np.cos(theta)

    photon = Photon(
        x = x,
        y = y,
        z = z,
        dx = dx,
        dy = dy,
        dz = dz,
        w = 1 - Rsp,
        dead = False,
        layer = 1,
        s = 0.0,
        s_ = 0.0,
    )
    return photon


@njit
def makePhotonGaussian(Rsp: float, w0: float, zFocus: float) -> Photon:
    zeta1 = np.random.random()
    phi1 = 2 * np.pi * np.random.random()
    r = w0 * np.sqrt(-np.log(zeta1))
    x = r * np.cos(phi1)
    y = r * np.sin(phi1)
    
    zeta2 = np.random.random()
    phi2 = 2 * np.pi * np.random.random()
    rFocus = w0 * np.sqrt(-np.log(zeta2))
    xFocus = rFocus * np.cos(phi2)
    yFocus = rFocus * np.sin(phi2)
    
    denom = np.sqrt((x - xFocus)**2 + (y - yFocus)**2 + zFocus**2)
    dx = -(x - xFocus) / denom
    dy = -(y - yFocus) / denom
    dz = zFocus / denom

    return makePhotonIsotropic(Rsp, x=x, y=y, z=0.0, dx=dx, dy=dy, dz=dz)


@structref.register
class PhotonType(types.StructRef):
    def preprocess_fields(self, fields):
        return tuple((name, types.unliteral(typ)) for name, typ in fields)

class Photon(structref.StructRefProxy):
    def __new__(cls, x, y, z, dx, dy, dz, w, dead, layer, s, s_):
        return structref.StructRefProxy.__new__(
            cls, x, y, z, dx, dy, dz, w, dead, layer, s, s_
        )
    
    @property
    def x(self):      return PhotonGetX(self)
    @property
    def y(self):      return PhotonGetY(self)
    @property
    def z(self):      return PhotonGetZ(self)
    @property
    def dx(self):     return PhotonGetDx(self)
    @property
    def dy(self):     return PhotonGetDy(self)
    @property
    def dz(self):     return PhotonGetDz(self)
    @property
    def w(self):      return PhotonGetW(self)
    @property
    def dead(self):   return PhotonGetDead(self)
    @property
    def layer(self):  return PhotonGetLayer(self)
    @property
    def s(self):      return PhotonGetS(self)
    @property
    def s_(self):  return PhotonGetSLeft(self)
    
    @x.setter
    def x(self, val):      return PhotonSetX(self, val)
    @y.setter
    def y(self, val):      return PhotonSetY(self, val)
    @z.setter
    def z(self, val):      return PhotonSetZ(self, val)
    @dx.setter
    def dx(self, val):     return PhotonSetDx(self, val)
    @dy.setter
    def dy(self, val):     return PhotonSetDy(self, val)
    @dz.setter
    def dz(self, val):     return PhotonSetDz(self, val)
    @w.setter
    def w(self, val):      return PhotonSetW(self, val)
    @dead.setter
    def dead(self, val):   return PhotonSetDead(self, val)
    @layer.setter
    def layer(self, val):  return PhotonSetLayer(self, val)
    @s.setter
    def s(self, val):      return PhotonSetS(self, val)
    @s_.setter
    def s_(self, val):  return PhotonSetSLeft(self, val)

@njit
def PhotonGetX(self):      return self.x
@njit
def PhotonGetY(self):      return self.y
@njit
def PhotonGetZ(self):      return self.z
@njit
def PhotonGetDx(self):     return self.dx
@njit
def PhotonGetDy(self):     return self.dy
@njit
def PhotonGetDz(self):     return self.dz
@njit
def PhotonGetW(self):      return self.w
@njit
def PhotonGetDead(self):   return self.dead
@njit
def PhotonGetLayer(self):  return self.layer
@njit
def PhotonGetS(self):      return self.s
@njit
def PhotonGetSLeft(self):  return self.s_

@njit
def PhotonSetX(self, val):      self.x = val
@njit
def PhotonSetY(self, val):      self.y = val
@njit
def PhotonSetZ(self, val):      self.z = val
@njit
def PhotonSetDx(self, val):     self.dx = val
@njit
def PhotonSetDy(self, val):     self.dy = val
@njit
def PhotonSetDz(self, val):     self.dz = val
@njit
def PhotonSetW(self, val):      self.w = val
@njit
def PhotonSetDead(self, val):   self.dead = val
@njit
def PhotonSetLayer(self, val):  self.layer = val
@njit
def PhotonSetS(self, val):      self.s = val
@njit
def PhotonSetSLeft(self, val):  self.s_ = val

structref.define_proxy(
    Photon, PhotonType, 
    ["x", "y", "z", "dx", "dy", "dz", "w", "dead", "layer", "s", "s_"]
)
