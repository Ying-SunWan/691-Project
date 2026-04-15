from __future__ import annotations
from numba import njit
from numba.core import types
from numba.experimental import structref
import numpy as np

@njit
def makePhotonIsotropic(Rsp, x=0.0, y=0.0, z=0.0, dx=0.0, dy=0.0, dz=1.0) -> Photon:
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
        sLeft = 0.0,
    )
    return photon

def makePhotonGaussian(Rsp: float, beam_profile) -> Photon:
    r = beam_profile.radius
    zeta1 = np.random.random()
    x = r * np.sqrt(-np.log(zeta1))
    
    w0 = beam_profile.w0
    zFocus = beam_profile.zFocus
    zeta2 = np.random.random()
    xFocus = w0 * np.sqrt(-np.log(zeta2))
    denom = np.sqrt((x-xFocus)**2 + zFocus**2)
    sinTheta = -(x - xFocus) / denom
    cosTheta = zFocus / denom

    return Photon(
        x = x,
        y = 0.0,
        z = 0.0,
        dx = sinTheta,
        dy = 0.0,
        dz = cosTheta,
        w = 1 - Rsp,
        dead = False,
        layer = 1,
        s = 0.0,
        sLeft = 0.0,
    )

@structref.register
class PhotonType(types.StructRef):
    def preprocess_fields(self, fields):
        return tuple((name, types.unliteral(typ)) for name, typ in fields)

class Photon(structref.StructRefProxy):
    def __new__(cls, x, y, z, dx, dy, dz, w, dead, layer, s, sLeft):
        return structref.StructRefProxy.__new__(
            cls, x, y, z, dx, dy, dz, w, dead, layer, s, sLeft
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
    def sLeft(self):  return PhotonGetSLeft(self)
    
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
    @sLeft.setter
    def sLeft(self, val):  return PhotonSetSLeft(self, val)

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
def PhotonGetSLeft(self):  return self.sLeft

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
def PhotonSetSLeft(self, val):  self.sLeft = val

structref.define_proxy(
    Photon, PhotonType, 
    ["x", "y", "z", "dx", "dy", "dz", "w", "dead", "layer", "s", "sLeft"]
)