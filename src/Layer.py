from numba import njit
from numba.core import types
from numba.experimental import structref
from numba.typed import List as NumbaList
import numpy as np

@structref.register
class LayerType(types.StructRef):
    def preprocess_fields(self, fields):
        return tuple((name, types.unliteral(typ)) for name, typ in fields)

class Layer(structref.StructRefProxy):
    def __new__(cls, n, d=0.0, mua=0.0, mus=0.0, g=0.0):
        mut = mua + mus

        # Placeholders
        z0 = 0.0  
        z1 = 0.0
        cosCrit0 = 0.0
        cosCrit1 = 0.0

        return structref.StructRefProxy.__new__(
            cls, float(n), float(d), float(mua), float(mus), float(g), float(mut), z0, z1, cosCrit0, cosCrit1
        )

    @property
    def n(self):         return LayerGetN(self)
    @property
    def d(self):         return LayerGetD(self)
    @property
    def mua(self):       return LayerGetMua(self)
    @property
    def mus(self):       return LayerGetMus(self)
    @property
    def g(self):         return LayerGetG(self)
    @property
    def mut(self):       return LayerGetMut(self)
    @property
    def z0(self):        return LayerGetZ0(self)
    @property
    def z1(self):        return LayerGetZ1(self)
    @property
    def cosCrit0(self):  return LayerGetCosCrit0(self)
    @property
    def cosCrit1(self):  return LayerGetCosCrit1(self)

    @z0.setter
    def z0(self, val):        LayerSetZ0(self, float(val))
    @z1.setter
    def z1(self, val):        LayerSetZ1(self, float(val))
    @cosCrit0.setter
    def cosCrit0(self, val):  LayerSetCosCrit0(self, float(val))
    @cosCrit1.setter
    def cosCrit1(self, val):  LayerSetCosCrit1(self, float(val))

structref.define_proxy(
    Layer, LayerType, 
    ["n", "d", "mua", "mus", "g", "mut", "z0", "z1", "cosCrit0", "cosCrit1"],
)

# --- Supporting Functions ---

def buildLayers(simuParams):
    layers = [Layer(**params) for params in simuParams['layers']]

    z = 0.0
    for i in range(len(layers)-1):
        layers[i].z0 = z
        z += layers[i].d
        layers[i].z1 = z

        n1 = layers[i].n
        if i != 0:
            n2 = layers[i-1].n
            cosCrit0 = np.sqrt(1.0 - n2**2 / n1**2) if n1 > n2 else 0.0
            layers[i].cosCrit0 = cosCrit0
        if i != len(layers) - 1:
            n2 = layers[i+1].n
            cosCrit1 = np.sqrt(1.0 - n2**2 / n1**2) if n1 > n2 else 0.0
            layers[i].cosCrit1 = cosCrit1

    return NumbaList(layers)

# --- Njit Compiled ---
@njit
def LayerGetN(self):         return self.n
@njit        
def LayerGetD(self):         return self.d
@njit
def LayerGetMua(self):       return self.mua
@njit
def LayerGetMus(self):       return self.mus
@njit
def LayerGetG(self):         return self.g
@njit
def LayerGetMut(self):       return self.mut
@njit
def LayerGetZ0(self):        return self.z0
@njit
def LayerGetZ1(self):        return self.z1
@njit
def LayerGetCosCrit0(self):  return self.cosCrit0
@njit
def LayerGetCosCrit1(self):  return self.cosCrit1

@njit
def LayerSetZ0(self, val):        self.z0 = val
@njit
def LayerSetZ1(self, val):        self.z1 = val
@njit
def LayerSetCosCrit0(self, val):  self.cosCrit0 = val
@njit
def LayerSetCosCrit1(self, val):  self.cosCrit1 = val
