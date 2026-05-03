import numpy as np
from numba import njit
from numba.core import types
from numba.experimental import structref

@structref.register
class GridType(types.StructRef):
    def preprocess_fields(self, fields):
        return tuple((name, types.unliteral(typ)) for name, typ in fields)

class Grid(structref.StructRefProxy):
    def __new__(cls, Nr, Nz, Na, dr, dz):
        Nr = np.int64(Nr)
        Nz = np.int64(Nz)
        Na = np.int64(Na)
        dr = float(dr)
        dz = float(dz)
        da = 0.5 * np.pi / Na

        ir = np.arange(Nr, dtype=np.float64)
        ia = np.arange(Na, dtype=np.float64)
        iz = np.arange(Nz, dtype=np.float64)

        r = ((ir + 0.5) + 1 / (12 * (ir + 0.5))) * dr
        a = (ia + 0.5) * da + (1 - 0.5 * da / np.tan(ia + 0.5)) / np.tan((ia + 0.5) * da)
        z = (iz + 0.5) * dz
        
        darea = 2.0 * np.pi * (ir + 0.5) * dr**2
        domega = 2.0 * np.pi * np.sin((ia + 0.5) * da) * da

        return structref.StructRefProxy.__new__(
            cls, Nr, Nz, Na, dr, dz, da, iz, r, a, z, darea, domega,
        )

    @property
    def Nr(self):     return Grid_get_Nr(self)
    @property
    def Nz(self):     return Grid_get_Nz(self)
    @property
    def Na(self):     return Grid_get_Na(self)
    @property
    def dr(self):     return Grid_get_dr(self)
    @property
    def dz(self):     return Grid_get_dz(self)
    @property
    def da(self):     return Grid_get_da(self)
    @property
    def iz(self):     return Grid_get_iz(self)
    @property
    def r(self):      return Grid_get_r(self)
    @property
    def a(self):      return Grid_get_a(self)
    @property
    def z(self):      return Grid_get_z(self)
    @property
    def darea(self):  return Grid_get_darea(self)
    @property
    def domega(self): return Grid_get_domega(self)

@njit
def Grid_get_Nr(self):     return self.Nr
@njit
def Grid_get_Nz(self):     return self.Nz
@njit
def Grid_get_Na(self):     return self.Na
@njit
def Grid_get_dr(self):     return self.dr
@njit
def Grid_get_dz(self):     return self.dz
@njit
def Grid_get_da(self):     return self.da
@njit
def Grid_get_iz(self):     return self.iz
@njit
def Grid_get_r(self):      return self.r
@njit
def Grid_get_a(self):      return self.a
@njit
def Grid_get_z(self):      return self.z
@njit
def Grid_get_darea(self):  return self.darea
@njit
def Grid_get_domega(self): return self.domega

structref.define_proxy(
    Grid, GridType,
    ["Nr", "Nz", "Na", "dr", "dz", "da", "iz", "r", "a", "z", "darea", "domega"],
)
