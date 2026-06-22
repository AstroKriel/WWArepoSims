## { MODULE

##
## === DEPENDENCIES
##

## third-party
import numpy
from numpy.typing import NDArray

##
## === MIXIN
##


class _DeriveMHDFields:
    """
    Mixin: combined MHD quantities that require both thermal and magnetic fields.

    Expects `thermal_pressure` and `magnetic_pressure` from `_DeriveThermalFields`
    and `_DeriveMagneticFields` (resolved via MRO).
    """

    @property
    def plasma_beta(self) -> NDArray[numpy.float32]:
        """
        Thermal-to-magnetic pressure ratio, dimensionless; shape (N,).

        beta = P_th / P_mag = 8 pi P_th / B^2
        """
        raise NotImplementedError

    @property
    def alfven_speed(self) -> NDArray[numpy.float32]:
        """
        Alfven speed, km s^-1; shape (N,).

        v_A = B / sqrt(4 pi rho)
        """
        raise NotImplementedError

## } MODULE
