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

_MEAN_MOLECULAR_WEIGHT = 0.6    # fully ionised solar-metallicity gas
_GAMMA                 = 5.0 / 3.0
_K_BOLTZMANN_CGS       = 1.380649e-16   # erg K^-1
_M_PROTON_CGS          = 1.6726219e-24  # g


class _DeriveThermalFields:
    """
    Mixin: temperature and thermal pressure derived from density and internal energy.

    Assumes fully ionised gas (mu = 0.6). Implement using data from `SnapshotProtocol`.
    """

    @property
    def temperature(self) -> NDArray[numpy.float32]:
        """
        Gas temperature, K; shape (N,).

        T = (gamma - 1) * mu * m_p * u / k_B
        where u is the specific internal energy in erg g^-1.
        """
        raise NotImplementedError

    @property
    def thermal_pressure(self) -> NDArray[numpy.float32]:
        """
        Thermal pressure, dyn cm^-2; shape (N,).

        P = (gamma - 1) * rho * u
        """
        raise NotImplementedError

## } MODULE
