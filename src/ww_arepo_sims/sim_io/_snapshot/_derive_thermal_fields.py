## { MODULE

##
## === DEPENDENCIES
##

## third-party
import numpy
from numpy.typing import NDArray

##
## === CONSTANTS
##

_GAMMA           = 5.0 / 3.0
_MU              = 0.6           # fully ionised solar-metallicity gas
_M_PROTON_G      = 1.6726219e-24
_K_BOLTZMANN_CGS = 1.380649e-16

_TEMPERATURE_CONVERSION_FACTOR = float((_GAMMA - 1.0) * _MU * _M_PROTON_G / _K_BOLTZMANN_CGS)

##
## === MIXIN
##


class _DeriveThermalFields:
    """
    Thermal fields derived from density and specific internal energy.

    Assumes fully ionised gas with a fixed mean molecular weight `mu = 0.6`.
    All properties operate on all N cells; use for selection and histograms,
    not on the slicing path.
    """

    @property
    def temperature(self) -> NDArray[numpy.float32]:
        """
        Gas temperature; shape (N,), K.

        `temperature = (gamma - 1) * mu * m_p * internal_energy / k_B`
        """
        internal_energy: NDArray[numpy.float32] = self.internal_energy  # type: ignore[attr-defined]
        return (_TEMPERATURE_CONVERSION_FACTOR * internal_energy).astype(numpy.float32)

    @property
    def thermal_pressure(self) -> NDArray[numpy.float32]:
        """
        Thermal pressure; shape (N,), dyn cm^-2.

        `thermal_pressure = (gamma - 1) * density * internal_energy`
        """
        density:          NDArray[numpy.float32] = self.density          # type: ignore[attr-defined]
        internal_energy:  NDArray[numpy.float32] = self.internal_energy  # type: ignore[attr-defined]
        return ((_GAMMA - 1.0) * density * internal_energy).astype(numpy.float32)

## } MODULE
