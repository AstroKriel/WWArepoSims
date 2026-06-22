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


class _DeriveMagneticFields:
    """
    Mixin: scalar magnetic quantities derived from the magnetic field vector.

    Expects `magnetic_field` as per `SnapshotProtocol`.
    """

    @property
    def magnetic_field_magnitude(self) -> NDArray[numpy.float32]:
        """
        |B|, Gauss; shape (N,).
        """
        raise NotImplementedError

    @property
    def magnetic_energy_density(self) -> NDArray[numpy.float32]:
        """
        B^2 / (8 pi), erg cm^-3; shape (N,).
        """
        raise NotImplementedError

    @property
    def magnetic_pressure(self) -> NDArray[numpy.float32]:
        """
        Magnetic pressure B^2 / (8 pi), dyn cm^-2; shape (N,). Alias for `magnetic_energy_density`.
        """
        raise NotImplementedError

## } MODULE
