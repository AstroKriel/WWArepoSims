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
    Scalar magnetic quantities derived from the magnetic field vector.

    All properties operate on all N cells; use for selection and histograms,
    not on the slicing path.
    """

    @property
    def magnetic_field_magnitude(self) -> NDArray[numpy.float32]:
        """Magnetic field magnitude `|B|`; shape (N,), Gauss."""
        B: NDArray[numpy.float32] = self.magnetic_field  # type: ignore[attr-defined]
        return numpy.linalg.norm(B, axis=1).astype(numpy.float32)

    @property
    def magnetic_energy_density(self) -> NDArray[numpy.float32]:
        """
        Magnetic energy density `B^2 / (8 pi)`; shape (N,), erg cm^-3.

        Equal to magnetic pressure in CGS.
        """
        B: NDArray[numpy.float32] = self.magnetic_field  # type: ignore[attr-defined]
        B_sq = numpy.sum(B ** 2, axis=1)
        return (B_sq / (8.0 * numpy.pi)).astype(numpy.float32)

## } MODULE
