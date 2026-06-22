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
    def magnetic_field_magnitude_sfield(
        self,
    ) -> NDArray[numpy.float32]:
        """Magnetic field magnitude `|b|`; shape (N,), Gauss."""
        magnetic_vfield = self.magnetic_vfield  # pyright: ignore[reportAttributeAccessIssue]
        return numpy.linalg.norm(magnetic_vfield, axis=1).astype(numpy.float32)

    @property
    def magnetic_energy_density_sfield(
        self,
    ) -> NDArray[numpy.float32]:
        """
        Magnetic energy density `b^2 / (8 pi)`; shape (N,), erg cm^-3.

        Equal to magnetic pressure in CGS.
        """
        magnetic_vfield = self.magnetic_vfield  # pyright: ignore[reportAttributeAccessIssue]
        b_magnitude_sq = numpy.sum(magnetic_vfield**2, axis=1)
        return (b_magnitude_sq / (8.0 * numpy.pi)).astype(numpy.float32)

## } MODULE
