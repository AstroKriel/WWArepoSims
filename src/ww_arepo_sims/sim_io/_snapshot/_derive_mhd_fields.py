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
    Combined MHD quantities requiring both thermal and magnetic fields.

    All properties operate on all N cells; use for selection and histograms,
    not on the slicing path. Resolves `thermal_pressure` and `magnetic_energy_density`
    from `_DeriveThermalFields` and `_DeriveMagneticFields` via MRO.
    """

    @property
    def plasma_beta(
        self,
    ) -> NDArray[numpy.float32]:
        """
        Thermal-to-magnetic pressure ratio; shape (N,), dimensionless.

        `beta = thermal_pressure / magnetic_pressure`. Returns `inf` where `|b| = 0`.
        """
        thermal_pressure = self.thermal_pressure  # pyright: ignore[reportAttributeAccessIssue]
        magnetic_pressure = self.magnetic_energy_density  # pyright: ignore[reportAttributeAccessIssue]
        with numpy.errstate(
                divide="ignore",
                invalid="ignore",
        ):
            return (thermal_pressure / magnetic_pressure).astype(numpy.float32)

    @property
    def alfven_speed(
        self,
    ) -> NDArray[numpy.float32]:
        """
        Alfven speed `v_A = |b| / sqrt(4 pi density)`; shape (N,), cm s^-1.

        Returns `inf` where `density = 0`.
        """
        magnetic_field_magnitude = self.magnetic_field_magnitude  # pyright: ignore[reportAttributeAccessIssue]
        density = self.density  # pyright: ignore[reportAttributeAccessIssue]
        with numpy.errstate(
                divide="ignore",
                invalid="ignore",
        ):
            return (magnetic_field_magnitude / numpy.sqrt(4.0 * numpy.pi * density)).astype(numpy.float32)


## } MODULE
