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
    not on the slicing path. Resolves `thermal_pressure_sarray` and
    `magnetic_energy_density_sarray` from `_DeriveThermalFields` and
    `_DeriveMagneticFields` via MRO.
    """

    @property
    def plasma_beta_sarray(
        self,
    ) -> NDArray[numpy.float32]:
        """
        Thermal-to-magnetic pressure ratio; shape (N,), dimensionless.

        `beta = thermal_pressure / magnetic_pressure`. Returns `inf` where `|b| = 0`.
        """
        thermal_pressure_sarray = self.thermal_pressure_sarray  # pyright: ignore[reportAttributeAccessIssue]
        magnetic_pressure_sarray = self.magnetic_energy_density_sarray  # pyright: ignore[reportAttributeAccessIssue]
        with numpy.errstate(divide="ignore", invalid="ignore"):
            return (thermal_pressure_sarray / magnetic_pressure_sarray).astype(numpy.float32)

    @property
    def alfven_speed_sarray(
        self,
    ) -> NDArray[numpy.float32]:
        """
        Alfven speed `v_A = |b| / sqrt(4 pi density)`; shape (N,), cm s^-1.

        Returns `inf` where `density = 0`.
        """
        magnetic_field_magnitude_sarray = self.magnetic_field_magnitude_sarray  # pyright: ignore[reportAttributeAccessIssue]
        density_sarray = self.density_sarray  # pyright: ignore[reportAttributeAccessIssue]
        with numpy.errstate(divide="ignore", invalid="ignore"):
            return (
                magnetic_field_magnitude_sarray / numpy.sqrt(4.0 * numpy.pi * density_sarray)
            ).astype(numpy.float32)

## } MODULE
