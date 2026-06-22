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
    not on the slicing path. Resolves `thermal_pressure_sfield` and
    `magnetic_energy_density_sfield` from `_DeriveThermalFields` and
    `_DeriveMagneticFields` via MRO.
    """

    @property
    def plasma_beta_sfield(
        self,
    ) -> NDArray[numpy.float32]:
        """
        Thermal-to-magnetic pressure ratio; shape (N,), dimensionless.

        `beta = thermal_pressure / magnetic_pressure`. Returns `inf` where `|b| = 0`.
        """
        thermal_pressure_sfield = self.thermal_pressure_sfield  # pyright: ignore[reportAttributeAccessIssue]
        magnetic_pressure_sfield = self.magnetic_energy_density_sfield  # pyright: ignore[reportAttributeAccessIssue]
        with numpy.errstate(divide="ignore", invalid="ignore"):
            return (thermal_pressure_sfield / magnetic_pressure_sfield).astype(numpy.float32)

    @property
    def alfven_speed_sfield(
        self,
    ) -> NDArray[numpy.float32]:
        """
        Alfven speed `v_A = |b| / sqrt(4 pi density)`; shape (N,), cm s^-1.

        Returns `inf` where `density = 0`.
        """
        magnetic_field_magnitude_sfield = self.magnetic_field_magnitude_sfield  # pyright: ignore[reportAttributeAccessIssue]
        density_sfield = self.density_sfield  # pyright: ignore[reportAttributeAccessIssue]
        with numpy.errstate(divide="ignore", invalid="ignore"):
            return (
                magnetic_field_magnitude_sfield / numpy.sqrt(4.0 * numpy.pi * density_sfield)
            ).astype(numpy.float32)

## } MODULE
