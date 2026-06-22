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
    def plasma_beta(self) -> NDArray[numpy.float32]:
        """
        Thermal-to-magnetic pressure ratio; shape (N,), dimensionless.

        `beta = P_th / P_mag`. Cells with zero magnetic field return `inf`.
        """
        P_th:  NDArray[numpy.float32] = self.thermal_pressure     # type: ignore[attr-defined]
        P_mag: NDArray[numpy.float32] = self.magnetic_energy_density  # type: ignore[attr-defined]
        with numpy.errstate(divide="ignore", invalid="ignore"):
            return (P_th / P_mag).astype(numpy.float32)

    @property
    def alfven_speed(self) -> NDArray[numpy.float32]:
        """
        Alfven speed `v_A = |B| / sqrt(4 pi rho)`; shape (N,), cm s^-1.

        Cells with zero density return `inf`.
        """
        B_mag: NDArray[numpy.float32] = self.magnetic_field_magnitude  # type: ignore[attr-defined]
        rho:   NDArray[numpy.float32] = self.density                   # type: ignore[attr-defined]
        with numpy.errstate(divide="ignore", invalid="ignore"):
            return (B_mag / numpy.sqrt(4.0 * numpy.pi * rho)).astype(numpy.float32)

## } MODULE
