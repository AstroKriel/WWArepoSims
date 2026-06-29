## { MODULE

##
## === DEPENDENCIES
##

## third-party
import numpy
import paicos
from numpy.typing import NDArray

## personal (local)
from jormi.ww_io import manage_log

## local
from ww_arepo_sims.sim_io.load_catalogue import HaloProperties
from ww_arepo_sims.sim_io.load_snapshot import ArepoSnapshot

##
## === CONSTANTS
##

_GAMMA = 5.0 / 3.0
_MU = 0.6
_M_PROTON_G = 1.6726219e-24
_K_BOLTZMANN_CGS = 1.380649e-16
_TEMPERATURE_CONVERSION_FACTOR = float((_GAMMA - 1.0) * _MU * _M_PROTON_G / _K_BOLTZMANN_CGS)

##
## === SLICER
##


class GalaxySlicer:
    """
    Face-on or edge-on slicer centred on the galaxy.

    Wraps a constructed `paicos.Slicer` and exposes individual `slice_*` methods
    for primitive fields and `compute_*` methods for derived 2D quantities. Results
    are cached per-field so repeated calls do not re-run the Voronoi slicer.

    Must be used while the parent `ArepoSnapshot` context is open. All methods
    return plain `numpy.float32` arrays in physical units.
    """

    def __init__(
        self,
        *,
        paicos_slicer: paicos.Slicer,
        bulk_velocity_kms: NDArray[numpy.float32],
        snapshot_number: int,
        is_face_on: bool,
        extent_kpc: NDArray[numpy.float64],
    ) -> None:
        self._slicer = paicos_slicer
        self._bulk_velocity_kms = bulk_velocity_kms
        self._snapshot_number = snapshot_number
        self._is_face_on = is_face_on
        self._extent_kpc = extent_kpc
        self._cache: dict[str, NDArray] = {}

    @property
    def snapshot_number(
        self,
    ) -> int:
        return self._snapshot_number

    @property
    def is_face_on(
        self,
    ) -> bool:
        return self._is_face_on

    @property
    def extent_kpc(
        self,
    ) -> NDArray[numpy.float64]:
        """Field-of-view bounds `(x_min, x_max, y_min, y_max)`, physical kpc."""
        return self._extent_kpc

    ##
    ## --- primitives
    ##

    def slice_density_sarray(
        self,
    ) -> NDArray[numpy.float32]:
        """Volume-weighted density slice; shape (npix_y, npix_x), g cm^-3."""
        if "density_sarray" not in self._cache:
            self._cache["density_sarray"] = (
                self._slicer.slice_variable("0_Density").to_physical.to("g cm^-3").value.astype(
                    numpy.float32
                )
            )
        return self._cache["density_sarray"]

    def slice_internal_energy_sarray(
        self,
    ) -> NDArray[numpy.float32]:
        """Volume-weighted specific internal energy slice; shape (npix_y, npix_x), erg g^-1."""
        if "internal_energy_sarray" not in self._cache:
            self._cache["internal_energy_sarray"] = (
                self._slicer.slice_variable("0_InternalEnergy").to_physical.to("erg g^-1").value.astype(
                    numpy.float32
                )
            )
        return self._cache["internal_energy_sarray"]

    def slice_magnetic_varray(
        self,
    ) -> NDArray[numpy.float32]:
        """Volume-weighted magnetic field slice; shape (npix_y, npix_x, 3), Gauss."""
        if "magnetic_varray" not in self._cache:
            self._cache["magnetic_varray"] = (
                self._slicer.slice_variable("0_MagneticField").to_physical.to("gauss").value.astype(
                    numpy.float32
                )
            )
        return self._cache["magnetic_varray"]

    def slice_velocity_varray(
        self,
    ) -> NDArray[numpy.float32]:
        """
        Volume-weighted velocity slice in the galaxy frame; shape (npix_y, npix_x, 3), km s^-1.

        Subhalo bulk velocity is subtracted so the result shows kinematics relative to
        the galaxy centre of mass.
        """
        if "velocity_varray" not in self._cache:
            velocity_raw = (self._slicer.slice_variable("0_Velocities").to_physical.to("km s^-1").value)
            self._cache["velocity_varray"] = (
                (velocity_raw -
                 self._bulk_velocity_kms[numpy.newaxis, numpy.newaxis, :]).astype(numpy.float32)
            )
        return self._cache["velocity_varray"]

    ##
    ## --- derived
    ##

    def compute_temperature_sarray(
        self,
    ) -> NDArray[numpy.float32]:
        """Temperature from sliced internal energy; shape (npix_y, npix_x), K."""
        return (_TEMPERATURE_CONVERSION_FACTOR * self.slice_internal_energy_sarray()).astype(numpy.float32)

    def compute_thermal_pressure_sarray(
        self,
    ) -> NDArray[numpy.float32]:
        """Thermal pressure `(gamma - 1) * rho * u`; shape (npix_y, npix_x), dyn cm^-2."""
        return ((_GAMMA - 1.0) * self.slice_density_sarray() * self.slice_internal_energy_sarray()).astype(numpy.float32)

    def compute_magnetic_field_magnitude_sarray(
        self,
    ) -> NDArray[numpy.float32]:
        """Magnetic field magnitude `|b|`; shape (npix_y, npix_x), Gauss."""
        return numpy.linalg.norm(self.slice_magnetic_varray(), axis=-1).astype(numpy.float32)

    def compute_magnetic_energy_density_sarray(
        self,
    ) -> NDArray[numpy.float32]:
        """Magnetic energy density `b^2 / (8 pi)`; shape (npix_y, npix_x), erg cm^-3."""
        b_magnitude_sq = numpy.sum(self.slice_magnetic_varray()**2, axis=-1)
        return (b_magnitude_sq / (8.0 * numpy.pi)).astype(numpy.float32)

    def compute_plasma_beta_sarray(
        self,
    ) -> NDArray[numpy.float32]:
        """Thermal-to-magnetic pressure ratio; shape (npix_y, npix_x), dimensionless."""
        with numpy.errstate(
                divide="ignore",
                invalid="ignore",
        ):
            return (self.compute_thermal_pressure_sarray() /
                    self.compute_magnetic_energy_density_sarray()).astype(numpy.float32)


##
## === FUNCTIONS
##


def make_galaxy_slicer(
    snapshot: ArepoSnapshot,
    *,
    halo_properties: HaloProperties,
    is_face_on: bool = True,
    width_r200c: float = 0.5,
    aspect: float = 2.0,
    npix: int = 512,
) -> GalaxySlicer:
    """
    Build a `GalaxySlicer` centred on the galaxy.

    Computes the disc orientation, constructs a `paicos.Slicer` for the field of view,
    and returns a `GalaxySlicer` ready to slice primitive fields and compute derived
    quantities on demand. The returned slicer must be used while `snapshot` is still
    in context.

    Parameters
    ---
    - `snapshot`:
        Open `ArepoSnapshot` instance.

    - `halo_properties`:
        Galaxy-frame reference from `load_catalogue.load_halo_properties`.

    - `is_face_on`:
        `True` for a face-on view along the angular momentum; `False` for edge-on.

    - `width_r200c`:
        Half-height of the field of view as a fraction of R200c.

    - `aspect`:
        Width-to-height ratio; default 2.0.

    - `npix`:
        Pixel resolution along the shorter (height) axis.
    """
    paicos_snapshot = snapshot._require_open()  # pyright: ignore[reportAttributeAccessIssue]
    manage_log.log_task(text="computing disc orientation")
    orientation = snapshot.compute_disc_orientation(
        halo_properties=halo_properties,
        is_face_on=is_face_on,
    )
    manage_log.log_task(text="building slicer")
    r200c_comoving = paicos_snapshot.Cat.Group["Group_R_Crit200"][0]
    half_height = width_r200c * r200c_comoving
    half_width = aspect * half_height
    widths = numpy.array(
        [
            float(half_width.value) * 2.0,
            float(half_height.value) * 2.0,
            0.0,
        ]
    ) * half_height.uq
    centre_comoving = paicos_snapshot.Cat.Sub["SubhaloPos"][0]
    paicos_slicer = paicos.Slicer(paicos_snapshot, centre_comoving, widths, orientation, npix=npix)
    extent_kpc = paicos_slicer.centered_extent.to("kpc").to_physical.value.astype(numpy.float64)
    bulk_velocity_kms = (
        paicos_snapshot.Cat.Sub["SubhaloVel"][0].to_physical.to("km s^-1").value.astype(numpy.float32)
    )

    return GalaxySlicer(
        paicos_slicer=paicos_slicer,
        bulk_velocity_kms=bulk_velocity_kms,
        snapshot_number=snapshot.snapshot_number,
        is_face_on=is_face_on,
        extent_kpc=extent_kpc,
    )


## } MODULE
