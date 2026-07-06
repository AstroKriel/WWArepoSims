## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from typing import Any

## third-party
import numpy
import paicos
from numpy.typing import NDArray

## personal (local)
from jormi.ww_fields.fields_2d import (
    domain_models,
    field_models,
    field_operators,
)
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

    Wraps a constructed `paicos.Slicer` and exposes individual `slice_*_sfield`
    methods for primitive fields and `compute_*_sfield` methods for derived
    quantities, each returning a jormi `ScalarField_2D`. Results are cached per
    field so repeated calls do not re-run the Voronoi slicer.

    Must be used while the parent `ArepoSnapshot` context is open.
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
        self._udomain_2d: domain_models.UniformDomain_2D | None = None
        self._sfield_cache: dict[str, field_models.ScalarField_2D] = {}
        self._sliced_vfield_cache: dict[str, field_models.SlicedVectorFields_2D] = {}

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
    ## --- domain
    ##

    def _get_udomain_2d(
        self,
        *,
        resolution: tuple[int, int],
    ) -> domain_models.UniformDomain_2D:
        """
        Return the slice's `UniformDomain_2D`, built once from `extent_kpc` and `resolution`.

        Sliced arrays have shape (npix_height, npix_width): axis 0 is the height/y axis,
        axis 1 is the width/x axis. `domain_bounds` is ordered to match `resolution`
        axis-for-axis, i.e. (y-range, x-range), not the (x-range, y-range) order that
        `jormi.ww_plots.plot_data.AxisBounds` expects; callers converting to a plot's
        `axis_bounds` must swap the pair.
        """
        if self._udomain_2d is None:
            self._udomain_2d = domain_models.UniformDomain_2D(
                periodicity=(False, False),
                resolution=resolution,
                domain_bounds=(
                    (float(self._extent_kpc[2]), float(self._extent_kpc[3])),
                    (float(self._extent_kpc[0]), float(self._extent_kpc[1])),
                ),
            )
        return self._udomain_2d

    ##
    ## --- rotation
    ##

    def _rotate_and_reorder_varray(
        self,
        varray_2d: NDArray[Any],
    ) -> NDArray[numpy.float32]:
        """
        Rotate a (npix_y, npix_x, 3) global-frame vector into the disc-oriented frame.

        The slicer's `orientation.inverse_rotation_matrix` maps global simulation
        components onto (perp_vector1, perp_vector2, normal_vector), i.e. onto the
        slice's own (in-plane, in-plane, out-of-plane) axes. Components are then
        moved to axis 0, giving shape (3, npix_y, npix_x) for `SlicedVectorFields_2D`.
        """
        inverse_rotation_matrix = numpy.asarray(self._slicer.orientation.inverse_rotation_matrix)
        rotated_varray_2d = numpy.einsum("ij,...j->...i", inverse_rotation_matrix, varray_2d)
        return numpy.moveaxis(rotated_varray_2d, -1, 0).astype(numpy.float32)

    ##
    ## --- primitives (scalar)
    ##

    def slice_density_sfield(
        self,
    ) -> field_models.ScalarField_2D:
        """Volume-weighted density slice; g cm^-3."""
        if "density" not in self._sfield_cache:
            sarray_2d = (
                self._slicer.slice_variable("0_Density").to_physical.to("g cm^-3").value.astype(numpy.float32)
            )
            self._sfield_cache["density"] = field_models.ScalarField_2D.from_2d_sarray(
                sarray_2d=sarray_2d,
                udomain_2d=self._get_udomain_2d(resolution=(sarray_2d.shape[0], sarray_2d.shape[1])),
                field_name="density",
                latex_label=r"\rho",
            )
        return self._sfield_cache["density"]

    def slice_internal_energy_sfield(
        self,
    ) -> field_models.ScalarField_2D:
        """Volume-weighted specific internal energy slice; erg g^-1."""
        if "internal_energy" not in self._sfield_cache:
            sarray_2d = (
                self._slicer.slice_variable("0_InternalEnergy").to_physical.to("erg g^-1").value.astype(
                    numpy.float32
                )
            )
            self._sfield_cache["internal_energy"] = field_models.ScalarField_2D.from_2d_sarray(
                sarray_2d=sarray_2d,
                udomain_2d=self._get_udomain_2d(resolution=(sarray_2d.shape[0], sarray_2d.shape[1])),
                field_name="internal_energy",
                latex_label=r"u",
            )
        return self._sfield_cache["internal_energy"]

    ##
    ## --- primitives (vector, rotated and split; internal to this class)
    ##

    def _slice_magnetic_field_sliced_vfield(
        self,
    ) -> field_models.SlicedVectorFields_2D:
        """Volume-weighted magnetic field slice, rotated into the disc frame; gauss."""
        if "magnetic_field_sliced" not in self._sliced_vfield_cache:
            varray_2d = self._slicer.slice_variable("0_MagneticField").to_physical.to("gauss").value
            varray_2d_3comps = self._rotate_and_reorder_varray(varray_2d)
            self._sliced_vfield_cache["magnetic_field_sliced"] = field_models.SlicedVectorFields_2D.from_2d_varray(
                varray_2d=varray_2d_3comps,
                udomain_2d=self._get_udomain_2d(resolution=varray_2d_3comps.shape[1:]),
                field_name="magnetic_field",
                latex_label=r"\vec{b}",
            )
        return self._sliced_vfield_cache["magnetic_field_sliced"]

    def _slice_velocity_sliced_vfield(
        self,
    ) -> field_models.SlicedVectorFields_2D:
        """
        Volume-weighted velocity slice, rotated into the disc frame; km s^-1.

        Subhalo bulk velocity is subtracted so the result shows kinematics relative to
        the galaxy centre of mass.
        """
        if "velocity_sliced" not in self._sliced_vfield_cache:
            velocity_raw = self._slicer.slice_variable("0_Velocities").to_physical.to("km s^-1").value
            velocity_raw = velocity_raw - self._bulk_velocity_kms[numpy.newaxis, numpy.newaxis, :]
            varray_2d_3comps = self._rotate_and_reorder_varray(velocity_raw)
            self._sliced_vfield_cache["velocity_sliced"] = field_models.SlicedVectorFields_2D.from_2d_varray(
                varray_2d=varray_2d_3comps,
                udomain_2d=self._get_udomain_2d(resolution=varray_2d_3comps.shape[1:]),
                field_name="velocity",
                latex_label=r"\vec{v}",
            )
        return self._sliced_vfield_cache["velocity_sliced"]

    ##
    ## --- derived
    ##

    def compute_temperature_sfield(
        self,
    ) -> field_models.ScalarField_2D:
        """Temperature from sliced internal energy; K."""
        internal_energy_sfield = self.slice_internal_energy_sfield()
        sarray_2d = (
            _TEMPERATURE_CONVERSION_FACTOR *
            field_models.extract_2d_sarray(internal_energy_sfield)
        ).astype(numpy.float32)
        return field_models.ScalarField_2D.from_2d_sarray(
            sarray_2d=sarray_2d,
            udomain_2d=internal_energy_sfield.udomain,
            field_name="temperature",
            latex_label=r"T",
        )

    def compute_thermal_pressure_sfield(
        self,
    ) -> field_models.ScalarField_2D:
        """Thermal pressure `(gamma - 1) * rho * u`; dyn cm^-2."""
        density_sfield = self.slice_density_sfield()
        internal_energy_sfield = self.slice_internal_energy_sfield()
        sarray_2d = (
            (_GAMMA - 1.0) * field_models.extract_2d_sarray(density_sfield) *
            field_models.extract_2d_sarray(internal_energy_sfield)
        ).astype(numpy.float32)
        return field_models.ScalarField_2D.from_2d_sarray(
            sarray_2d=sarray_2d,
            udomain_2d=density_sfield.udomain,
            field_name="thermal_pressure",
            latex_label=r"p_\mathrm{th}",
        )

    def compute_magnetic_field_magnitude_sfield(
        self,
    ) -> field_models.ScalarField_2D:
        """Magnetic field magnitude `|b|`, in-plane and out-of-plane combined; gauss."""
        return field_operators.compute_sliced_vfield_magnitude(
            self._slice_magnetic_field_sliced_vfield(),
            field_name="magnetic_field_magnitude",
            latex_label=r"|\vec{b}|",
        )

    def compute_velocity_magnitude_sfield(
        self,
    ) -> field_models.ScalarField_2D:
        """Velocity magnitude `|v|`, in-plane and out-of-plane combined; km s^-1."""
        return field_operators.compute_sliced_vfield_magnitude(
            self._slice_velocity_sliced_vfield(),
            field_name="velocity_magnitude",
            latex_label=r"|\vec{v}|",
        )

    def compute_magnetic_energy_density_sfield(
        self,
    ) -> field_models.ScalarField_2D:
        """Magnetic energy density `b^2 / (8 pi)`; erg cm^-3."""
        magnitude_sfield = self.compute_magnetic_field_magnitude_sfield()
        sarray_2d = (
            field_models.extract_2d_sarray(magnitude_sfield)**2 / (8.0 * numpy.pi)
        ).astype(numpy.float32)
        return field_models.ScalarField_2D.from_2d_sarray(
            sarray_2d=sarray_2d,
            udomain_2d=magnitude_sfield.udomain,
            field_name="magnetic_energy_density",
            latex_label=r"E_\mathrm{mag}",
        )

    def compute_plasma_beta_sfield(
        self,
    ) -> field_models.ScalarField_2D:
        """Thermal-to-magnetic pressure ratio; dimensionless."""
        thermal_pressure_sfield = self.compute_thermal_pressure_sfield()
        magnetic_energy_density_sfield = self.compute_magnetic_energy_density_sfield()
        with numpy.errstate(
                divide="ignore",
                invalid="ignore",
        ):
            sarray_2d = (
                field_models.extract_2d_sarray(thermal_pressure_sfield) /
                field_models.extract_2d_sarray(magnetic_energy_density_sfield)
            ).astype(numpy.float32)
        return field_models.ScalarField_2D.from_2d_sarray(
            sarray_2d=sarray_2d,
            udomain_2d=thermal_pressure_sfield.udomain,
            field_name="plasma_beta",
            latex_label=r"\beta",
        )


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
