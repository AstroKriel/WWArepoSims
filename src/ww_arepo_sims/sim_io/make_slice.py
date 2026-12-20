## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from typing import Any

## third-party
import numpy
import paicos
from numpy.typing import NDArray

## personal (local)
from huginn import manage_log
from jormi.ww_fields.point_cloud.fields_3d import field_models as _pointcloud_field_models
from jormi.ww_fields.uniform_grid.fields_2d import (
    domain_models,
    field_models,
    field_operators,
)
from jormi.ww_types import bounds_types

## local
from ww_arepo_sims.sim_io.load_catalogue import HaloProperties
from ww_arepo_sims.sim_io.load_snapshot import ArepoSnapshot
from ww_arepo_sims.sim_io.make_region import GalaxyRegion

##
## === CONSTANTS
##

_GAMMA = 5.0 / 3.0
_MU = 0.6
_M_PROTON_G = 1.6726219e-24
_K_BOLTZMANN_CGS = 1.380649e-16
_TEMPERATURE_CONVERSION_FACTOR = float((_GAMMA - 1.0) * _MU * _M_PROTON_G / _K_BOLTZMANN_CGS)

##
## === PAICOS QUANTITIES
##


def _as_paicos_quantity(
    paicos_value: object,
) -> paicos.units.PaicosQuantity:
    """Return a value from the paicos slicer as a quantity with units; paicos gives a bare array when `paicos.settings.use_units` is off."""
    if not isinstance(paicos_value, paicos.units.PaicosQuantity):
        raise TypeError(
            f"expected a paicos quantity with units, got {type(paicos_value).__name__}; keep `paicos.settings.use_units` on.",
        )
    return paicos_value


##
## === DATA TYPES
##


@dataclass(frozen=True)
class WLSDerivedFields_2D:
    """
    A sliced quantity built from the WLS velocity gradient, with its estimated error and unexplained fraction.

    Fields
    ---
    - `sfield_2d`:
        The quantity.

    - `estimated_error_sfield_2d`:
        The estimated error of the quantity: the same contraction applied to the estimated error of
        the gradient, exact since the quantity is linear in the gradient.

    - `unexplained_fraction_sfield_2d`:
        The largest unexplained fraction over the velocity components.
    """

    sfield_2d: field_models.ScalarField_2D
    estimated_error_sfield_2d: field_models.ScalarField_2D
    unexplained_fraction_sfield_2d: field_models.ScalarField_2D

    def __post_init__(
        self,
    ) -> None:
        sfields_2d_by_name = {
            "<sfield_2d>": self.sfield_2d,
            "<estimated_error_sfield_2d>": self.estimated_error_sfield_2d,
            "<unexplained_fraction_sfield_2d>": self.unexplained_fraction_sfield_2d,
        }
        for sfield_2d_name, sfield_2d in sfields_2d_by_name.items():
            field_models.ensure_2d_sfield(
                sfield_2d=sfield_2d,
                param_name=sfield_2d_name,
            )
            domain_is_shared = (sfield_2d.domain == self.sfield_2d.domain)
            if not domain_is_shared:
                raise ValueError(
                    f"{sfield_2d_name}.domain does not match <sfield_2d>.domain.",
                )


##
## === SLICER
##


class GalaxySlicer:
    """
    Face-on or edge-on slicer centred on the galaxy.

    Wraps a constructed `paicos.Slicer` and exposes individual `slice_*_sfield`
    methods for primitive fields and `compute_*_sfield` methods for derived
    quantities, each returning a jormi `ScalarField_2D`. Quantities built from the
    velocity gradient of a `GalaxyRegion` return a `WLSDerivedFields_2D` instead.
    Results are cached per field so repeated calls do not re-run the Voronoi slicer.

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
        self._uniform_grid_domain_2d: domain_models.UniformGridDomain_2D | None = None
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
        """Field-of-view bounds `(x0_min, x0_max, x1_min, x1_max)` in the disc frame, physical kpc."""
        return self._extent_kpc

    ##
    ## --- domain
    ##

    def _get_uniform_grid_domain_2d(
        self,
        *,
        resolution: tuple[int, int],
    ) -> domain_models.UniformGridDomain_2D:
        """
        Return the slice's `UniformGridDomain_2D`, built once from `extent_kpc` and `resolution`.

        Sliced arrays are indexed `[x0, x1]`, as on every jormi uniform grid: array axis 0 runs
        along the disc-frame `x0` axis and array axis 1 along `x1`.
        """
        if self._uniform_grid_domain_2d is None:
            x0_bounds = bounds_types.StrictlyIncreasingBounds(
                lower=float(self._extent_kpc[0]),
                upper=float(self._extent_kpc[1]),
            )
            x1_bounds = bounds_types.StrictlyIncreasingBounds(
                lower=float(self._extent_kpc[2]),
                upper=float(self._extent_kpc[3]),
            )
            self._uniform_grid_domain_2d = domain_models.UniformGridDomain_2D(
                periodicity=(False, False),
                resolution=resolution,
                domain_bounds=(x0_bounds, x1_bounds),
            )
        return self._uniform_grid_domain_2d

    @staticmethod
    def _swap_to_x0_x1_order(
        paicos_array_2d: NDArray[Any],
    ) -> NDArray[Any]:
        """Paicos returns a slice indexed `[x1, x0, ...]`; swap its first two axes to `[x0, x1, ...]`."""
        return numpy.swapaxes(paicos_array_2d, 0, 1)

    ##
    ## --- point-cloud slicing
    ##

    def _compute_pixel_positions_kpc(
        self,
    ) -> NDArray[numpy.float64]:
        """
        Global-frame 3D position of each pixel centre; shape (num_x0_cells, num_x1_cells, 3), kpc.

        Mirrors paicos's own pixel-centre convention (`extent[0] + (i + 0.5) * width / npix`)
        so a custom nearest-cell slice lines up exactly with every paicos-native sliced field.
        `extent_kpc` is already centred (an offset from `center`, not an absolute position), so
        each offset is placed directly along the disc-frame `x0` and `x1` unit vectors.
        """
        ## paicos names the slice axes by their screen role: width runs along x0, height along x1
        num_x0_cells = self._slicer.npix_width
        num_x1_cells = self._slicer.npix_height
        x0_min, x0_max, x1_min, x1_max = self._extent_kpc
        x0_offsets = x0_min + (numpy.arange(num_x0_cells) + 0.5) * (x0_max - x0_min) / num_x0_cells
        x1_offsets = x1_min + (numpy.arange(num_x1_cells) + 0.5) * (x1_max - x1_min) / num_x1_cells
        x0_offset_grid, x1_offset_grid = numpy.meshgrid(
            x0_offsets,
            x1_offsets,
            indexing="ij",
        )
        center_kpc = _as_paicos_quantity(self._slicer.center).to_physical.to("kpc").value
        orientation = self._slicer.orientation
        x0_unit_vector = orientation.cartesian_unit_vectors["x"]
        x1_unit_vector = orientation.cartesian_unit_vectors["y"]
        return (
            center_kpc[numpy.newaxis, numpy.newaxis, :] +
            x0_offset_grid[..., numpy.newaxis] * x0_unit_vector[numpy.newaxis, numpy.newaxis, :] +
            x1_offset_grid[..., numpy.newaxis] * x1_unit_vector[numpy.newaxis, numpy.newaxis, :]
        )

    def _find_nearest_region_cells(
        self,
        *,
        region: GalaxyRegion,
    ) -> NDArray[numpy.intp]:
        """Index of the `region` cell nearest each pixel centre; shape (num_x0_cells, num_x1_cells)."""
        pixel_positions_kpc = self._compute_pixel_positions_kpc()
        num_x0_cells, num_x1_cells, _ = pixel_positions_kpc.shape
        _, nearest_indices = region.pointcloud_domain.neighbor_search.query_nearest(
            query_positions=pixel_positions_kpc.reshape(-1, 3).T,
            num_neighbors=1,
        )
        return nearest_indices[:, 0].reshape(num_x0_cells, num_x1_cells)

    def slice_pointcloud_sarray(
        self,
        *,
        region: GalaxyRegion,
        sarray_pointcloud: NDArray[Any],
    ) -> NDArray[numpy.float32]:
        """
        Nearest-cell-sample a per-cell scalar array from `region` onto this slice's pixel grid.

        `sarray_pointcloud` must be indexed the same way as `region.pointcloud_domain.positions`.
        Unlike paicos-native fields, `region`'s cell selection is independent of this slicer's own
        (much narrower) selection, so this searches `region`'s own cells directly rather than
        reusing paicos's internal nearest-cell index.
        """
        nearest_cell_indices = self._find_nearest_region_cells(region=region)
        return sarray_pointcloud[nearest_cell_indices].astype(numpy.float32)

    def slice_pointcloud_r2tarray(
        self,
        *,
        region: GalaxyRegion,
        r2tarray_pointcloud: NDArray[Any],
    ) -> NDArray[numpy.float32]:
        """
        Nearest-cell-sample a per-cell rank-2 tensor array from `region`, indexed `[j, i, cell]` as in jormi;
        shape (num_x0_cells, num_x1_cells, 3, 3).
        """
        nearest_cell_indices = self._find_nearest_region_cells(region=region)
        sampled_r2tarray = r2tarray_pointcloud[..., nearest_cell_indices]
        ## (3, 3, num_x0_cells, num_x1_cells) -> (num_x0_cells, num_x1_cells, 3, 3)
        sliced_r2tarray = numpy.moveaxis(sampled_r2tarray, (0, 1), (-2, -1))
        return sliced_r2tarray.astype(numpy.float32)

    ##
    ## --- rotation
    ##

    def _rotate_and_reorder_varray(
        self,
        varray_2d: NDArray[Any],
    ) -> NDArray[numpy.float32]:
        """
        Rotate a paicos (num_x1_cells, num_x0_cells, 3) global-frame vector slice into the disc frame.

        The slicer's `orientation.inverse_rotation_matrix` maps global simulation
        components onto the disc-frame `(x0, x1, x2)` axes: `x0` and `x1` in the plane,
        `x2` along its normal. The result is indexed `[component, x0, x1]`, with shape
        (3, num_x0_cells, num_x1_cells), for `SlicedVectorFields_2D`.
        """
        inverse_rotation_matrix = numpy.asarray(self._slicer.orientation.inverse_rotation_matrix)
        x0_x1_ordered_varray_2d = self._swap_to_x0_x1_order(varray_2d)
        rotated_varray_2d = numpy.einsum("ij,...j->...i", inverse_rotation_matrix, x0_x1_ordered_varray_2d)
        return numpy.moveaxis(rotated_varray_2d, -1, 0).astype(numpy.float32)

    ##
    ## --- paicos slicing
    ##

    def _slice_paicos_variable(
        self,
        variable_name: str,
    ) -> paicos.units.PaicosQuantity:
        return _as_paicos_quantity(self._slicer.slice_variable(variable_name))

    ##
    ## --- primitives (scalar)
    ##

    def slice_density_sfield(
        self,
    ) -> field_models.ScalarField_2D:
        """Volume-weighted density slice; g cm^-3."""
        if "density" not in self._sfield_cache:
            paicos_sarray_2d = (
                self._slice_paicos_variable("0_Density").to_physical.to("g cm^-3").value.astype(numpy.float32)
            )
            sarray_2d = self._swap_to_x0_x1_order(paicos_sarray_2d)
            self._sfield_cache["density"] = field_models.ScalarField_2D.from_2d_sarray(
                sarray_2d=sarray_2d,
                uniform_grid_domain_2d=self._get_uniform_grid_domain_2d(resolution=(sarray_2d.shape[0], sarray_2d.shape[1])),
                field_name="density",
                latex_label=r"\rho",
            )
        return self._sfield_cache["density"]

    def slice_internal_energy_sfield(
        self,
    ) -> field_models.ScalarField_2D:
        """Volume-weighted specific internal energy slice; erg g^-1."""
        if "internal_energy" not in self._sfield_cache:
            paicos_sarray_2d = (
                self._slice_paicos_variable("0_InternalEnergy").to_physical.to("erg g^-1").value.astype(
                    numpy.float32
                )
            )
            sarray_2d = self._swap_to_x0_x1_order(paicos_sarray_2d)
            self._sfield_cache["internal_energy"] = field_models.ScalarField_2D.from_2d_sarray(
                sarray_2d=sarray_2d,
                uniform_grid_domain_2d=self._get_uniform_grid_domain_2d(resolution=(sarray_2d.shape[0], sarray_2d.shape[1])),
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
            varray_2d = self._slice_paicos_variable("0_MagneticField").to_physical.to("gauss").value
            varray_2d_3comps = self._rotate_and_reorder_varray(varray_2d)
            self._sliced_vfield_cache["magnetic_field_sliced"] = field_models.SlicedVectorFields_2D.from_2d_varray(
                varray_2d=varray_2d_3comps,
                uniform_grid_domain_2d=self._get_uniform_grid_domain_2d(resolution=varray_2d_3comps.shape[1:]),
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
            velocity_raw = self._slice_paicos_variable("0_Velocities").to_physical.to("km s^-1").value
            velocity_raw = velocity_raw - self._bulk_velocity_kms[numpy.newaxis, numpy.newaxis, :]
            varray_2d_3comps = self._rotate_and_reorder_varray(velocity_raw)
            self._sliced_vfield_cache["velocity_sliced"] = field_models.SlicedVectorFields_2D.from_2d_varray(
                varray_2d=varray_2d_3comps,
                uniform_grid_domain_2d=self._get_uniform_grid_domain_2d(resolution=varray_2d_3comps.shape[1:]),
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
            uniform_grid_domain_2d=internal_energy_sfield.domain,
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
            uniform_grid_domain_2d=density_sfield.domain,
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
            uniform_grid_domain_2d=magnitude_sfield.domain,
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
            uniform_grid_domain_2d=thermal_pressure_sfield.domain,
            field_name="plasma_beta",
            latex_label=r"\beta",
        )

    ##
    ## --- dynamo diagnostics (need a `GalaxyRegion` for the cell-level velocity gradient)
    ##

    def _slice_rotated_r2tarray(
        self,
        *,
        region: GalaxyRegion,
        r2tarray_pointcloud: NDArray[Any],
    ) -> NDArray[numpy.float32]:
        """
        Slice a per-cell rank-2 tensor array onto this plane and rotate it into the disc frame;
        shape (num_x0_cells, num_x1_cells, 3, 3). A rank-2 tensor rotates as `R T R^T`.
        """
        sliced_r2tarray = self.slice_pointcloud_r2tarray(
            region=region,
            r2tarray_pointcloud=r2tarray_pointcloud,
        )
        inverse_rotation_matrix = numpy.asarray(self._slicer.orientation.inverse_rotation_matrix)
        rotated_r2tarray = numpy.einsum(
            "ij,...jk,lk->...il",
            inverse_rotation_matrix,
            sliced_r2tarray,
            inverse_rotation_matrix,
        )
        return rotated_r2tarray.astype(numpy.float32)

    def _slice_velocity_vfield_gradient(
        self,
        *,
        region: GalaxyRegion,
        k_neighbors: int,
    ) -> tuple[NDArray[numpy.float32], NDArray[numpy.float32], NDArray[numpy.float32]]:
        """
        The velocity gradient `d_i v_j` and its estimated error, sliced and rotated into the disc
        frame, each (num_x0_cells, num_x1_cells, 3, 3), km s^-1 kpc^-1; and the largest unexplained
        fraction over the velocity components, sliced, (num_x0_cells, num_x1_cells).
        """
        wls_gradient_fields = region.compute_velocity_vfield_gradient(k_neighbors=k_neighbors)
        grad_r2tarray = _pointcloud_field_models.extract_pointcloud_r2tarray(wls_gradient_fields.grad_r2tfield)
        estimated_error_r2tarray = _pointcloud_field_models.extract_pointcloud_r2tarray(
            wls_gradient_fields.estimated_error_r2tfield,
        )
        unexplained_fraction_varray = _pointcloud_field_models.extract_pointcloud_varray(
            wls_gradient_fields.unexplained_fraction_vfield,
        )
        max_unexplained_fraction_sarray = numpy.max(unexplained_fraction_varray, axis=0)
        rotated_grad_r2tarray = self._slice_rotated_r2tarray(
            region=region,
            r2tarray_pointcloud=grad_r2tarray,
        )
        rotated_estimated_error_r2tarray = self._slice_rotated_r2tarray(
            region=region,
            r2tarray_pointcloud=estimated_error_r2tarray,
        )
        sliced_max_unexplained_fraction_sarray = self.slice_pointcloud_sarray(
            region=region,
            sarray_pointcloud=max_unexplained_fraction_sarray,
        )
        return rotated_grad_r2tarray, rotated_estimated_error_r2tarray, sliced_max_unexplained_fraction_sarray

    def _make_wls_derived_fields(
        self,
        *,
        sarray_2d: NDArray[Any],
        estimated_error_sarray_2d: NDArray[Any],
        unexplained_fraction_sarray_2d: NDArray[Any],
        field_name: str,
        latex_label: str,
    ) -> WLSDerivedFields_2D:
        """Bundle a quantity built from the velocity gradient with its error fields, named after `field_name`."""
        uniform_grid_domain_2d = self._get_uniform_grid_domain_2d(resolution=sarray_2d.shape)
        sfield_2d = field_models.ScalarField_2D.from_2d_sarray(
            sarray_2d=sarray_2d,
            uniform_grid_domain_2d=uniform_grid_domain_2d,
            field_name=field_name,
            latex_label=latex_label,
        )
        estimated_error_sfield_2d = field_models.ScalarField_2D.from_2d_sarray(
            sarray_2d=estimated_error_sarray_2d,
            uniform_grid_domain_2d=uniform_grid_domain_2d,
            field_name=f"estimated_error_{field_name}",
            latex_label=rf"\mathrm{{estimated\ error}}\big[{latex_label}\big]",
        )
        unexplained_fraction_sfield_2d = field_models.ScalarField_2D.from_2d_sarray(
            sarray_2d=unexplained_fraction_sarray_2d,
            uniform_grid_domain_2d=uniform_grid_domain_2d,
            field_name=f"unexplained_fraction_{field_name}",
            latex_label=r"\max_j \mathrm{unexplained\ fraction}\big[\nabla v_j\big]",
        )
        wls_derived_fields = WLSDerivedFields_2D(
            sfield_2d=sfield_2d,
            estimated_error_sfield_2d=estimated_error_sfield_2d,
            unexplained_fraction_sfield_2d=unexplained_fraction_sfield_2d,
        )
        return wls_derived_fields

    def compute_velocity_vfield_divergence(
        self,
        *,
        region: GalaxyRegion,
        k_neighbors: int = 20,
    ) -> WLSDerivedFields_2D:
        """Velocity divergence `d_i v_i` from the WLS gradient on `region`'s cells, with its error fields; km s^-1 kpc^-1."""
        grad_r2tarray, estimated_error_r2tarray, unexplained_fraction_sarray_2d = self._slice_velocity_vfield_gradient(
            region=region,
            k_neighbors=k_neighbors,
        )
        sarray_2d = numpy.einsum("...ii->...", grad_r2tarray)
        estimated_error_sarray_2d = numpy.einsum("...ii->...", estimated_error_r2tarray)
        wls_derived_fields = self._make_wls_derived_fields(
            sarray_2d=sarray_2d,
            estimated_error_sarray_2d=estimated_error_sarray_2d,
            unexplained_fraction_sarray_2d=unexplained_fraction_sarray_2d,
            field_name="velocity_divergence",
            latex_label=r"\nabla\cdot\vec{v}",
        )
        return wls_derived_fields

    def compute_stretching_term_fields(
        self,
        *,
        region: GalaxyRegion,
        k_neighbors: int = 20,
    ) -> WLSDerivedFields_2D:
        """Dynamo stretching term `t_i t_j d_i v_j` (`t` = unit magnetic field vector), with its error fields; km s^-1 kpc^-1."""
        grad_r2tarray, estimated_error_r2tarray, unexplained_fraction_sarray_2d = self._slice_velocity_vfield_gradient(
            region=region,
            k_neighbors=k_neighbors,
        )
        b_sliced = self._slice_magnetic_field_sliced_vfield()
        b_inplane = field_models.extract_2d_varray(b_sliced.inplane_vfield_2d)
        b_outofplane = field_models.extract_2d_sarray(b_sliced.outofplane_sfield_2d)
        b_full = numpy.moveaxis(
            numpy.concatenate([b_inplane, b_outofplane[numpy.newaxis, :, :]], axis=0),
            0,
            -1,
        )
        b_magnitude = numpy.linalg.norm(b_full, axis=-1)
        with numpy.errstate(
                divide="ignore",
                invalid="ignore",
        ):
            unit_b = b_full / b_magnitude[..., numpy.newaxis]
        sarray_2d = numpy.einsum(
            "...i,...j,...ij->...",
            unit_b,
            unit_b,
            grad_r2tarray,
        ).astype(numpy.float32)
        estimated_error_sarray_2d = numpy.einsum(
            "...i,...j,...ij->...",
            unit_b,
            unit_b,
            estimated_error_r2tarray,
        ).astype(numpy.float32)
        wls_derived_fields = self._make_wls_derived_fields(
            sarray_2d=sarray_2d,
            estimated_error_sarray_2d=estimated_error_sarray_2d,
            unexplained_fraction_sarray_2d=unexplained_fraction_sarray_2d,
            field_name="stretching_term",
            latex_label=r"t_i t_j \partial_i v_j",
        )
        return wls_derived_fields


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
        Half-length of the field of view along `x1`, the shorter axis, as a fraction of R200c.

    - `aspect`:
        Ratio of the field-of-view length along `x0` to that along `x1`; default 2.0.

    - `npix`:
        Pixel resolution along `x1`, the shorter axis.
    """
    paicos_snapshot = snapshot._require_open()
    manage_log.log_task("computing disc orientation")
    orientation = snapshot.compute_disc_orientation(
        halo_properties=halo_properties,
        is_face_on=is_face_on,
    )
    manage_log.log_task("building slicer")
    r200c_comoving = paicos_snapshot.Cat.Group["Group_R_Crit200"][0]
    x1_half_length = width_r200c * r200c_comoving
    x0_half_length = aspect * x1_half_length
    ## paicos takes the full lengths along x0, x1 and x2, the last being zero for a slice
    widths = numpy.array(
        [
            float(x0_half_length.value) * 2.0,
            float(x1_half_length.value) * 2.0,
            0.0,
        ]
    ) * x1_half_length.uq
    centre_comoving = paicos_snapshot.Cat.Sub["SubhaloPos"][0]
    paicos_slicer = paicos.Slicer(paicos_snapshot, centre_comoving, widths, orientation, npix=npix)
    extent_kpc = _as_paicos_quantity(paicos_slicer.centered_extent).to_physical.to("kpc").value.astype(numpy.float64)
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
