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
from jormi.ww_arrays.point_cloud.farrays_3d import farray_operators
from jormi.ww_fields import _domain_models
from jormi.ww_fields.point_cloud.fields_3d import field_models
from jormi.ww_io import manage_log

## local
from ww_arepo_sims.sim_io.load_catalogue import HaloProperties
from ww_arepo_sims.sim_io.load_snapshot import ArepoSnapshot

##
## === REGION
##


class GalaxyRegion:
    """
    Cell-level selection of gas within a bounded radius of the galaxy centre.

    Wraps a `paicos_snapshot.select(...)` subset and exposes typed jormi
    point-cloud fields (density, velocity, magnetic field) sharing one cached
    `PointCloudDomain`. Positions and vector components are in the global
    simulation frame; unlike `GalaxySlicer`, nothing here is rotated into the
    disc-oriented frame. Rotation happens once a derived quantity (e.g. a
    velocity gradient) is sliced back down to 2D.

    Velocity is not shifted into the galaxy frame here: a constant bulk-velocity
    offset has zero spatial gradient, so it cannot affect a velocity gradient
    computed from this region.
    """

    def __init__(
        self,
        *,
        paicos_selected_snapshot: paicos.Snapshot,
        snapshot_number: int,
    ) -> None:
        self._selected = paicos_selected_snapshot
        self._snapshot_number = snapshot_number
        self._domain: _domain_models.PointCloudDomain | None = None
        self._sfield_cache: dict[str, field_models.ScalarField_PointCloud] = {}
        self._vfield_cache: dict[str, field_models.VectorField_PointCloud] = {}
        self._r2tarray_cache: dict[tuple[str, int], NDArray[Any]] = {}

    @property
    def snapshot_number(
        self,
    ) -> int:
        return self._snapshot_number

    @property
    def num_cells(
        self,
    ) -> int:
        return len(self._selected["0_Masses"])

    @property
    def pointcloud_domain(
        self,
    ) -> _domain_models.PointCloudDomain:
        """The region's `PointCloudDomain`; positions and KDTree needed to slice a custom per-cell array."""
        return self._get_pointcloud_domain()

    ##
    ## --- domain
    ##

    def _get_pointcloud_domain(
        self,
    ) -> _domain_models.PointCloudDomain:
        """Return the region's `PointCloudDomain`, built once from cell positions and volumes."""
        if self._domain is None:
            positions = self._selected["0_Coordinates"].to_physical.to("kpc").value.astype(numpy.float32)
            volumes = self._selected["0_Volume"].to_physical.to("kpc^3").value.astype(numpy.float32)
            domain_bounds = tuple(
                (float(positions[:, axis].min()), float(positions[:, axis].max())) for axis in range(3)
            )
            self._domain = _domain_models.PointCloudDomain(
                num_sdims=3,
                periodicity=(False, False, False),
                domain_bounds=domain_bounds,
                positions=positions.T,
                volumes=volumes,
            )
        return self._domain

    ##
    ## --- primitives (scalar)
    ##

    def slice_density_sfield(
        self,
    ) -> field_models.ScalarField_PointCloud:
        """Gas density; g cm^-3."""
        if "density" not in self._sfield_cache:
            sarray_pointcloud = (
                self._selected["0_Density"].to_physical.to("g cm^-3").value.astype(numpy.float32)
            )
            self._sfield_cache["density"] = field_models.ScalarField_PointCloud.from_pointcloud_sarray(
                sarray_pointcloud=sarray_pointcloud,
                point_cloud_domain=self._get_pointcloud_domain(),
                field_name="density",
                latex_label=r"\rho",
            )
        return self._sfield_cache["density"]

    ##
    ## --- primitives (vector)
    ##

    def slice_velocity_vfield(
        self,
    ) -> field_models.VectorField_PointCloud:
        """Cell velocities in the simulation frame; km s^-1."""
        if "velocity" not in self._vfield_cache:
            varray_pointcloud = (
                self._selected["0_Velocities"].to_physical.to("km s^-1").value.astype(numpy.float32).T
            )
            self._vfield_cache["velocity"] = field_models.VectorField_PointCloud.from_pointcloud_varray(
                varray_pointcloud=varray_pointcloud,
                point_cloud_domain=self._get_pointcloud_domain(),
                field_name="velocity",
                latex_label=r"\vec{v}",
            )
        return self._vfield_cache["velocity"]

    def slice_magnetic_field_vfield(
        self,
    ) -> field_models.VectorField_PointCloud:
        """Magnetic field vector; gauss."""
        if "magnetic_field" not in self._vfield_cache:
            varray_pointcloud = (
                self._selected["0_MagneticField"].to_physical.to("gauss").value.astype(numpy.float32).T
            )
            self._vfield_cache["magnetic_field"] = field_models.VectorField_PointCloud.from_pointcloud_varray(
                varray_pointcloud=varray_pointcloud,
                point_cloud_domain=self._get_pointcloud_domain(),
                field_name="magnetic_field",
                latex_label=r"\vec{b}",
            )
        return self._vfield_cache["magnetic_field"]

    ##
    ## --- derived
    ##

    def compute_velocity_gradient_r2tarray(
        self,
        *,
        k_neighbors: int = 20,
    ) -> NDArray[Any]:
        """
        Velocity gradient tensor `d_i v_j`; shape (num_cells, 3, 3), km s^-1 kpc^-1.

        Reconstructed via `compute_varray_grad` on the global simulation frame (not
        rotated into the disc frame); a raw array, not a typed field, since jormi has no
        rank-2 tensor field type yet and this is an intermediate consumed by contractions
        (divergence, stretching term), not a quantity that needs its own persistent identity.

        `min_distances` guards `compute_varray_grad` against a near-(but not exactly)
        coincident neighbour pair, which can still make its inverse-distance-squared
        weighting explode. A Voronoi cell's nearest neighbour sits at roughly 0.2-0.9x its
        own size (`volumes ** (1/3)`) as a matter of ordinary mesh geometry (checked on real
        data), so a floor at the full cell size would engage on essentially every cell and
        distort normal short-range gradients rather than guarding a rare pathology; 1% of
        the cell size only catches genuinely degenerate neighbour configurations. Note this
        does not touch the largest real gradients seen in this project's data (small, dense,
        hot cells at plausible merger-shock fronts): those cells are not coincident with
        their neighbours, so there is nothing here for the floor to catch.
        """
        cache_key = ("velocity", k_neighbors)
        if cache_key not in self._r2tarray_cache:
            velocity_vfield = self.slice_velocity_vfield()
            varray_pointcloud = field_models.extract_pointcloud_varray(velocity_vfield)
            domain = self._get_pointcloud_domain()
            assert domain.volumes is not None
            gradient_r2tarray = farray_operators.compute_varray_grad(
                varray_pointcloud,
                positions=domain.positions,
                k_neighbors=k_neighbors,
                min_distances=0.01 * domain.volumes**(1 / 3),
            )
            ## jormi returns (3, 3, num_cells); move cells to the front
            self._r2tarray_cache[cache_key] = numpy.moveaxis(gradient_r2tarray, -1, 0)
        return self._r2tarray_cache[cache_key]


##
## === FUNCTIONS
##


def make_galaxy_region(
    snapshot: ArepoSnapshot,
    *,
    halo_properties: HaloProperties,
    radius_r200c: float = 1.5,
) -> GalaxyRegion:
    """
    Build a `GalaxyRegion` selecting gas cells within `radius_r200c * R200c` of the galaxy centre.

    The radius should cover at least the field of view any `GalaxySlicer` built from the
    same snapshot will slice, plus margin: cells near the region boundary have truncated
    neighbour sets in `compute_gradient_wls`, biasing their reconstructed gradients.

    Parameters
    ---
    - `snapshot`:
        Open `ArepoSnapshot` instance.

    - `halo_properties`:
        Galaxy-frame reference from `load_catalogue.load_halo_properties`.

    - `radius_r200c`:
        Selection radius as a fraction of R200c; default 1.5.
    """
    paicos_snapshot = snapshot._require_open()  # pyright: ignore[reportAttributeAccessIssue]
    manage_log.log_task(text="selecting galaxy region")
    centre_comoving = paicos_snapshot.Cat.Sub["SubhaloPos"][0]
    r200c_comoving = paicos_snapshot.Cat.Group["Group_R_Crit200"][0]
    selection_indices = paicos.util.get_index_of_radial_range(
        paicos_snapshot["0_Coordinates"],
        centre_comoving,
        0 * paicos_snapshot.length,
        radius_r200c * r200c_comoving,
    )
    paicos_selected_snapshot = paicos_snapshot.select(selection_indices, parttype=0)
    manage_log.log_note(text=f"cells selected: {len(paicos_selected_snapshot['0_Masses'])}.")
    return GalaxyRegion(
        paicos_selected_snapshot=paicos_selected_snapshot,
        snapshot_number=snapshot.snapshot_number,
    )


## } MODULE
