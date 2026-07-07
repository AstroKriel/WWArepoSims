## { MODULE

##
## === DEPENDENCIES
##

## third-party
import numpy
import paicos

## personal (local)
from jormi.ww_fields import _domain_models
from jormi.ww_fields.fields_unstructured import field_models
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
                positions=positions,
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
                pointcloud_domain=self._get_pointcloud_domain(),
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
                pointcloud_domain=self._get_pointcloud_domain(),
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
                pointcloud_domain=self._get_pointcloud_domain(),
                field_name="magnetic_field",
                latex_label=r"\vec{b}",
            )
        return self._vfield_cache["magnetic_field"]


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
