## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass

## third-party
import numpy
from numpy.typing import NDArray
from paicos import units as paicos_units

## personal (local)
from huginn import manage_log

## local
from ww_arepo_sims.sim_io.load_snapshot import ArepoSnapshot

##
## === DATA STRUCTURES
##


@dataclass(frozen=True)
class HaloProperties:
    """
    Galaxy-frame properties of one subhalo from the Subfind FoF catalogue.

    This is the only place that a subhalo is looked up in the catalogue, so everything that is made
    from the same `HaloProperties` is made for the same galaxy. The first three fields are plain values
    in physical units; the rest are the same quantities in the units of the catalogue, which `paicos`
    needs to select and slice cells.

    Fields
    ---
    - `position`:
        Subhalo centre of potential; shape (3,), kpc.

    - `bulk_velocity`:
        Subhalo bulk velocity; shape (3,), km s^-1.

    - `virial_radius`:
        Radius enclosing 200 times the critical density (R200c) of the group that hosts the subhalo;
        scalar, kpc.

    - `catalogue_position`:
        `position` in comoving catalogue units; shape (3,).

    - `catalogue_velocity`:
        `bulk_velocity` in catalogue units; shape (3,).

    - `catalogue_virial_radius`:
        `virial_radius` in comoving catalogue units; scalar.
    """

    position: NDArray[numpy.float32]
    bulk_velocity: NDArray[numpy.float32]
    virial_radius: float
    catalogue_position: paicos_units.PaicosQuantity
    catalogue_velocity: paicos_units.PaicosQuantity
    catalogue_virial_radius: paicos_units.PaicosQuantity


##
## === FUNCTIONS
##


def load_halo_properties(
    snapshot: ArepoSnapshot,
    *,
    subhalo_index: int = 0,
) -> HaloProperties:
    """
    Load position, bulk velocity, and virial radius from the Subfind catalogue attached to `snapshot`.

    Accesses `snapshot._paicos_snapshot.Cat`, which paicos populates automatically when the
    catalogue file (`fof_subhalo_tab_NNN.hdf5`) is co-located with the snapshot. Index 0
    selects the primary subhalo of the most massive group by convention.

    The catalogue has R200c for groups only, so the virial radius is that of the group which hosts the
    subhalo: the subhalo's own if it is the group's primary, and its host's if it is a satellite.
    """
    paicos_snapshot = snapshot._require_open()
    catalogue = paicos_snapshot.Cat
    group_index = int(catalogue.Sub["SubhaloGrNr"][subhalo_index])
    catalogue_position = catalogue.Sub["SubhaloPos"][subhalo_index]
    catalogue_velocity = catalogue.Sub["SubhaloVel"][subhalo_index]
    catalogue_virial_radius = catalogue.Group["Group_R_Crit200"][group_index]
    position = catalogue_position.to_physical.to("kpc").value.astype(numpy.float32)
    bulk_velocity = catalogue_velocity.to_physical.to("km s^-1").value.astype(numpy.float32)
    virial_radius = float(catalogue_virial_radius.to_physical.to("kpc").value)
    manage_log.log_note(f"galaxy centre: {position} kpc.")
    manage_log.log_note(f"virial radius: {virial_radius:.1f} kpc.")
    return HaloProperties(
        position=position,
        bulk_velocity=bulk_velocity,
        virial_radius=virial_radius,
        catalogue_position=catalogue_position,
        catalogue_velocity=catalogue_velocity,
        catalogue_virial_radius=catalogue_virial_radius,
    )


## } MODULE
