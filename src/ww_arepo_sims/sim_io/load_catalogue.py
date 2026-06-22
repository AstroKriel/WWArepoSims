## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass

## third-party
import numpy
from numpy.typing import NDArray

## personal (local)
from jormi.ww_io import manage_log

## local
from ww_arepo_sims.sim_io.load_snapshot import ArepoSnapshot

##
## === DATA STRUCTURES
##


@dataclass(frozen=True)
class HaloProperties:
    """
    Galaxy-frame properties of the primary subhalo from the Subfind FoF catalogue.

    All quantities are in physical units.

    Fields
    ---
    - `position`:
        Subhalo centre of potential; shape (3,), kpc.
    - `bulk_velocity`:
        Subhalo bulk velocity; shape (3,), km s^-1.
    - `virial_radius`:
        Radius enclosing 200 times the critical density (R200c); scalar, kpc.
    """

    position: NDArray[numpy.float32]
    bulk_velocity:   NDArray[numpy.float32]
    virial_radius:   float

##
## === FUNCTIONS
##


def load_halo_properties(
    snapshot: ArepoSnapshot,
    *,
    subhalo_index: int = 0,
    group_index: int = 0,
) -> HaloProperties:
    """
    Read centre, bulk velocity, and R200c from the Subfind catalogue attached to `snapshot`.

    Accesses `snapshot._paicos_snapshot.Cat`, which paicos populates automatically
    when the catalogue file (`fof_subhalo_tab_NNN.hdf5`) is co-located with the snapshot.

    Parameters
    ---
    - `snapshot`:
        Open `ArepoSnapshot` instance.
    - `subhalo_index`:
        Row index into `SubhaloPos` and `SubhaloVel`; 0 selects the primary subhalo.
    - `group_index`:
        Row index into `Group_R_Crit200`; 0 selects the most massive group.
    """
    paicos_snapshot = snapshot._require_open()
    catalogue = paicos_snapshot.Cat

    position = (
        catalogue.Sub["SubhaloPos"][subhalo_index]
        .to_physical.to("kpc").value
        .astype(numpy.float32)
    )
    bulk_velocity = (
        catalogue.Sub["SubhaloVel"][subhalo_index]
        .to_physical.to("km s^-1").value
        .astype(numpy.float32)
    )
    virial_radius = float(
        catalogue.Group["Group_R_Crit200"][group_index]
        .to_physical.to("kpc").value
    )

    manage_log.log_note(text=f"galaxy centre: {position} kpc.")
    manage_log.log_note(text=f"virial radius: {virial_radius:.1f} kpc.")

    return HaloProperties(
        position = position,
        bulk_velocity   = bulk_velocity,
        virial_radius   = virial_radius,
    )

## } MODULE
