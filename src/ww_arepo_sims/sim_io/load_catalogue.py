## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

## third-party
import numpy
from numpy.typing import NDArray

## personal (local)
from jormi.ww_io import manage_log

if TYPE_CHECKING:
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
    - `centre`:
        Subhalo centre of potential; shape (3,), kpc.
    - `velocity`:
        Subhalo bulk velocity; shape (3,), km s^-1.
    - `r200c`:
        Radius enclosing 200 times the critical density; scalar, kpc.
    """

    centre:   NDArray[numpy.float32]
    velocity: NDArray[numpy.float32]
    r200c:    float

##
## === FUNCTIONS
##


def load_halo_properties(
    snapshot: "ArepoSnapshot",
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

    centre = (
        catalogue.Sub["SubhaloPos"][subhalo_index]
        .to_physical.to("kpc").value
        .astype(numpy.float32)
    )
    velocity = (
        catalogue.Sub["SubhaloVel"][subhalo_index]
        .to_physical.to("km s^-1").value
        .astype(numpy.float32)
    )
    r200c = float(
        catalogue.Group["Group_R_Crit200"][group_index]
        .to_physical.to("kpc").value
    )

    manage_log.log_note(text=f"galaxy centre: {centre} kpc.")
    manage_log.log_note(text=f"R200c: {r200c:.1f} kpc.")

    return HaloProperties(centre=centre, velocity=velocity, r200c=r200c)

## } MODULE
