## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from typing import Any

## third-party
import numpy
from numpy.typing import NDArray

##
## === DATA STRUCTURES
##


@dataclass(frozen=True)
class HaloProperties:
    """
    Galaxy-frame properties read from the Subfind FoF catalogue.

    Fields correspond to the primary subhalo (index 0) of the first FoF group.
    All quantities are in physical units.
    """

    centre:   NDArray[numpy.float32]  # (3,) kpc
    velocity: NDArray[numpy.float32]  # (3,) km s^-1
    r200c:    float                   # kpc

##
## === FUNCTIONS
##


def load_halo_properties(
    snapshot: Any,
    *,
    subhalo_index: int = 0,
    group_index: int = 0,
) -> HaloProperties:
    """
    Read centre, bulk velocity, and R200c from the Subfind catalogue attached to `snapshot`.

    Parameters
    ---
    - `snapshot`: `ArepoSnapshot` instance with a loaded paicos Snapshot.
    - `subhalo_index`: index into `SubhaloPos` / `SubhaloVel`; default 0 (primary subhalo).
    - `group_index`: index into `Group_R_Crit200`; default 0 (most massive group).
    """
    raise NotImplementedError

## } MODULE
