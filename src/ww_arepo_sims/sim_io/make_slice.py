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
class GalaxySlice:
    """
    Face-on or edge-on slice of a galaxy through paicos.Slicer.

    All 2D arrays have shape (npix_y, npix_x) with physical units as noted.
    `extent_kpc` is (x_min, x_max, y_min, y_max) in physical kpc.
    """

    snap_number:  int
    is_face_on:   bool
    extent_kpc:   NDArray[numpy.float64]              # (4,)
    density:      NDArray[numpy.float32]              # g cm^-3
    temperature:  NDArray[numpy.float32]              # K
    plasma_beta:  NDArray[numpy.float32]              # dimensionless
    velocity:     NDArray[numpy.float32]              # km s^-1, shape (npix_y, npix_x, 3)
    magnetic_field: NDArray[numpy.float32]            # Gauss,  shape (npix_y, npix_x, 3)

##
## === FUNCTIONS
##


def make_galaxy_slice(
    snapshot: Any,
    *,
    halo_properties: Any,
    is_face_on: bool = True,
    y_width_r200c: float = 0.5,
    x_width_r200c: float = 1.0,
    npix: int = 512,
) -> GalaxySlice:
    """
    Build a face-on or edge-on MHD slice centred on the galaxy.

    The slice width is specified as a fraction of R200c. `y_width_r200c` sets
    the height of the field of view; `x_width_r200c` sets the width (default
    2x height for a rectangular frame).

    Parameters
    ---
    - `snapshot`: `ArepoSnapshot` instance.
    - `halo_properties`: `HaloProperties` from `load_catalogue.load_halo_properties`.
    - `is_face_on`: face-on (normal = L) if True, edge-on (perp = L) if False.
    - `y_width_r200c`: half-height of the slice as a fraction of R200c.
    - `x_width_r200c`: half-width of the slice as a fraction of R200c.
    - `npix`: pixel resolution along the shorter axis.
    """
    raise NotImplementedError

## } MODULE
