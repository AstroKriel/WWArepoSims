## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path
from types import TracebackType
from typing import Any

## third-party
import numpy
from numpy.typing import NDArray

## personal (local)
from jormi.ww_io import manage_log

## local
from ww_arepo_sims.sim_io._snapshot import (
    _DeriveHaloProperties,
    _DeriveThermalFields,
    _DeriveMagneticFields,
    _DeriveMHDFields,
)

##
## === SNAPSHOT CLASS
##


class ArepoSnapshot(
    _DeriveHaloProperties,
    _DeriveThermalFields,
    _DeriveMagneticFields,
    _DeriveMHDFields,
):
    """
    Thin wrapper around a paicos Snapshot.

    Exposes cell-level arrays as plain numpy with physical units, and provides
    lazy-loaded derived fields via mixin classes. The Subfind catalogue is loaded
    on first access.

    Usage
    ---
    ```python
    with ArepoSnapshot(data_dir, snap_number) as snap:
        density = snap.density          # (N,) float32, g cm^-3
        temperature = snap.temperature  # (N,) float32, K
    ```
    """

    def __init__(
        self,
        data_dir: str | Path,
        snap_number: int,
        *,
        basename: str = "snapshot",
    ) -> None:
        self._data_dir   = Path(data_dir)
        self._snap_number = snap_number
        self._basename    = basename
        self._snap: Any   = None   # paicos.Snapshot, loaded on enter

    def __enter__(self) -> "ArepoSnapshot":
        raise NotImplementedError

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self._snap = None

    ##
    ## --- raw cell arrays
    ##

    @property
    def positions(self) -> NDArray[numpy.float32]:
        """Cell centroids, physical kpc; shape (N, 3)."""
        raise NotImplementedError

    @property
    def velocities(self) -> NDArray[numpy.float32]:
        """Cell velocities in the simulation frame, physical km s^-1; shape (N, 3)."""
        raise NotImplementedError

    @property
    def masses(self) -> NDArray[numpy.float32]:
        """Cell masses, M_sun; shape (N,)."""
        raise NotImplementedError

    @property
    def density(self) -> NDArray[numpy.float32]:
        """Gas density, g cm^-3; shape (N,)."""
        raise NotImplementedError

    @property
    def internal_energy(self) -> NDArray[numpy.float32]:
        """Specific internal energy, erg g^-1; shape (N,)."""
        raise NotImplementedError

    @property
    def magnetic_field(self) -> NDArray[numpy.float32]:
        """Magnetic field vector, Gauss; shape (N, 3)."""
        raise NotImplementedError

    @property
    def snap_number(self) -> int:
        return self._snap_number

    @property
    def redshift(self) -> float:
        """Snapshot redshift."""
        raise NotImplementedError

    @property
    def scale_factor(self) -> float:
        """Snapshot scale factor a = 1 / (1 + z)."""
        raise NotImplementedError

## } MODULE
