## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any

## third-party
import numpy
from numpy.typing import NDArray

## personal (local)
from jormi.ww_io import manage_log

## local
from ww_arepo_sims.sim_io._snapshot import (
    _DeriveHaloProperties,
    _DeriveMagneticFields,
    _DeriveMHDFields,
    _DeriveThermalFields,
)

if TYPE_CHECKING:
    pass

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

    Exposes cell-level arrays as plain `numpy.float32` in physical units; the
    Subfind catalogue is available via `snap._snap.Cat` once the context is open.
    Use as a context manager to open and close the underlying HDF5 files cleanly.

    Usage
    ---
    ```python
    with ArepoSnapshot(data_dir, snap_number) as snap:
        rho = snap.density          # (N,) float32, g cm^-3
        T   = snap.temperature      # (N,) float32, K
    ```
    """

    def __init__(
        self,
        data_dir: str | Path,
        snap_number: int,
        *,
        basename: str = "snapshot",
    ) -> None:
        self._data_dir    = Path(data_dir)
        self._snap_number = snap_number
        self._basename    = basename
        self._snap: Any   = None

    def __enter__(self) -> "ArepoSnapshot":
        import paicos
        manage_log.log_task(text=f"loading snapshot {self._snap_number:03d}")
        self._snap = paicos.Snapshot(
            str(self._data_dir),
            self._snap_number,
            basename=self._basename,
            verbose=False,
        )
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self._snap = None

    ##
    ## --- GUARDS
    ##

    def _require_open(self) -> Any:
        """Return `self._snap`; raise if not inside a context manager."""
        if self._snap is None:
            msg = "snapshot is not open; use `ArepoSnapshot` as a context manager."
            manage_log.log_error(text=msg)
            raise RuntimeError(msg)
        return self._snap

    ##
    ## --- METADATA
    ##

    @property
    def snap_number(self) -> int:
        """Snapshot number."""
        return self._snap_number

    @property
    def redshift(self) -> float:
        """Snapshot redshift."""
        snap = self._require_open()
        return float(snap.z)

    @property
    def scale_factor(self) -> float:
        """Snapshot scale factor `a = 1 / (1 + z)`."""
        return 1.0 / (1.0 + self.redshift)

    ##
    ## --- RAW CELL ARRAYS
    ##

    @property
    def positions(self) -> NDArray[numpy.float32]:
        """Cell centroids in physical coordinates; shape (N, 3), kpc."""
        snap = self._require_open()
        return snap["0_Coordinates"].to_physical.to("kpc").value.astype(numpy.float32)

    @property
    def velocities(self) -> NDArray[numpy.float32]:
        """Cell velocities in the simulation frame; shape (N, 3), km s^-1."""
        snap = self._require_open()
        return snap["0_Velocities"].to_physical.to("km s^-1").value.astype(numpy.float32)

    @property
    def masses(self) -> NDArray[numpy.float32]:
        """Cell masses; shape (N,), M_sun."""
        snap = self._require_open()
        return snap["0_Masses"].to_physical.to("M_sun").value.astype(numpy.float32)

    @property
    def density(self) -> NDArray[numpy.float32]:
        """Gas density; shape (N,), g cm^-3."""
        snap = self._require_open()
        return snap["0_Density"].to_physical.to("g cm^-3").value.astype(numpy.float32)

    @property
    def internal_energy(self) -> NDArray[numpy.float32]:
        """Specific internal energy; shape (N,), erg g^-1."""
        snap = self._require_open()
        return snap["0_InternalEnergy"].to_physical.to("erg g^-1").value.astype(numpy.float32)

    @property
    def magnetic_field(self) -> NDArray[numpy.float32]:
        """Magnetic field vector; shape (N, 3), Gauss."""
        snap = self._require_open()
        return snap["0_MagneticField"].to_physical.to("gauss").value.astype(numpy.float32)

## } MODULE
