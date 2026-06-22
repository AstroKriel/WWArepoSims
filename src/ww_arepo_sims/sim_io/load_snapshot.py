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
import paicos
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
    Subfind catalogue is available via `._paicos_snapshot.Cat` once open.
    Use as a context manager to open and close the underlying HDF5 files cleanly.

    Usage
    ---
    ```python
    with ArepoSnapshot(data_directory, snapshot_number) as snapshot:
        density_sfield     = snapshot.density_sfield      # (N,) float32, g cm^-3
        temperature_sfield = snapshot.temperature_sfield  # (N,) float32, K
    ```
    """

    def __init__(
        self,
        data_directory: str | Path,
        snapshot_number: int,
        *,
        basename: str = "snapshot",
    ) -> None:
        self._data_directory = Path(data_directory)
        self._snapshot_number = snapshot_number
        self._basename = basename
        self._paicos_snapshot: Any = None

    def __enter__(
        self,
    ) -> "ArepoSnapshot":
        manage_log.log_task(text=f"loading snapshot {self._snapshot_number:03d}")
        self._paicos_snapshot = paicos.Snapshot(
            str(self._data_directory),
            self._snapshot_number,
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
        self._paicos_snapshot = None

    ##
    ## --- GUARDS
    ##

    def _require_open(
        self,
    ) -> Any:
        """Return `self._paicos_snapshot`; raise if not inside a context manager."""
        if self._paicos_snapshot is None:
            msg = "snapshot is not open; use `ArepoSnapshot` as a context manager."
            manage_log.log_error(text=msg)
            raise RuntimeError(msg)
        return self._paicos_snapshot

    ##
    ## --- METADATA
    ##

    @property
    def snapshot_number(
        self,
    ) -> int:
        """Snapshot number."""
        return self._snapshot_number

    @property
    def redshift(
        self,
    ) -> float:
        """Snapshot redshift."""
        paicos_snapshot = self._require_open()
        return float(paicos_snapshot.z)

    @property
    def scale_factor(
        self,
    ) -> float:
        """Snapshot scale factor `a = 1 / (1 + z)`."""
        return 1.0 / (1.0 + self.redshift)

    ##
    ## --- RAW CELL ARRAYS
    ##

    @property
    def position_vfield(
        self,
    ) -> NDArray[numpy.float32]:
        """Cell centroids in physical coordinates; shape (N, 3), kpc."""
        paicos_snapshot = self._require_open()
        return paicos_snapshot["0_Coordinates"].to_physical.to("kpc").value.astype(numpy.float32)

    @property
    def velocity_vfield(
        self,
    ) -> NDArray[numpy.float32]:
        """Cell velocities in the simulation frame; shape (N, 3), km s^-1."""
        paicos_snapshot = self._require_open()
        return paicos_snapshot["0_Velocities"].to_physical.to("km s^-1").value.astype(numpy.float32)

    @property
    def mass_sfield(
        self,
    ) -> NDArray[numpy.float32]:
        """Cell masses; shape (N,), M_sun."""
        paicos_snapshot = self._require_open()
        return paicos_snapshot["0_Masses"].to_physical.to("M_sun").value.astype(numpy.float32)

    @property
    def density_sfield(
        self,
    ) -> NDArray[numpy.float32]:
        """Gas density; shape (N,), g cm^-3."""
        paicos_snapshot = self._require_open()
        return paicos_snapshot["0_Density"].to_physical.to("g cm^-3").value.astype(numpy.float32)

    @property
    def internal_energy_sfield(
        self,
    ) -> NDArray[numpy.float32]:
        """Specific internal energy; shape (N,), erg g^-1."""
        paicos_snapshot = self._require_open()
        return paicos_snapshot["0_InternalEnergy"].to_physical.to("erg g^-1").value.astype(numpy.float32)

    @property
    def magnetic_vfield(
        self,
    ) -> NDArray[numpy.float32]:
        """Magnetic field vector; shape (N, 3), Gauss."""
        paicos_snapshot = self._require_open()
        return paicos_snapshot["0_MagneticField"].to_physical.to("gauss").value.astype(numpy.float32)


## } MODULE
