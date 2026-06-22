## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

##
## === FUNCTIONS
##


def get_snapshot_numbers(
    *,
    data_dir: str | Path,
    basename: str = "snapshot",
) -> list[int]:
    """Return sorted list of snapshot numbers found under `data_dir`."""
    raise NotImplementedError


def get_snapshot_path(
    *,
    data_dir: str | Path,
    snap_number: int,
    basename: str = "snapshot",
) -> Path:
    """Return the path to a single snapshot HDF5 file."""
    raise NotImplementedError


def get_catalogue_path(
    *,
    data_dir: str | Path,
    snap_number: int,
    basename: str = "fof_subhalo_tab",
) -> Path:
    """Return the path to the Subfind FoF catalogue HDF5 file for `snap_number`."""
    raise NotImplementedError

## } MODULE
