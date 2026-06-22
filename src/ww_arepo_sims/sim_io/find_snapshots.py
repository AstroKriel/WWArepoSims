## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

## personal (local)
from jormi.ww_io import manage_log

##
## === FUNCTIONS
##


def get_snapshot_numbers(
    *,
    data_dir: str | Path,
    basename: str = "snapshot",
) -> list[int]:
    """Return a sorted list of snapshot numbers found under `data_dir`."""
    data_dir = Path(data_dir)
    paths = sorted(data_dir.glob(f"{basename}_*.hdf5"))
    numbers: list[int] = []
    for path in paths:
        suffix = path.stem.removeprefix(f"{basename}_")
        if suffix.isdigit():
            numbers.append(int(suffix))
    if not numbers:
        manage_log.log_hint(
            text=f"no snapshots matching `{basename}_*.hdf5` found in {data_dir}.",
        )
    return numbers


def get_snapshot_path(
    *,
    data_dir: str | Path,
    snap_number: int,
    basename: str = "snapshot",
) -> Path:
    """Return the expected path of a single snapshot HDF5 file; does not check existence."""
    return Path(data_dir) / f"{basename}_{snap_number:03d}.hdf5"


def get_catalogue_path(
    *,
    data_dir: str | Path,
    snap_number: int,
    basename: str = "fof_subhalo_tab",
) -> Path:
    """Return the expected path of the Subfind FoF catalogue HDF5 file; does not check existence."""
    return Path(data_dir) / f"{basename}_{snap_number:03d}.hdf5"

## } MODULE
