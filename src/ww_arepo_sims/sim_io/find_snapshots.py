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
    data_directory: str | Path,
    basename: str = "snapshot",
) -> list[int]:
    """Return a sorted list of snapshot numbers found under `data_directory`."""
    data_directory = Path(data_directory)
    paths = sorted(data_directory.glob(f"{basename}_*.hdf5"))
    snapshot_numbers: list[int] = []
    for path in paths:
        suffix = path.stem.removeprefix(f"{basename}_")
        if suffix.isdigit():
            snapshot_numbers.append(int(suffix))
    if not snapshot_numbers:
        manage_log.log_hint(
            text=f"no snapshots matching `{basename}_*.hdf5` found in {data_directory}.",
        )
    return snapshot_numbers


def get_snapshot_path(
    *,
    data_directory: str | Path,
    snapshot_number: int,
    basename: str = "snapshot",
) -> Path:
    """Return the expected path of a single snapshot HDF5 file; does not check existence."""
    return Path(data_directory) / f"{basename}_{snapshot_number:03d}.hdf5"


def get_catalogue_path(
    *,
    data_directory: str | Path,
    snapshot_number: int,
    basename: str = "fof_subhalo_tab",
) -> Path:
    """Return the expected path of the Subfind FoF catalogue HDF5 file; does not check existence."""
    return Path(data_directory) / f"{basename}_{snapshot_number:03d}.hdf5"


## } MODULE
