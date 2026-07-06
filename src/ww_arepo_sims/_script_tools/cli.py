## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import argparse
from pathlib import Path

## local
from ww_arepo_sims._script_tools import slice_field_registry

##
## === PARSER
##


def base_parser(
    *,
    allow_fields: bool = True,
    produces_data: bool = True,
) -> argparse.ArgumentParser:
    """
    Shared argument parser for arepo diagnostic scripts.

    Returns a base parser intended to be used as a parent via `parents=[base_parser()]`.
    The child parser inherits all arguments defined here.

    Parameters
    ---
    - `allow_fields`:
        `True` adds `--fields`; default: `True`.

    - `produces_data`:
        `True` adds `--out-dir`; default: `True`.
    """
    field_list = sorted(slice_field_registry.AREPO_FIELD_LOOKUP.keys())
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--input-dir",
        type=lambda path: Path(path).expanduser().resolve(),
        default=None,
        help="directory containing snapshot and catalogue HDF5 files",
    )
    if produces_data:
        parser.add_argument(
            "--out-dir",
            type=lambda path: Path(path).expanduser().resolve(),
            default=None,
            help="output directory for figures (default: --input-dir)",
        )
    parser.add_argument(
        "--snapshots",
        type=int,
        nargs="+",
        default=None,
        metavar="N",
        help="snapshot numbers to process (default: all found in --input-dir)",
    )
    parser.add_argument(
        "--basename",
        default="snapshot",
        help="paicos snapshot basename (default: snapshot)",
    )
    parser.add_argument(
        "--halo-index",
        type=int,
        default=0,
        help="Subfind subhalo index (default: 0)",
    )
    if allow_fields:
        parser.add_argument(
            "--fields",
            "-f",
            nargs="+",
            default=None,
            metavar="FIELD",
            help=f"fields to plot (default: all); choices: {field_list}",
        )
    return parser


## } MODULE
