## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import argparse
from pathlib import Path

## personal (local)
from jormi.ww_io import manage_log

## local
from ww_arepo_sims.sim_io.find_snapshots import get_snapshot_numbers
from ww_arepo_sims.sim_io.load_snapshot import ArepoSnapshot
from ww_arepo_sims.sim_io.load_catalogue import load_halo_properties
from ww_arepo_sims.sim_io.make_slice import make_galaxy_slice

##
## === CLI
##


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="plot face-on and edge-on MHD slices of an Arepo galaxy snapshot",
    )
    parser.add_argument(
        "data_dir",
        type=Path,
        help="snapshot directory",
    )
    parser.add_argument(
        "fig_dir",
        type=Path,
        help="output figure directory",
    )
    parser.add_argument(
        "--snap",
        type=int,
        help="snapshot number (default: last)",
    )
    parser.add_argument(
        "--npix",
        type=int,
        default=512,
    )
    parser.add_argument(
        "--width",
        type=float,
        default=0.5,
        help="half-FOV as fraction of R200c (default 0.5)",
    )
    return parser.parse_args()


##
## === MAIN
##


def main() -> None:
    args = _parse_args()

    snap_number = args.snap
    if snap_number is None:
        snap_number = get_snapshot_numbers(data_dir=args.data_dir)[-1]

    with ArepoSnapshot(args.data_dir, snap_number) as snap:
        halo = load_halo_properties(snap)

        for is_face_on in (True, False):
            label = "face-on" if is_face_on else "edge-on"
            manage_log.log_task(f"making {label} slice: snap {snap_number:03d}")

            slc = make_galaxy_slice(
                snap,
                halo_properties=halo,
                is_face_on=is_face_on,
                y_width_r200c=args.width,
                x_width_r200c=args.width * 2.0,
                npix=args.npix,
            )
            _plot_slice(slc, args.fig_dir)


def _plot_slice(
    slc: object,
    fig_dir: Path,
) -> None:
    raise NotImplementedError


## } MODULE
