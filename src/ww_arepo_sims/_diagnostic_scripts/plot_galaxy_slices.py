## { SCRIPT

##
## === DEPENDENCIES
##

## stdlib
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import final

## third-party
import numpy
from numpy.typing import NDArray

## personal (local)
from jormi.ww_io import manage_log
from jormi.ww_plots import (
    add_color,
    annotate_axis,
    manage_plots,
    plot_data,
)

## local
from ww_arepo_sims._script_tools.slice_field_registry import (
    AREPO_FIELD_LOOKUP,
    validate_fields,
)
from ww_arepo_sims.sim_io.find_snapshots import get_snapshot_numbers
from ww_arepo_sims.sim_io.load_catalogue import load_halo_properties
from ww_arepo_sims.sim_io.load_snapshot import ArepoSnapshot
from ww_arepo_sims.sim_io.make_slice import (
    GalaxySlicer,
    make_galaxy_slicer,
)

##
## === CONSTANTS
##

_FACE_ON = "face-on"
_EDGE_ON = "edge-on"

##
## === DATA CLASSES
##


@dataclass(frozen=True)
class _SlicePanel:
    """One rendered panel: loaded field data paired with the slicer that produced it."""

    data_2d: NDArray[numpy.float32]
    slicer: GalaxySlicer


##
## === FIELD PROCESSING
##


def _axis_bounds(
    slicer: GalaxySlicer,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Convert `slicer.extent_kpc` to `((xmin, xmax), (ymin, ymax))` for `plot_2d_array`."""
    extent = slicer.extent_kpc
    return ((float(extent[0]), float(extent[1])), (float(extent[2]), float(extent[3])))


def _load_2d(
    slicer: GalaxySlicer,
    field_name: str,
) -> NDArray[numpy.float32]:
    """Call the registry loader; reduce vector fields to magnitude."""
    field_meta = AREPO_FIELD_LOOKUP[field_name]
    raw = field_meta.loader(slicer)
    if field_meta.is_vector:
        return numpy.linalg.norm(raw, axis=-1).astype(numpy.float32)
    return raw


##
## === RENDERING
##


def _plot_panel(
    *,
    ax: manage_plots.PlotAxis,
    panel: _SlicePanel,
    latex_label: str,
    cmap_name: str,
    apply_log10: bool,
) -> None:
    data = panel.data_2d
    if apply_log10:
        data = numpy.log10(numpy.abs(data) + 1e-30).astype(numpy.float32)
        cbar_label = rf"$\log_{{10}}({latex_label})$"
    else:
        cbar_label = f"${latex_label}$"
    plot_data.plot_2d_array(
        ax=ax,
        array_2d=data,
        data_format="ij",
        axis_aspect_ratio="equal",
        axis_bounds=_axis_bounds(panel.slicer),
        palette_config=add_color.SequentialConfig(palette_name=cmap_name),
        add_cbar=True,
        cbar_label=cbar_label,
        cbar_side="right",
    )
    ax.set_xlabel("x (kpc)")
    ax.set_ylabel("y (kpc)")
    orientation_label = _FACE_ON if panel.slicer.is_face_on else _EDGE_ON
    annotate_axis.add_text(
        ax=ax,
        x_pos=0.04,
        y_pos=0.96,
        x_alignment="left",
        y_alignment="top",
        label=orientation_label,
        text_size=14,
        box_alpha=0.5,
    )


def _render_field(
    *,
    field_name: str,
    panels: list[_SlicePanel],
    snapshot_number: int,
    apply_log10: bool,
    out_dir: Path,
) -> None:
    field_meta = AREPO_FIELD_LOOKUP[field_name]
    fig, axs_grid = manage_plots.create_figure_grid(
        num_rows=1,
        num_cols=len(panels),
        x_spacing=1.0,
    )
    for col_index, panel in enumerate(panels):
        _plot_panel(
            ax=axs_grid[0][col_index],
            panel=panel,
            latex_label=field_meta.latex_label,
            cmap_name=field_meta.cmap,
            apply_log10=apply_log10,
        )
    orientation_part = "-".join(_FACE_ON if p.slicer.is_face_on else _EDGE_ON for p in panels)
    log_prefix = "log10_" if apply_log10 else ""
    fig_name = f"{log_prefix}{field_name}-{orientation_part}-snap{snapshot_number:03d}.png"
    manage_plots.save_figure(fig=fig, fig_path=out_dir / fig_name)


##
## === SCRIPT INTERFACE
##


@final
class ScriptInterface:

    def __init__(
        self,
        data_directory: str | Path,
        *,
        snapshot_numbers: list[int] | None,
        fields: list[str] | None,
        basename: str,
        halo_index: int,
        orientations: tuple[str, ...],
        npix: int,
        width_r200c: float,
        out_dir: Path | None,
        apply_log10: bool,
    ) -> None:
        self._data_directory = Path(data_directory)
        self._basename = basename
        self._halo_index = halo_index
        self._orientations = orientations
        self._npix = npix
        self._width_r200c = width_r200c
        self._apply_log10 = apply_log10
        self._out_dir = out_dir if out_dir is not None else self._data_directory
        if snapshot_numbers is not None:
            self._snapshot_numbers = snapshot_numbers
        else:
            self._snapshot_numbers = get_snapshot_numbers(
                data_directory=self._data_directory,
                basename=self._basename,
            )
        if fields is not None:
            validate_fields(fields)
            self._fields = fields
        else:
            self._fields = list(AREPO_FIELD_LOOKUP.keys())

    def _process_snapshot(
        self,
        snapshot_number: int,
    ) -> None:
        manage_log.log_task(text=f"snapshot {snapshot_number:03d}")
        with ArepoSnapshot(
            self._data_directory,
            snapshot_number,
            basename=self._basename,
        ) as snapshot:
            halo_properties = load_halo_properties(
                snapshot,
                subhalo_index=self._halo_index,
            )
            slicers: dict[str, GalaxySlicer] = {}
            if _FACE_ON in self._orientations:
                slicers[_FACE_ON] = make_galaxy_slicer(
                    snapshot,
                    halo_properties=halo_properties,
                    is_face_on=True,
                    npix=self._npix,
                    width_r200c=self._width_r200c,
                )
            if _EDGE_ON in self._orientations:
                slicers[_EDGE_ON] = make_galaxy_slicer(
                    snapshot,
                    halo_properties=halo_properties,
                    is_face_on=False,
                    npix=self._npix,
                    width_r200c=self._width_r200c,
                )
            for field_name in self._fields:
                panels = [
                    _SlicePanel(
                        data_2d=_load_2d(slicer, field_name),
                        slicer=slicer,
                    )
                    for slicer in slicers.values()
                ]
                _render_field(
                    field_name=field_name,
                    panels=panels,
                    snapshot_number=snapshot_number,
                    apply_log10=self._apply_log10,
                    out_dir=self._out_dir,
                )

    def run(
        self,
    ) -> None:
        self._out_dir.mkdir(parents=True, exist_ok=True)
        for snapshot_number in self._snapshot_numbers:
            self._process_snapshot(snapshot_number)


##
## === CLI
##


def _parse_args() -> argparse.Namespace:
    valid_fields = sorted(AREPO_FIELD_LOOKUP.keys())
    parser = argparse.ArgumentParser(
        description="Plot face-on and/or edge-on MHD slices of an Arepo galaxy snapshot.",
    )
    parser.add_argument(
        "data_dir",
        type=Path,
        help="directory containing snapshot HDF5 files",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="output directory for figures (default: data_dir)",
    )
    parser.add_argument(
        "--snapshots",
        type=int,
        nargs="+",
        default=None,
        metavar="N",
        help="snapshot numbers to process (default: all found in data_dir)",
    )
    parser.add_argument(
        "--fields",
        "-f",
        nargs="+",
        default=None,
        metavar="FIELD",
        help=f"fields to plot (default: all); choices: {valid_fields}",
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
    parser.add_argument(
        "--orientation",
        choices=["face-on", "edge-on", "both"],
        default="both",
        help="orientations to render (default: both)",
    )
    parser.add_argument(
        "--npix",
        type=int,
        default=512,
        help="pixel resolution along the shorter axis (default: 512)",
    )
    parser.add_argument(
        "--width",
        type=float,
        default=0.5,
        help="half-height of the field of view as a fraction of R200c (default: 0.5)",
    )
    parser.add_argument(
        "--log10",
        action="store_true",
        default=False,
        help="apply log10(|field|) before plotting",
    )
    return parser.parse_args()


##
## === MAIN
##


def main() -> None:
    manage_log.set_block_width_mode(manage_log.BlockWidthMode.PRACTICAL)
    args = _parse_args()
    if args.orientation == "both":
        orientations = (_FACE_ON, _EDGE_ON)
    else:
        orientations = (args.orientation,)
    ScriptInterface(
        data_directory=args.data_dir,
        snapshot_numbers=args.snapshots,
        fields=args.fields,
        basename=args.basename,
        halo_index=args.halo_index,
        orientations=orientations,
        npix=args.npix,
        width_r200c=args.width,
        out_dir=args.out_dir,
        apply_log10=args.log10,
    ).run()


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
