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

## personal (local)
from jormi.ww_arrays import guard_nonfinite_values
from jormi.ww_fields.uniform_grid.fields_2d import field_models
from jormi.ww_io import manage_log
from jormi.ww_plots import (
    add_color,
    annotate_axis,
    manage_plots,
    plot_data,
    style_plots,
)

## local
from ww_arepo_sims._script_tools import cli
from ww_arepo_sims._script_tools import slice_field_registry
from ww_arepo_sims.sim_io import find_snapshots
from ww_arepo_sims.sim_io import load_catalogue
from ww_arepo_sims.sim_io import load_snapshot
from ww_arepo_sims.sim_io import make_region
from ww_arepo_sims.sim_io import make_slice

##
## === CONSTANTS
##

_FACE_ON = "face-on"
_EDGE_ON = "edge-on"

## `GalaxyRegion`'s selection radius must exceed the slicer's field of view (half-width up to
## `aspect * width_r200c`, `aspect=2.0` in `make_galaxy_slicer`) plus margin for WLS neighbours
## near the boundary; see `make_region.make_galaxy_region`'s docstring.
_REGION_RADIUS_MARGIN = 3.0

##
## === DATA CLASSES
##


@dataclass(frozen=True)
class _SlicePanel:
    """One rendered panel: a typed scalar field paired with the slicer that produced it."""

    sfield_2d: field_models.ScalarField_2D
    slicer: make_slice.GalaxySlicer


##
## === FIELD PROCESSING
##


def _load_2d_sfield(
    slicer: make_slice.GalaxySlicer,
    field_name: str,
    *,
    region: make_region.GalaxyRegion | None,
) -> field_models.ScalarField_2D:
    """Call the registry loader for `field_name`."""
    field_meta = slice_field_registry.AREPO_FIELD_LOOKUP[field_name]
    if field_meta.needs_region:
        assert region is not None
        return field_meta.loader(slicer, region=region)
    return field_meta.loader(slicer)


##
## === RENDERING
##


def _plot_panel(
    *,
    ax: manage_plots.PlotAxis,
    panel: _SlicePanel,
    cmap_name: str,
    apply_log10: bool,
    cbar_percentile: float | None,
) -> None:
    data = field_models.extract_2d_sarray(panel.sfield_2d)
    latex_label = panel.sfield_2d.latex_label
    cbar_bounds = None
    if apply_log10:
        data = guard_nonfinite_values.compute_safe_log10(numpy.abs(data)).astype(numpy.float32)
        cbar_label = rf"$\log_{{10}}({latex_label})$"
    else:
        cbar_label = f"${latex_label}$"
        if cbar_percentile is not None:
            bound = float(numpy.percentile(numpy.abs(data), cbar_percentile))
            cbar_bounds = (-bound, bound)
    y_bounds, x_bounds = panel.sfield_2d.domain.domain_bounds
    plot_data.plot_2d_array(
        ax=ax,
        array_2d=data,
        data_format="ij",
        axis_aspect_ratio="equal",
        axis_bounds=(x_bounds, y_bounds),
        cbar_bounds=cbar_bounds,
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
        x_pos=0.035,
        y_pos=0.925,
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
    field_meta = slice_field_registry.AREPO_FIELD_LOOKUP[field_name]
    fig, axs_grid = manage_plots.create_figure_grid(
        num_rows=len(panels),
        num_cols=1,
        y_spacing=1.0,
    )
    for row_index, panel in enumerate(panels):
        _plot_panel(
            ax=axs_grid[row_index][0],
            panel=panel,
            cmap_name=field_meta.cmap,
            apply_log10=apply_log10,
            cbar_percentile=field_meta.cbar_percentile,
        )
    orientation_part = "-".join(
        _FACE_ON if _panel.slicer.is_face_on else _EDGE_ON for _panel in panels
    )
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
            self._snapshot_numbers = find_snapshots.get_snapshot_numbers(
                data_directory=self._data_directory,
                basename=self._basename,
            )
        if fields is not None:
            slice_field_registry.validate_fields(fields)
            self._fields = fields
        else:
            self._fields = list(slice_field_registry.AREPO_FIELD_LOOKUP.keys())

    def _process_snapshot(
        self,
        snapshot_number: int,
    ) -> None:
        manage_log.log_task(text=f"snapshot {snapshot_number:03d}")
        with load_snapshot.ArepoSnapshot(
            self._data_directory,
            snapshot_number,
            basename=self._basename,
        ) as snapshot:
            halo_properties = load_catalogue.load_halo_properties(
                snapshot,
                subhalo_index=self._halo_index,
            )
            region: make_region.GalaxyRegion | None = None
            if any(slice_field_registry.AREPO_FIELD_LOOKUP[name].needs_region for name in self._fields):
                region = make_region.make_galaxy_region(
                    snapshot,
                    halo_properties=halo_properties,
                    radius_r200c=self._width_r200c * _REGION_RADIUS_MARGIN,
                )
            slicers: dict[str, make_slice.GalaxySlicer] = {}
            if _FACE_ON in self._orientations:
                slicers[_FACE_ON] = make_slice.make_galaxy_slicer(
                    snapshot,
                    halo_properties=halo_properties,
                    is_face_on=True,
                    npix=self._npix,
                    width_r200c=self._width_r200c,
                )
            if _EDGE_ON in self._orientations:
                slicers[_EDGE_ON] = make_slice.make_galaxy_slicer(
                    snapshot,
                    halo_properties=halo_properties,
                    is_face_on=False,
                    npix=self._npix,
                    width_r200c=self._width_r200c,
                )
            for field_name in self._fields:
                panels = [
                    _SlicePanel(
                        sfield_2d=_load_2d_sfield(slicer, field_name, region=region),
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
    parser = argparse.ArgumentParser(
        description="Plot face-on and/or edge-on MHD slices of an Arepo galaxy snapshot.",
        parents=[cli.base_parser()],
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
    style_plots.set_theme()
    args = _parse_args()
    if args.orientation == "both":
        orientations = (_FACE_ON, _EDGE_ON)
    else:
        orientations = (args.orientation,)
    ScriptInterface(
        data_directory=args.input_dir,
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
