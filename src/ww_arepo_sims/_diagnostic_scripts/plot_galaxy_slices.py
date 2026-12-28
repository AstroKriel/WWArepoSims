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
from heimdall import bounds_types
from huginn import manage_log
from jormi.ww_arrays import guard_nonfinite_values
from jormi.ww_fields.uniform_grid.fields_2d import field_models
from jormi.ww_plots import (
    add_color,
    annotate_panel,
    manage_figure,
    plot_data,
    style_figure,
)
from jormi.ww_types import box_positions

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

## `GalaxyRegion`'s selection radius must exceed the slicer's field of view (half-length along `x0` up to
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
        ## quantities from the region come from the WLS velocity gradient; plot the quantity only
        wls_derived_fields = field_meta.loader(slicer, region=region)
        return wls_derived_fields.sfield_2d
    return field_meta.loader(slicer)


##
## === RENDERING
##


def _get_orientation_label(
    slicer: make_slice.GalaxySlicer,
) -> str:
    if slicer.is_face_on:
        return _FACE_ON
    return _EDGE_ON


def _plot_panel(
    *,
    panel: manage_figure.Panel,
    slice_panel: _SlicePanel,
    cmap_name: str,
    apply_log10: bool,
    cbar_percentile: float | None,
) -> None:
    sarray_2d = field_models.extract_2d_sarray(slice_panel.sfield_2d)
    latex_label = slice_panel.sfield_2d.latex_label
    colorbar_bounds = None
    if apply_log10:
        sarray_2d = guard_nonfinite_values.compute_safe_log10(numpy.abs(sarray_2d)).astype(numpy.float32)
        colorbar_label = rf"$\log_{{10}}({latex_label})$"
    else:
        colorbar_label = f"${latex_label}$"
        if cbar_percentile is not None:
            bound = float(numpy.percentile(numpy.abs(sarray_2d), cbar_percentile))
            colorbar_bounds = bounds_types.IncreasingBounds(
                lower=-bound,
                upper=bound,
            )
    x0_bounds, x1_bounds = slice_panel.sfield_2d.domain.domain_bounds
    array_axes = plot_data.ArrayAxes(
        data_format="xy",
        axis0_bounds=x0_bounds,
        axis1_bounds=x1_bounds,
    )
    plot_data.plot_2d_array(
        panel=panel,
        array_2d=sarray_2d,
        array_axes=array_axes,
        data_aspect_ratio="equal",
        colorbar_bounds=colorbar_bounds,
        palette_config=add_color.SequentialPaletteConfig(palette_name=cmap_name),
        add_colorbar=True,
        colorbar_label=colorbar_label,
        colorbar_side=box_positions.Positions.Side.Right,
    )
    panel.set_xlabel(r"$x_0$ (kpc)")
    panel.set_ylabel(r"$x_1$ (kpc)")
    annotate_panel.add_text(
        panel=panel,
        x_pos_fraction=0.035,
        y_pos_fraction=0.925,
        label=_get_orientation_label(slice_panel.slicer),
        x_alignment=box_positions.Positions.Side.Left,
        y_alignment=box_positions.Positions.Side.Top,
        box_alpha=0.5,
    )


def _render_field(
    *,
    field_name: str,
    slice_panels: list[_SlicePanel],
    snapshot_number: int,
    halo_index: int,
    apply_log10: bool,
    out_dir: Path,
) -> None:
    field_meta = slice_field_registry.AREPO_FIELD_LOOKUP[field_name]
    x0_length, x1_length = slice_panels[0].sfield_2d.domain.domain_lengths
    figure, panel_grid = manage_figure.create_figure_grid(
        num_panel_rows=len(slice_panels),
        num_panel_cols=1,
        panel_aspect_ratio=x0_length / x1_length,
    )
    for row_index, slice_panel in enumerate(slice_panels):
        _plot_panel(
            panel=panel_grid[row_index, 0],
            slice_panel=slice_panel,
            cmap_name=field_meta.cmap,
            apply_log10=apply_log10,
            cbar_percentile=field_meta.cbar_percentile,
        )
    orientation_part = "-".join(_get_orientation_label(_slice_panel.slicer) for _slice_panel in slice_panels)
    if apply_log10:
        log_prefix = "log10_"
    else:
        log_prefix = ""
    figure_name = f"{log_prefix}{field_name}-{orientation_part}-snap{snapshot_number:03d}-halo{halo_index}.png"
    manage_figure.save_and_close_figure(
        figure=figure,
        figure_path=out_dir / figure_name,
    )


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
        out_dir: Path,
        apply_log10: bool,
    ) -> None:
        self._data_directory = Path(data_directory)
        self._basename = basename
        self._halo_index = halo_index
        self._orientations = orientations
        self._npix = npix
        self._width_r200c = width_r200c
        self._apply_log10 = apply_log10
        self._out_dir = out_dir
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
        manage_log.log_task(f"snapshot {snapshot_number:03d}")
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
                slice_panels = [
                    _SlicePanel(
                        sfield_2d=_load_2d_sfield(_slicer, field_name, region=region),
                        slicer=_slicer,
                    )
                    for _slicer in slicers.values()
                ]
                _render_field(
                    field_name=field_name,
                    slice_panels=slice_panels,
                    snapshot_number=snapshot_number,
                    halo_index=self._halo_index,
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
        help="pixel resolution along x1, the shorter axis (default: 512)",
    )
    parser.add_argument(
        "--width",
        type=float,
        default=0.5,
        help="half-length of the field of view along x1, the shorter axis, as a fraction of R200c (default: 0.5)",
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
    style_figure.set_figure_params()
    args = _parse_args()
    manage_log.set_script_log_file_path(output_dir=args.out_dir)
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
