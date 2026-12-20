## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from collections.abc import Callable
from dataclasses import dataclass

## local
from ww_arepo_sims.sim_io.make_slice import GalaxySlicer

##
## === DEFAULT COLORMAPS
##

_SEQUENTIAL_CMAP = "cmr.lavender"
_DIVERGING_CMAP = "cmr.iceburn"

##
## === FIELD REGISTRY
##


@dataclass(frozen=True)
class FieldEntry:
    loader: Callable
    cmap: str
    needs_region: bool = False
    ## if set, clip the colorbar to [-p, p] where p is this percentile of |data|, symmetric
    ## about zero; guards against a handful of outlier pixels (e.g. an ill-conditioned WLS
    ## gradient cell) swamping the linear scale and hiding the rest of the field
    cbar_percentile: float | None = None


AREPO_FIELD_LOOKUP: dict[str, FieldEntry] = {
    "density":
    FieldEntry(
        loader=GalaxySlicer.slice_density_sfield,
        cmap=_SEQUENTIAL_CMAP,
    ),
    "internal_energy":
    FieldEntry(
        loader=GalaxySlicer.slice_internal_energy_sfield,
        cmap=_SEQUENTIAL_CMAP,
    ),
    "magnetic_field":
    FieldEntry(
        loader=GalaxySlicer.compute_magnetic_field_magnitude_sfield,
        cmap=_SEQUENTIAL_CMAP,
    ),
    "velocity":
    FieldEntry(
        loader=GalaxySlicer.compute_velocity_magnitude_sfield,
        cmap=_DIVERGING_CMAP,
    ),
    "temperature":
    FieldEntry(
        loader=GalaxySlicer.compute_temperature_sfield,
        cmap=_SEQUENTIAL_CMAP,
    ),
    "thermal_pressure":
    FieldEntry(
        loader=GalaxySlicer.compute_thermal_pressure_sfield,
        cmap=_SEQUENTIAL_CMAP,
    ),
    "magnetic_field_magnitude":
    FieldEntry(
        loader=GalaxySlicer.compute_magnetic_field_magnitude_sfield,
        cmap=_SEQUENTIAL_CMAP,
    ),
    "magnetic_energy_density":
    FieldEntry(
        loader=GalaxySlicer.compute_magnetic_energy_density_sfield,
        cmap=_SEQUENTIAL_CMAP,
    ),
    "plasma_beta":
    FieldEntry(
        loader=GalaxySlicer.compute_plasma_beta_sfield,
        cmap=_DIVERGING_CMAP,
    ),
    "velocity_divergence":
    FieldEntry(
        loader=GalaxySlicer.compute_velocity_vfield_divergence,
        cmap=_DIVERGING_CMAP,
        needs_region=True,
        cbar_percentile=99.0,
    ),
    "stretching_term":
    FieldEntry(
        loader=GalaxySlicer.compute_stretching_term_fields,
        cmap=_DIVERGING_CMAP,
        needs_region=True,
        cbar_percentile=99.0,
    ),
}

##
## === VALIDATION
##


def validate_fields(
    field_names: list[str] | tuple[str, ...] | None,
) -> None:
    valid_field_names = set(AREPO_FIELD_LOOKUP.keys())
    if not field_names or not set(field_names).issubset(valid_field_names):
        raise ValueError(f"Provide fields via --fields from: {sorted(valid_field_names)}")


## } MODULE
