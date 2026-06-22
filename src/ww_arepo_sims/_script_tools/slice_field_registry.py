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
_DIVERGING_CMAP  = "cmr.iceburn"

##
## === FIELD REGISTRY
##


@dataclass(frozen=True)
class FieldEntry:
    loader:      Callable
    cmap:        str
    latex_label: str
    is_vector:   bool = False


AREPO_FIELD_LOOKUP: dict[str, FieldEntry] = {
    "density": FieldEntry(
        loader      = GalaxySlicer.slice_density,
        cmap        = _SEQUENTIAL_CMAP,
        latex_label = r"\rho",
    ),
    "internal_energy": FieldEntry(
        loader      = GalaxySlicer.slice_internal_energy,
        cmap        = _SEQUENTIAL_CMAP,
        latex_label = r"u",
    ),
    "magnetic_field": FieldEntry(
        loader      = GalaxySlicer.slice_magnetic_field,
        cmap        = _SEQUENTIAL_CMAP,
        latex_label = r"\vec{b}",
        is_vector   = True,
    ),
    "velocity": FieldEntry(
        loader      = GalaxySlicer.slice_velocity,
        cmap        = _DIVERGING_CMAP,
        latex_label = r"\vec{v}",
        is_vector   = True,
    ),
    "temperature": FieldEntry(
        loader      = GalaxySlicer.compute_temperature,
        cmap        = _SEQUENTIAL_CMAP,
        latex_label = r"T",
    ),
    "thermal_pressure": FieldEntry(
        loader      = GalaxySlicer.compute_thermal_pressure,
        cmap        = _SEQUENTIAL_CMAP,
        latex_label = r"p_\mathrm{th}",
    ),
    "magnetic_field_magnitude": FieldEntry(
        loader      = GalaxySlicer.compute_magnetic_field_magnitude,
        cmap        = _SEQUENTIAL_CMAP,
        latex_label = r"|\vec{b}|",
    ),
    "magnetic_energy_density": FieldEntry(
        loader      = GalaxySlicer.compute_magnetic_energy_density,
        cmap        = _SEQUENTIAL_CMAP,
        latex_label = r"E_\mathrm{mag}",
    ),
    "plasma_beta": FieldEntry(
        loader      = GalaxySlicer.compute_plasma_beta,
        cmap        = _DIVERGING_CMAP,
        latex_label = r"\beta",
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
