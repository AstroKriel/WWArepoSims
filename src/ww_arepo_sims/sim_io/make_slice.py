## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

## third-party
import numpy
import paicos
from numpy.typing import NDArray

## personal (local)
from jormi.ww_io import manage_log

if TYPE_CHECKING:
    from ww_arepo_sims.sim_io.load_catalogue import HaloProperties
    from ww_arepo_sims.sim_io.load_snapshot import ArepoSnapshot

##
## === CONSTANTS
##

_GAMMA                          = 5.0 / 3.0
_MU                             = 0.6
_M_PROTON_G                     = 1.6726219e-24
_K_BOLTZMANN_CGS                = 1.380649e-16
_TEMPERATURE_CONVERSION_FACTOR  = float((_GAMMA - 1.0) * _MU * _M_PROTON_G / _K_BOLTZMANN_CGS)

##
## === DATA STRUCTURES
##


@dataclass(frozen=True)
class GalaxySlice:
    """
    Face-on or edge-on MHD slice of a galaxy.

    Primitive fields are sliced directly from the Voronoi mesh via paicos.
    Derived fields (temperature, plasma_beta) are computed from the sliced
    primitives in 2D rather than pre-registered in the paicos snapshot, so
    derivations run on O(npix^2) values rather than O(N_cells).

    All arrays contain physical units and no astropy quantities.

    Fields
    ---
    - `density`, `internal_energy`:
        Volume-weighted cell averages on the pixel grid; shape (npix_y, npix_x).
    - `magnetic_field`, `velocity`:
        Volume-weighted vector averages; shape (npix_y, npix_x, 3).
    - `temperature`, `thermal_pressure`, `magnetic_energy_density`, `plasma_beta`:
        Derived from sliced primitives in 2D.
    - `extent_kpc`:
        `(x_min, x_max, y_min, y_max)` of the field of view, physical kpc.
    """

    snapshot_number:         int
    is_face_on:              bool
    extent_kpc:              NDArray[numpy.float64]   # (4,)
    ## primitives
    density:                 NDArray[numpy.float32]   # (npix_y, npix_x), g cm^-3
    internal_energy:         NDArray[numpy.float32]   # (npix_y, npix_x), erg g^-1
    magnetic_field:          NDArray[numpy.float32]   # (npix_y, npix_x, 3), Gauss
    velocity:                NDArray[numpy.float32]   # (npix_y, npix_x, 3), km s^-1
    ## derived in 2D
    temperature:             NDArray[numpy.float32]   # (npix_y, npix_x), K
    thermal_pressure:        NDArray[numpy.float32]   # (npix_y, npix_x), dyn cm^-2
    magnetic_energy_density: NDArray[numpy.float32]   # (npix_y, npix_x), erg cm^-3
    plasma_beta:             NDArray[numpy.float32]   # (npix_y, npix_x), dimensionless

##
## === FUNCTIONS
##


def make_galaxy_slice(
    snapshot: "ArepoSnapshot",
    *,
    halo_properties: "HaloProperties",
    is_face_on: bool = True,
    width_r200c: float = 0.5,
    aspect: float = 2.0,
    npix: int = 512,
) -> GalaxySlice:
    """
    Build a face-on or edge-on MHD slice centred on the galaxy.

    Slices the raw primitive fields from the Voronoi mesh via `paicos.Slicer`,
    then derives thermal and magnetic quantities from the 2D pixel arrays.
    No derived fields are registered into the paicos snapshot.

    Parameters
    ---
    - `snapshot`:
        Open `ArepoSnapshot` instance.
    - `halo_properties`:
        Galaxy-frame reference from `load_catalogue.load_halo_properties`.
    - `is_face_on`:
        `True` for face-on (disc normal along angular momentum); `False` for edge-on.
    - `width_r200c`:
        Half-height of the field of view as a fraction of R200c.
    - `aspect`:
        Width-to-height ratio of the field of view; default 2.0.
    - `npix`:
        Pixel resolution along the shorter (height) axis.
    """
    paicos_snapshot = snapshot._require_open()  # type: ignore[attr-defined]

    ##
    ## --- orientation and slicer
    ##

    manage_log.log_task(text="computing disc orientation")
    orientation = snapshot.compute_disc_orientation(
        halo_properties=halo_properties,
        is_face_on=is_face_on,
    )

    manage_log.log_task(text="building slicer")
    ## read r200c in paicos comoving units to stay consistent with the coordinate system
    r200c_comoving = paicos_snapshot.Cat.Group["Group_R_Crit200"][0]
    half_height    = width_r200c * r200c_comoving
    half_width     = aspect * half_height
    widths = numpy.array([float(half_width.value)  * 2.0,
                          float(half_height.value) * 2.0,
                          0.0]) * half_height.uq
    centre_comoving = paicos_snapshot.Cat.Sub["SubhaloPos"][0]
    slicer = paicos.Slicer(paicos_snapshot, centre_comoving, widths, orientation, npix=npix)

    ##
    ## --- slice primitives
    ##

    manage_log.log_task(text="slicing primitive fields")
    density_2d         = slicer.slice_variable("0_Density").to_physical.to("g cm^-3").value
    internal_energy_2d = slicer.slice_variable("0_InternalEnergy").to_physical.to("erg g^-1").value
    b_field_2d         = slicer.slice_variable("0_MagneticField").to_physical.to("gauss").value

    ## subtract subhalo bulk velocity to show kinematics relative to the galaxy frame
    velocity_centre = paicos_snapshot.Cat.Sub["SubhaloVel"][0].to_physical.to("km s^-1").value
    velocity_2d     = (
        slicer.slice_variable("0_Velocities").to_physical.to("km s^-1").value
        - velocity_centre[numpy.newaxis, numpy.newaxis, :]
    )

    extent_kpc = slicer.centered_extent.to("kpc").to_physical.value

    ##
    ## --- derive in 2D
    ##

    temperature_2d        = (_TEMPERATURE_CONVERSION_FACTOR * internal_energy_2d).astype(numpy.float32)
    thermal_pressure_2d   = ((_GAMMA - 1.0) * density_2d * internal_energy_2d).astype(numpy.float32)
    b_magnitude_sq_2d     = numpy.sum(b_field_2d ** 2, axis=-1)
    magnetic_pressure_2d  = (b_magnitude_sq_2d / (8.0 * numpy.pi)).astype(numpy.float32)
    with numpy.errstate(divide="ignore", invalid="ignore"):
        plasma_beta_2d = (thermal_pressure_2d / magnetic_pressure_2d).astype(numpy.float32)

    return GalaxySlice(
        snapshot_number          = snapshot.snapshot_number,
        is_face_on               = is_face_on,
        extent_kpc               = extent_kpc.astype(numpy.float64),
        density                  = density_2d.astype(numpy.float32),
        internal_energy          = internal_energy_2d.astype(numpy.float32),
        magnetic_field           = b_field_2d.astype(numpy.float32),
        velocity                 = velocity_2d.astype(numpy.float32),
        temperature              = temperature_2d,
        thermal_pressure         = thermal_pressure_2d,
        magnetic_energy_density  = magnetic_pressure_2d,
        plasma_beta              = plasma_beta_2d,
    )

## } MODULE
