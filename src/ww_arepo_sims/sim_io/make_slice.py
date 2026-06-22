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

_GAMMA = 5.0 / 3.0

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

    All arrays contain physical units (no astropy quantities).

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

    snap_number:           int
    is_face_on:            bool
    extent_kpc:            NDArray[numpy.float64]    # (4,)
    ## primitives
    density:               NDArray[numpy.float32]    # (npix_y, npix_x), g cm^-3
    internal_energy:       NDArray[numpy.float32]    # (npix_y, npix_x), erg g^-1
    magnetic_field:        NDArray[numpy.float32]    # (npix_y, npix_x, 3), Gauss
    velocity:              NDArray[numpy.float32]    # (npix_y, npix_x, 3), km s^-1
    ## derived in 2D
    temperature:           NDArray[numpy.float32]    # (npix_y, npix_x), K
    thermal_pressure:      NDArray[numpy.float32]    # (npix_y, npix_x), dyn cm^-2
    magnetic_energy_density: NDArray[numpy.float32]  # (npix_y, npix_x), erg cm^-3
    plasma_beta:           NDArray[numpy.float32]    # (npix_y, npix_x), dimensionless

##
## === CONSTANTS FOR DERIVATIONS
##

_MU              = 0.6
_M_PROTON_G      = 1.6726219e-24
_K_BOLTZMANN_CGS = 1.380649e-16

##
## === FUNCTIONS
##


def make_galaxy_slice(
    snap: "ArepoSnapshot",
    *,
    halo: "HaloProperties",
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
    - `snap`:
        Open `ArepoSnapshot` instance.
    - `halo`:
        Galaxy-frame reference from `load_catalogue.load_halo_properties`.
    - `is_face_on`:
        `True` for face-on (normal along disc angular momentum); `False` for edge-on.
    - `width_r200c`:
        Half-height of the field of view as a fraction of R200c.
    - `aspect`:
        Width-to-height ratio of the field of view; default 2.0.
    - `npix`:
        Pixel resolution along the shorter (height) axis.
    """
    paicos_snap = snap._require_open()  # type: ignore[attr-defined]

    ##
    ## --- orientation and slicer
    ##

    manage_log.log_task(text="computing disc orientation")
    orientation = snap.compute_disc_orientation(halo=halo, is_face_on=is_face_on)

    manage_log.log_task(text="building slicer")
    ## read r200c in paicos units to stay in the comoving unit system
    r200c_paicos = paicos_snap.Cat.Group["Group_R_Crit200"][0]
    half_h = width_r200c * r200c_paicos
    half_w = aspect * half_h
    widths = numpy.array([float(half_w.value) * 2.0,
                          float(half_h.value) * 2.0,
                          0.0]) * half_h.uq
    centre = paicos_snap.Cat.Sub["SubhaloPos"][0]
    slicer = paicos.Slicer(paicos_snap, centre, widths, orientation, npix=npix)

    ##
    ## --- slice primitives
    ##

    manage_log.log_task(text="slicing primitive fields")
    rho_2d = slicer.slice_variable("0_Density").to_physical.to("g cm^-3").value
    u_2d   = slicer.slice_variable("0_InternalEnergy").to_physical.to("erg g^-1").value
    B_2d   = slicer.slice_variable("0_MagneticField").to_physical.to("gauss").value
    ## velocity subtracted relative to halo bulk to show disc kinematics
    v_paicos = slicer.slice_variable("0_Velocities").to_physical
    vel_centre = paicos_snap.Cat.Sub["SubhaloVel"][0].to_physical.to("km s^-1").value
    v_2d = v_paicos.to("km s^-1").value - vel_centre[numpy.newaxis, numpy.newaxis, :]

    extent_kpc = slicer.centered_extent.to("kpc").to_physical.value

    ##
    ## --- derive in 2D
    ##

    T_factor = float((_GAMMA - 1.0) * _MU * _M_PROTON_G / _K_BOLTZMANN_CGS)
    T_2d     = (T_factor * u_2d).astype(numpy.float32)
    P_th_2d  = ((_GAMMA - 1.0) * rho_2d * u_2d).astype(numpy.float32)
    B_sq_2d  = numpy.sum(B_2d ** 2, axis=-1)
    P_mag_2d = (B_sq_2d / (8.0 * numpy.pi)).astype(numpy.float32)
    with numpy.errstate(divide="ignore", invalid="ignore"):
        beta_2d = (P_th_2d / P_mag_2d).astype(numpy.float32)

    return GalaxySlice(
        snap_number           = snap.snap_number,
        is_face_on            = is_face_on,
        extent_kpc            = extent_kpc.astype(numpy.float64),
        density               = rho_2d.astype(numpy.float32),
        internal_energy       = u_2d.astype(numpy.float32),
        magnetic_field        = B_2d.astype(numpy.float32),
        velocity              = v_2d.astype(numpy.float32),
        temperature           = T_2d,
        thermal_pressure      = P_th_2d,
        magnetic_energy_density = P_mag_2d,
        plasma_beta           = beta_2d,
    )

## } MODULE
