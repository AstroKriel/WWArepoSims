## { MODULE

##
## === DEPENDENCIES
##

## third-party
import numpy
import paicos
from numpy.typing import NDArray

## personal (local)
from jormi.ww_io import manage_log

##
## === CONSTANTS
##

_INNER_RADIUS_FRACTION            = 0.1    # select cells within 0.1 * R200c
_DENSITY_THRESHOLD_MSUN_PER_KPC3  = 1e7
_TEMPERATURE_THRESHOLD_K          = 1e6

##
## === MIXIN
##


class _DeriveHaloProperties:
    """
    Galaxy-frame properties derived from snapshot cell data.

    Methods in this mixin take a `HaloProperties` argument (from
    `load_catalogue.load_halo_properties`) to define the reference frame. They
    operate on a pre-filtered inner-halo cell subset, not all N cells, so the
    per-call cost is low enough for use on the slicing path.
    """

    def compute_disc_orientation(
        self,
        *,
        halo: "HaloProperties",  # type: ignore[name-defined]
        is_face_on: bool = True,
        density_threshold: float = _DENSITY_THRESHOLD_MSUN_PER_KPC3,
        temperature_threshold: float = _TEMPERATURE_THRESHOLD_K,
    ) -> "paicos.Orientation":
        """
        Return a `paicos.Orientation` from the angular momentum of cold dense disc gas.

        Selects gas cells within `0.1 * R200c`, then applies density and
        temperature thresholds to isolate the cold dense phase. The total angular
        momentum of that phase defines the disc normal. Falls back to the z-axis
        if no qualifying cells are found.

        Parameters
        ---
        - `halo`:
            Galaxy-frame reference properties from `load_catalogue.load_halo_properties`.
        - `is_face_on`:
            `True` sets the orientation normal along `L`; `False` rotates 90 deg
            for an edge-on view.
        - `density_threshold`:
            Minimum density for cold gas selection, M_sun kpc^-3.
        - `temperature_threshold`:
            Maximum temperature for cold gas selection, K.
        """
        snap = self._require_open()  # type: ignore[attr-defined]

        ## read r200c directly from catalogue to keep units in paicos comoving system;
        ## halo.r200c is already stripped to physical kpc and cannot be passed to paicos util
        centre_paicos = snap.Cat.Sub["SubhaloPos"][0]
        r200c_paicos  = snap.Cat.Group["Group_R_Crit200"][0]
        inner_r       = _INNER_RADIUS_FRACTION * r200c_paicos

        inner_indices = paicos.util.get_index_of_radial_range(
            snap["0_Coordinates"],
            centre_paicos,
            0 * snap.length,
            inner_r,
        )
        inner_snap = snap.select(inner_indices, parttype=0)

        from astropy import units as u
        rho_msun_kpc3 = (
            inner_snap["0_Density"]
            .to_physical.to(u.M_sun / u.kpc ** 3)
        )
        T_K = inner_snap["0_Temperatures"].to_physical.to(u.K)
        cold_mask = (
            (rho_msun_kpc3 > density_threshold * inner_snap.uq("M_sun / kpc^3"))
            & (T_K < temperature_threshold * inner_snap.uq("K"))
        )
        cold_indices = numpy.where(cold_mask)[0]
        cold_snap = inner_snap.select(cold_indices, parttype=0)

        num_cold = len(cold_snap["0_Masses"])
        manage_log.log_note(text=f"cold dense gas cells selected: {num_cold}.")

        if num_cold == 0:
            manage_log.log_hint(
                text="no cold dense gas found; defaulting to z-axis orientation.",
            )
            L = numpy.array([0.0, 0.0, 1.0])
        else:
            vel_centre = snap.Cat.Sub["SubhaloVel"][0]
            pos  = cold_snap["0_Coordinates"][:] - centre_paicos
            vel  = cold_snap["0_Velocities"][:].to_physical - vel_centre
            mass = cold_snap["0_Masses"]
            L_vecs = numpy.cross(pos, vel * mass[:, None])
            L = numpy.sum(L_vecs, axis=0)
            norm = numpy.linalg.norm(L)
            if norm > 0:
                L = L / norm

        if is_face_on:
            return paicos.Orientation(normal_vector=L)
        orientation = paicos.Orientation(perp_vector1=L)
        orientation.rotate_around_normal_vector(degrees=90)
        return orientation

    def compute_bulk_velocity(
        self,
        *,
        halo: "HaloProperties",  # type: ignore[name-defined]
        inner_radius_fraction: float = _INNER_RADIUS_FRACTION,
    ) -> NDArray[numpy.float32]:
        """
        Return the mass-weighted bulk velocity of gas within `inner_radius_fraction * R200c`.

        Falls back to `halo.velocity` if no cells are found in the inner region.

        Parameters
        ---
        - `halo`:
            Galaxy-frame reference properties from `load_catalogue.load_halo_properties`.
        - `inner_radius_fraction`:
            Selection radius as a fraction of R200c.
        """
        snap = self._require_open()  # type: ignore[attr-defined]
        centre_paicos = snap.Cat.Sub["SubhaloPos"][0]
        r200c_paicos  = snap.Cat.Group["Group_R_Crit200"][0]

        inner_indices = paicos.util.get_index_of_radial_range(
            snap["0_Coordinates"],
            centre_paicos,
            0 * snap.length,
            inner_radius_fraction * r200c_paicos,
        )
        inner_snap = snap.select(inner_indices, parttype=0)

        masses = inner_snap["0_Masses"].to_physical.to("M_sun").value
        if masses.size == 0:
            manage_log.log_hint(
                text="no cells in inner halo; returning subhalo bulk velocity.",
            )
            return halo.velocity.copy()

        vel = inner_snap["0_Velocities"].to_physical.to("km s^-1").value
        v_bulk = numpy.average(vel, axis=0, weights=masses)
        return v_bulk.astype(numpy.float32)

## } MODULE
