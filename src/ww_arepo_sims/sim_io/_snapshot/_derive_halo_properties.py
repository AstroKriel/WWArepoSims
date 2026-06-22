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

_INNER_RADIUS_FRACTION           = 0.1
_DENSITY_THRESHOLD_MSUN_PER_KPC3 = 1e7
_TEMPERATURE_THRESHOLD_K         = 1e6

##
## === MIXIN
##


class _DeriveHaloProperties:
    """
    Galaxy-frame properties derived from snapshot cell data.

    Methods take a `HaloProperties` argument to define the reference frame and
    operate on a pre-filtered inner-halo cell subset, not all N cells, so the
    per-call cost is acceptable on the slicing path.
    """

    def compute_disc_orientation(
        self,
        *,
        halo_properties: "HaloProperties",  # type: ignore[name-defined]
        is_face_on: bool = True,
        density_threshold: float = _DENSITY_THRESHOLD_MSUN_PER_KPC3,
        temperature_threshold: float = _TEMPERATURE_THRESHOLD_K,
    ) -> "paicos.Orientation":
        """
        Return a `paicos.Orientation` from the angular momentum of cold dense disc gas.

        Selects gas cells within `0.1 * R200c`, applies density and temperature
        thresholds to isolate the cold dense phase, and orients the slice along
        the total angular momentum of that phase. Falls back to the z-axis if no
        qualifying cells are found.

        Parameters
        ---
        - `halo_properties`:
            Galaxy-frame reference from `load_catalogue.load_halo_properties`.
        - `is_face_on`:
            `True` sets the normal along the angular momentum vector (face-on);
            `False` rotates 90 deg for an edge-on view.
        - `density_threshold`:
            Minimum density for cold gas selection, M_sun kpc^-3.
        - `temperature_threshold`:
            Maximum temperature for cold gas selection, K.
        """
        paicos_snapshot = self._require_open()  # type: ignore[attr-defined]

        ## read r200c in paicos comoving units so the radial selection stays consistent
        centre_comoving = paicos_snapshot.Cat.Sub["SubhaloPos"][0]
        r200c_comoving  = paicos_snapshot.Cat.Group["Group_R_Crit200"][0]
        inner_radius    = _INNER_RADIUS_FRACTION * r200c_comoving

        inner_indices = paicos.util.get_index_of_radial_range(
            paicos_snapshot["0_Coordinates"],
            centre_comoving,
            0 * paicos_snapshot.length,
            inner_radius,
        )
        inner_snapshot = paicos_snapshot.select(inner_indices, parttype=0)

        from astropy import units as astropy_units
        density_msun_kpc3 = (
            inner_snapshot["0_Density"]
            .to_physical.to(astropy_units.M_sun / astropy_units.kpc ** 3)
        )
        temperature_k = inner_snapshot["0_Temperatures"].to_physical.to(astropy_units.K)
        cold_mask = (
            (density_msun_kpc3  > density_threshold  * inner_snapshot.uq("M_sun / kpc^3"))
            & (temperature_k    < temperature_threshold * inner_snapshot.uq("K"))
        )
        cold_indices   = numpy.where(cold_mask)[0]
        cold_snapshot  = inner_snapshot.select(cold_indices, parttype=0)
        number_cold    = len(cold_snapshot["0_Masses"])

        manage_log.log_note(text=f"cold dense gas cells selected: {number_cold}.")

        if number_cold == 0:
            manage_log.log_hint(
                text="no cold dense gas found; defaulting to z-axis orientation.",
            )
            angular_momentum = numpy.array([0.0, 0.0, 1.0])
        else:
            velocity_centre          = paicos_snapshot.Cat.Sub["SubhaloVel"][0]
            positions                = cold_snapshot["0_Coordinates"][:] - centre_comoving
            velocities               = cold_snapshot["0_Velocities"][:].to_physical - velocity_centre
            masses                   = cold_snapshot["0_Masses"]
            angular_momentum_vectors = numpy.cross(positions, velocities * masses[:, None])
            angular_momentum         = numpy.sum(angular_momentum_vectors, axis=0)
            magnitude                = numpy.linalg.norm(angular_momentum)
            if magnitude > 0:
                angular_momentum = angular_momentum / magnitude

        if is_face_on:
            return paicos.Orientation(normal_vector=angular_momentum)
        orientation = paicos.Orientation(perp_vector1=angular_momentum)
        orientation.rotate_around_normal_vector(degrees=90)
        return orientation

    def compute_bulk_velocity(
        self,
        *,
        halo_properties: "HaloProperties",  # type: ignore[name-defined]
        inner_radius_fraction: float = _INNER_RADIUS_FRACTION,
    ) -> NDArray[numpy.float32]:
        """
        Return the mass-weighted bulk velocity of gas within `inner_radius_fraction * R200c`.

        Falls back to `halo_properties.bulk_velocity` if no cells are found in the inner region.

        Parameters
        ---
        - `halo_properties`:
            Galaxy-frame reference from `load_catalogue.load_halo_properties`.
        - `inner_radius_fraction`:
            Selection radius as a fraction of R200c.
        """
        paicos_snapshot = self._require_open()  # type: ignore[attr-defined]
        centre_comoving = paicos_snapshot.Cat.Sub["SubhaloPos"][0]
        r200c_comoving  = paicos_snapshot.Cat.Group["Group_R_Crit200"][0]

        inner_indices = paicos.util.get_index_of_radial_range(
            paicos_snapshot["0_Coordinates"],
            centre_comoving,
            0 * paicos_snapshot.length,
            inner_radius_fraction * r200c_comoving,
        )
        inner_snapshot = paicos_snapshot.select(inner_indices, parttype=0)
        masses = inner_snapshot["0_Masses"].to_physical.to("M_sun").value

        if masses.size == 0:
            manage_log.log_hint(
                text="no cells in inner halo; returning subhalo bulk velocity.",
            )
            return halo_properties.bulk_velocity.copy()

        velocities = inner_snapshot["0_Velocities"].to_physical.to("km s^-1").value
        bulk_velocity = numpy.average(velocities, axis=0, weights=masses)
        return bulk_velocity.astype(numpy.float32)

## } MODULE
