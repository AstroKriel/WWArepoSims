## { MODULE

##
## === DEPENDENCIES
##

## third-party
import numpy
from numpy.typing import NDArray

##
## === MIXIN
##


class _DeriveHaloProperties:
    """
    Mixin: galaxy-frame orientation and centre-of-mass velocity relative to the halo.

    Expects the concrete class to expose `positions`, `velocities`, `masses`, and
    `density` as per `SnapshotProtocol`.
    """

    @property
    def disc_orientation(self) -> NDArray[numpy.float64]:
        """
        Unit vector normal to the stellar/cold-gas disc; shape (3,).

        Computed from the mass-weighted angular momentum of cold dense gas cells
        (T < 1e4 K, rho > rho_crit), subtracted relative to the halo centre of
        mass velocity. See `_compute_disc_orientation`.
        """
        raise NotImplementedError

    @property
    def centre_of_mass_velocity(self) -> NDArray[numpy.float32]:
        """Mass-weighted velocity of all gas cells within 0.1 R200c; shape (3,)."""
        raise NotImplementedError

## } MODULE
