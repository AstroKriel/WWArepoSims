## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from typing import Protocol

## third-party
import numpy
from numpy.typing import NDArray

##
## === PROTOCOL
##


class SnapshotProtocol(Protocol):
    """
    Structural type expected by all `_Derive*` mixin classes.

    Any class implementing these properties can be used as the base for the
    mixin-based derived field system. Implemented by `ArepoSnapshot`.
    """

    @property
    def density(
        self,
    ) -> NDArray[numpy.float32]:
        ...

    @property
    def internal_energy(
        self,
    ) -> NDArray[numpy.float32]:
        ...

    @property
    def magnetic_field(
        self,
    ) -> NDArray[numpy.float32]:
        ...

    @property
    def masses(
        self,
    ) -> NDArray[numpy.float32]:
        ...

    @property
    def positions(
        self,
    ) -> NDArray[numpy.float32]:
        ...

    @property
    def velocities(
        self,
    ) -> NDArray[numpy.float32]:
        ...


## } MODULE
