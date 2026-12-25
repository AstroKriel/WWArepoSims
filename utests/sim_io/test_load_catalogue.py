## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import pathlib
import tempfile
import unittest
from collections.abc import Generator
from contextlib import contextmanager

## third-party
import h5py
import numpy
from numpy.typing import NDArray

## local
from ww_arepo_sims.sim_io import load_catalogue, load_snapshot, make_region, make_slice

##
## === HELPERS
##

_SCALE_FACTOR = 0.5
_HUBBLE_PARAM = 0.7
_NUM_CELLS_PER_HALO = 2000
_CLOUD_RADIUS = 20.0

## subhalo 1 is a satellite in the group of subhalo 0; subhalo 2 is the primary of its own, smaller group
_SUBHALO_POSITIONS = numpy.array([[250.0, 250.0, 250.0], [500.0, 250.0, 250.0], [750.0, 750.0, 750.0]])
_SUBHALO_VELOCITIES = numpy.array([[10.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 30.0]])
_SUBHALO_GROUP_INDICES = numpy.array([0, 0, 1])
_GROUP_VIRIAL_RADII = numpy.array([200.0, 80.0])

## each halo's gas spins around its own axis, and has its own density
_SPIN_AXES = numpy.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
_DENSITIES = numpy.array([0.01, 0.02, 0.04])


def _write_metadata(
    hdf5_file: h5py.File,
    *,
    header: dict[str, object],
) -> None:
    hdf5_file.create_group("Config")
    hdf5_file.create_group("Header").attrs.update({"Time": _SCALE_FACTOR, "Redshift": 1.0, **header})
    hdf5_file.create_group("Parameters").attrs.update(
        {
            "HubbleParam": _HUBBLE_PARAM,
            "ComovingIntegrationOn": 1,
            "Omega0": 0.3,
            "OmegaBaryon": 0.05,
            "OmegaLambda": 0.7,
            "UnitLength_in_cm": 3.085678e21,
            "UnitMass_in_g": 1.989e43,
            "UnitVelocity_in_cm_per_s": 1e5,
        },
    )


def _write_catalogue(
    *,
    data_directory: pathlib.Path,
) -> None:
    num_groups = len(_GROUP_VIRIAL_RADII)
    num_subhalos = len(_SUBHALO_POSITIONS)
    with h5py.File(data_directory / "fof_subhalo_tab_001.hdf5", "w") as hdf5_file:
        _write_metadata(
            hdf5_file,
            header={
                "NumFiles": 1,
                "Ngroups_ThisFile": num_groups,
                "Ngroups_Total": num_groups,
                "Nsubgroups_ThisFile": num_subhalos,
                "Nsubgroups_Total": num_subhalos,
            },
        )
        hdf5_file["Group/Group_R_Crit200"] = _GROUP_VIRIAL_RADII
        hdf5_file["Subhalo/SubhaloGrNr"] = _SUBHALO_GROUP_INDICES
        hdf5_file["Subhalo/SubhaloPos"] = _SUBHALO_POSITIONS
        hdf5_file["Subhalo/SubhaloVel"] = _SUBHALO_VELOCITIES


def _write_snapshot(
    *,
    data_directory: pathlib.Path,
) -> None:
    """Write one cloud of cold, dense, spinning gas around each subhalo."""
    random_generator = numpy.random.default_rng(seed=0)
    grouped_positions: list[NDArray[numpy.float64]] = []
    grouped_velocities: list[NDArray[numpy.float64]] = []
    for subhalo_position, subhalo_velocity, spin_axis in zip(
        _SUBHALO_POSITIONS,
        _SUBHALO_VELOCITIES,
        _SPIN_AXES,
        strict=True,
    ):
        offsets = random_generator.uniform(-_CLOUD_RADIUS, _CLOUD_RADIUS, size=(_NUM_CELLS_PER_HALO, 3))
        grouped_positions.append(subhalo_position + offsets)
        ## arepo writes velocities divided by the square root of the scale factor
        peculiar_velocities = subhalo_velocity + 10.0 * numpy.cross(spin_axis, offsets)
        grouped_velocities.append(peculiar_velocities / numpy.sqrt(_SCALE_FACTOR))
    num_cells = len(_SUBHALO_POSITIONS) * _NUM_CELLS_PER_HALO
    cell_volume = (2.0 * _CLOUD_RADIUS)**3 / _NUM_CELLS_PER_HALO
    densities = numpy.repeat(_DENSITIES, _NUM_CELLS_PER_HALO)
    with h5py.File(data_directory / "snapshot_001.hdf5", "w") as hdf5_file:
        _write_metadata(
            hdf5_file,
            header={
                "NumFilesPerSnapshot": 1,
                "NumPart_ThisFile": numpy.array([num_cells, 0, 0, 0, 0, 0]),
                "NumPart_Total": numpy.array([num_cells, 0, 0, 0, 0, 0]),
                "MassTable": numpy.zeros(6),
                "BoxSize": 1000.0,
            },
        )
        hdf5_file["PartType0/Coordinates"] = numpy.concatenate(grouped_positions)
        hdf5_file["PartType0/Velocities"] = numpy.concatenate(grouped_velocities)
        hdf5_file["PartType0/Density"] = densities
        hdf5_file["PartType0/Masses"] = densities * cell_volume
        hdf5_file["PartType0/InternalEnergy"] = numpy.full(num_cells, 1.0)


@contextmanager
def _open_synthetic_snapshot() -> Generator[load_snapshot.ArepoSnapshot]:
    with tempfile.TemporaryDirectory() as directory_name:
        data_directory = pathlib.Path(directory_name)
        _write_catalogue(data_directory=data_directory)
        _write_snapshot(data_directory=data_directory)
        with load_snapshot.ArepoSnapshot(data_directory, 1) as snapshot:
            yield snapshot


##
## === TEST SUITE
##


class TestHaloProperties_SubhaloIndex(unittest.TestCase):

    def test_values_are_those_of_the_chosen_subhalo(
        self,
    ):
        comoving_to_kpc = _SCALE_FACTOR / _HUBBLE_PARAM
        with _open_synthetic_snapshot() as snapshot:
            for subhalo_index, group_index in enumerate(_SUBHALO_GROUP_INDICES):
                with self.subTest(subhalo_index=subhalo_index):
                    halo_properties = load_catalogue.load_halo_properties(
                        snapshot,
                        subhalo_index=subhalo_index,
                    )
                    numpy.testing.assert_allclose(
                        halo_properties.position,
                        _SUBHALO_POSITIONS[subhalo_index] * comoving_to_kpc,
                        rtol=1e-5,
                    )
                    numpy.testing.assert_allclose(
                        halo_properties.bulk_velocity,
                        _SUBHALO_VELOCITIES[subhalo_index],
                        rtol=1e-5,
                    )
                    numpy.testing.assert_allclose(
                        halo_properties.virial_radius,
                        _GROUP_VIRIAL_RADII[group_index] * comoving_to_kpc,
                        rtol=1e-5,
                    )

    def test_slicer_is_made_for_the_chosen_subhalo(
        self,
    ):
        with _open_synthetic_snapshot() as snapshot:
            for subhalo_index, spin_axis in enumerate(_SPIN_AXES):
                with self.subTest(subhalo_index=subhalo_index):
                    halo_properties = load_catalogue.load_halo_properties(
                        snapshot,
                        subhalo_index=subhalo_index,
                    )
                    slicer = make_slice.make_galaxy_slicer(
                        snapshot,
                        halo_properties=halo_properties,
                        width_r200c=0.05,
                        npix=8,
                    )
                    numpy.testing.assert_allclose(
                        make_slice._as_paicos_quantity(slicer._slicer.center).value,
                        _SUBHALO_POSITIONS[subhalo_index],
                    )
                    numpy.testing.assert_allclose(
                        slicer._bulk_velocity_kms,
                        _SUBHALO_VELOCITIES[subhalo_index],
                        rtol=1e-5,
                    )
                    alignment = numpy.dot(slicer._slicer.orientation.normal_vector, spin_axis)
                    self.assertGreater(float(alignment), 0.99)

    def test_region_and_gas_velocity_are_those_of_the_chosen_subhalo(
        self,
    ):
        with _open_synthetic_snapshot() as snapshot:
            for subhalo_index, density in enumerate(_DENSITIES):
                with self.subTest(subhalo_index=subhalo_index):
                    halo_properties = load_catalogue.load_halo_properties(
                        snapshot,
                        subhalo_index=subhalo_index,
                    )
                    region = make_region.make_galaxy_region(
                        snapshot,
                        halo_properties=halo_properties,
                        radius_r200c=0.1,
                    )
                    region_densities = region._selected["0_Density"].value
                    self.assertGreater(len(region_densities), 0)
                    numpy.testing.assert_allclose(region_densities, density)
                    ## the gas also spins, so its mean matches the subhalo's velocity only roughly
                    numpy.testing.assert_allclose(
                        snapshot.compute_bulk_velocity(halo_properties=halo_properties),
                        _SUBHALO_VELOCITIES[subhalo_index],
                        atol=8.0,
                    )


## } U-TEST
