## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import pathlib
import tempfile
import unittest
import unittest.mock

from collections import abc as collections_abc

## third-party
import numpy

## personal
from huginn import manage_log
from jormi.ww_fields import cartesian_axes

## local
from utests.sim_io.snapshots import write_plotfile
from ww_quokka_sims.sim_io.snapshots import field_registry, load_snapshot

##
## === HELPER FUNCTIONS
##

NUM_CELLS = 16
NUM_BOX_CELLS = 8
BAD_CELL = (1, 2, 3)

FIELDS_THAT_NEED_DENSITY = (
    "velocity",
    "velocity_magnitude",
    "kinetic_energy",
    "internal_energy",
    "pressure",
    "plasma_beta",
    "energy_ratio",
)


def create_sarray_lookup() -> dict[str, numpy.ndarray]:
    """Create random stored fields with a positive density and internal energy."""
    rng = numpy.random.default_rng(seed=7)
    sarray_shape = (NUM_CELLS, NUM_CELLS, NUM_CELLS)
    sarray_lookup = {
        "gasDensity": rng.uniform(0.5, 2.0, sarray_shape),
        "gasEnergy": rng.uniform(20.0, 30.0, sarray_shape),
    }
    for axis_label in ("x", "y", "z"):
        sarray_lookup[f"{axis_label}-GasMomentum"] = rng.uniform(-1.0, 1.0, sarray_shape)
        sarray_lookup[f"{axis_label}-BField"] = rng.uniform(-1.0, 1.0, sarray_shape)
    return sarray_lookup


def load_values(
    *,
    snapshot: load_snapshot.QuokkaSnapshot,
    field_name: str,
    path_name: str,
) -> list[numpy.ndarray]:
    """Load a field through one of the three paths, as one array per component."""
    registered_field = field_registry.REGISTERED_FIELD_LOOKUP[field_name]
    if path_name == "whole domain":
        return [registered_field.load(quokka_snapshot=snapshot).fdata.farray]
    elif path_name == "AMR leaves":
        amr_leaves = registered_field.load_amr_leaves(quokka_snapshot=snapshot)
        if isinstance(amr_leaves, dict):
            return [_comp_leaves.values for _comp_leaves in amr_leaves.values()]
        else:
            return [amr_leaves.values]
    else:
        native_slice = registered_field.load_native_slice(
            quokka_snapshot=snapshot,
            axis_to_slice=cartesian_axes.CartesianAxis_3D.X2,
            slice_coordinate=(BAD_CELL[2] + 0.5) / NUM_CELLS,
        )
        if isinstance(native_slice, dict):
            return [_comp_values for _comp_values, _ in native_slice.values()]
        else:
            return [native_slice[0]]


PATH_NAMES = ("whole domain", "AMR leaves", "native slice")

##
## === TEST SUITE
##


class TestBadStates(unittest.TestCase):

    def _open_snapshot(
        self,
        *,
        bad_value_lookup: collections_abc.Mapping[str, float],
    ) -> load_snapshot.QuokkaSnapshot:
        """Write a snapshot whose stored fields hold the given values in `BAD_CELL`."""
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        sarray_lookup = create_sarray_lookup()
        for stored_name, bad_value in bad_value_lookup.items():
            sarray_lookup[stored_name][BAD_CELL] = bad_value
        snapshot_dir = pathlib.Path(tmp_dir.name) / "plt00000"
        write_plotfile.write_plotfile(
            snapshot_dir=snapshot_dir,
            sarray_lookup=sarray_lookup,
            num_box_cells=NUM_BOX_CELLS,
            metadata_text="eos: {backend: ideal, gamma: 1.4}",
        )
        snapshot = load_snapshot.QuokkaSnapshot(
            snapshot_dir=snapshot_dir,
            verbose=False,
        )
        ## keep the dataset open for the whole test, since reopening it for every field is slow
        return self.enterContext(snapshot)

    def test_fields_that_need_density_stop_on_impossible_density(
        self,
    ):
        for bad_value, description in (
            (0.0, "zero"),
            (-1.0, "negative"),
            (numpy.nan, "NaN"),
            (
                numpy.inf,
                "infinite",
            ),
        ):
            snapshot = self._open_snapshot(bad_value_lookup={"gasDensity": bad_value})
            for field_name in FIELDS_THAT_NEED_DENSITY:
                for path_name in PATH_NAMES:
                    with self.subTest(
                            bad_value=bad_value,
                            field_name=field_name,
                            path_name=path_name,
                    ):
                        with self.assertRaisesRegex(ValueError, f"`density` is {description} in 1 cell"):
                            _ = load_values(
                                snapshot=snapshot,
                                field_name=field_name,
                                path_name=path_name,
                            )

    def test_box_by_box_velocity_stops_on_zero_density(
        self,
    ):
        snapshot = self._open_snapshot(bad_value_lookup={"gasDensity": 0.0})
        with self.assertRaisesRegex(ValueError, "`density` is zero"):
            _ = snapshot.compute_vorticity_vfield(use_chunked_reader=True)

    def test_alfven_velocity_stops_on_zero_density(
        self,
    ):
        snapshot = self._open_snapshot(bad_value_lookup={"gasDensity": 0.0})
        with self.assertRaisesRegex(ValueError, "(?s)cannot compute `alfven_velocity`.*`density` is zero"):
            _ = snapshot.compute_alfven_speed_vfield()

    def test_fields_that_do_not_need_density_ignore_it(
        self,
    ):
        snapshot = self._open_snapshot(bad_value_lookup={"gasDensity": 0.0})
        with unittest.mock.patch.object(manage_log, "log_outcome") as mock_log_outcome:
            for field_name in ("magnetic", "magnetic_energy"):
                for path_name in PATH_NAMES:
                    _ = load_values(
                        snapshot=snapshot,
                        field_name=field_name,
                        path_name=path_name,
                    )
        mock_log_outcome.assert_not_called()

    def test_stored_values_are_returned_as_they_are(
        self,
    ):
        snapshot = self._open_snapshot(bad_value_lookup={"gasDensity": 0.0})
        rho_sarray_3d = load_values(
            snapshot=snapshot,
            field_name="density",
            path_name="whole domain",
        )[0]
        self.assertEqual(rho_sarray_3d[BAD_CELL], 0.0)

    def test_error_lists_every_problem(
        self,
    ):
        snapshot = self._open_snapshot(bad_value_lookup={"gasDensity": 0.0, "x-GasMomentum": numpy.nan})
        with self.assertRaisesRegex(
                ValueError,
                r"`density` is zero in 1 cell\(s\), first at index \(1, 2, 3\);"
                r" `momentum` is NaN in 1 cell\(s\), first at index \(1, 2, 3\)",
        ):
            _ = snapshot.compute_velocity_vfield()

    def test_plasma_beta_is_infinite_without_a_magnetic_field(
        self,
    ):
        snapshot = self._open_snapshot(bad_value_lookup={"x-BField": 0.0, "y-BField": 0.0, "z-BField": 0.0})
        for path_name in PATH_NAMES:
            with self.subTest(path_name=path_name):
                with unittest.mock.patch.object(manage_log, "log_outcome") as mock_log_outcome:
                    beta_values = load_values(
                        snapshot=snapshot,
                        field_name="plasma_beta",
                        path_name=path_name,
                    )[0]
                self.assertEqual(numpy.count_nonzero(numpy.isposinf(beta_values)), 1)
                self.assertEqual(numpy.count_nonzero(numpy.isfinite(beta_values)), beta_values.size - 1)
                mock_log_outcome.assert_called_once()
                self.assertIn("exactly zero in 1 cell", mock_log_outcome.call_args.args[0])

    def test_plasma_beta_stops_on_zero_over_zero(
        self,
    ):
        momentum_sq = sum(
            create_sarray_lookup()[f"{_axis}-GasMomentum"][BAD_CELL]**2 for _axis in ("x", "y", "z")
        )
        self.assertGreater(momentum_sq, 0.0)
        bad_value_lookup = {
            f"{_axis}-{_name}": 0.0
            for _axis in ("x", "y", "z")
            for _name in ("BField", "GasMomentum")
        }
        snapshot = self._open_snapshot(bad_value_lookup={**bad_value_lookup, "gasEnergy": 0.0})
        for path_name in PATH_NAMES:
            with self.subTest(path_name=path_name):
                with self.assertRaisesRegex(ValueError, "zero divided by zero in 1 cell"):
                    _ = load_values(
                        snapshot=snapshot,
                        field_name="plasma_beta",
                        path_name=path_name,
                    )

    def test_negative_pressure_is_returned_with_a_warning_but_stops_plasma_beta(
        self,
    ):
        snapshot = self._open_snapshot(bad_value_lookup={"gasEnergy": -5.0})
        for path_name in PATH_NAMES:
            with self.subTest(path_name=path_name):
                with unittest.mock.patch.object(manage_log, "log_outcome") as mock_log_outcome:
                    pressure_values = load_values(
                        snapshot=snapshot,
                        field_name="pressure",
                        path_name=path_name,
                    )[0]
                self.assertEqual(numpy.count_nonzero(pressure_values < 0.0), 1)
                self.assertIn("1 negative value", mock_log_outcome.call_args.args[0])
                with self.assertRaisesRegex(ValueError, "`pressure` is negative in 1 cell"):
                    _ = load_values(
                        snapshot=snapshot,
                        field_name="plasma_beta",
                        path_name=path_name,
                    )

    def test_nan_is_reported_as_nan(
        self,
    ):
        snapshot = self._open_snapshot(bad_value_lookup={"gasDensity": numpy.nan})
        for path_name in PATH_NAMES:
            with self.subTest(path_name=path_name):
                with unittest.mock.patch.object(manage_log, "log_outcome") as mock_log_outcome:
                    _ = load_values(
                        snapshot=snapshot,
                        field_name="density",
                        path_name=path_name,
                    )
                warning = mock_log_outcome.call_args.args[0]
                self.assertIn("1 NaN value", warning)
                self.assertNotIn("negative", warning)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    _ = unittest.main()

## } U-TEST
