## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import argparse
import pathlib
import tempfile
import unittest
import unittest.mock

## third-party
import numpy

## personal
from huginn import manage_log
from jormi.ww_fields import cartesian_axes
from jormi.ww_fields.uniform_grid.fields_3d import domain_models

## local
from utests.sim_io.snapshots import write_plotfile
from ww_quokka_sims._scripts.snapshot_tools import cli
from ww_quokka_sims.sim_io.snapshots import equation_of_state, field_registry, load_snapshot

##
## === HELPERS
##

NUM_CELLS = 8
SLICE_INDEX = 2

IDEAL_TEXT = "eos: {backend: ideal, gamma: 2}"
ISOTHERMAL_TEXT = "eos: {backend: ideal, gamma: 1, cs_isothermal: 3}"


def create_sarray_lookup() -> dict[str, numpy.ndarray]:
    """Create random stored fields with a positive density and internal energy."""
    rng = numpy.random.default_rng(seed=3)
    sarray_shape = (NUM_CELLS, NUM_CELLS, NUM_CELLS)
    sarray_lookup = {
        "gasDensity": rng.uniform(0.5, 2.0, sarray_shape),
        "gasEnergy": rng.uniform(20.0, 30.0, sarray_shape),
    }
    for axis_label in ("x", "y", "z"):
        sarray_lookup[f"{axis_label}-GasMomentum"] = rng.uniform(-1.0, 1.0, sarray_shape)
        sarray_lookup[f"{axis_label}-BField"] = rng.uniform(-1.0, 1.0, sarray_shape)
    return sarray_lookup


def compute_expected_internal_energy(
    sarray_lookup: dict[str, numpy.ndarray],
) -> numpy.ndarray:
    momentum_sq = sum(sarray_lookup[f"{_axis}-GasMomentum"]**2 for _axis in ("x", "y", "z"))
    b_sq = sum(sarray_lookup[f"{_axis}-BField"]**2 for _axis in ("x", "y", "z"))
    return sarray_lookup["gasEnergy"] - 0.5 * momentum_sq / sarray_lookup["gasDensity"] - 0.5 * b_sq


##
## === TEST SUITE
##


class TestReadStoredEOS(unittest.TestCase):

    def _read(
        self,
        metadata_text: str,
    ) -> equation_of_state.EquationOfState | None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            snapshot_dir = pathlib.Path(tmp_dir)
            (snapshot_dir / "metadata.yaml").write_text(metadata_text)
            return equation_of_state.read_stored_eos(snapshot_dir=snapshot_dir)

    def test_reads_what_quokka_writes(
        self,
    ):
        for metadata_text, expected_eos in (
            (
                "units:\n  unit_length: .nan\neos:\n  backend: ideal\n  gamma: 2\n",
                equation_of_state.EquationOfState(gamma=2.0),
            ),
            (
                "eos:\n  backend: tabulated\n  gamma: 1.6666666666666667\n",
                equation_of_state.EquationOfState(gamma=5.0 / 3.0),
            ),
            (
                ## yaml reads a number without a decimal point, such as this one, as text
                "eos:\n  backend: ideal\n  gamma: 1\n  cs_isothermal: 1e-05\n",
                equation_of_state.EquationOfState(
                    gamma=1.0,
                    cs_isothermal=1e-5,
                ),
            ),
            ("units:\n  unit_length: 1\n", None),
            ("{}\n", None),
        ):
            with self.subTest(metadata_text=metadata_text):
                self.assertEqual(self._read(metadata_text), expected_eos)

    def test_missing_file_means_nothing_was_stored(
        self,
    ):
        self.assertIsNone(equation_of_state.read_stored_eos(snapshot_dir=pathlib.Path("/does/not/exist")))

    def test_stops_when_the_stored_equation_of_state_cannot_be_used(
        self,
    ):
        for metadata_text, message in (
            ("eos: {backend: multigamma}", "changes from cell to cell.*`gas_pressure` in `derived_vars`"),
            ("eos: {backend: new, gamma: 2}", "unknown equation of state `new`"),
            ("eos: {backend: ideal}", "does not hold `gamma`"),
            ("eos: {backend: ideal, gamma: 1}", "no isothermal sound speed is known"),
            ("eos: {backend: ideal, gamma: .nan}", "must be finite"),
            ("eos: {backend: ideal, gamma: abc}", "could not convert"),
            ("eos: 2", "expected named values"),
            ("eos: [", "cannot read"),
        ):
            with self.subTest(metadata_text=metadata_text):
                with self.assertRaisesRegex(ValueError, message):
                    _ = self._read(metadata_text)


class TestPressureSource(unittest.TestCase):

    def _open_snapshot(
        self,
        *,
        metadata_text: str,
        sarray_lookup: dict[str, numpy.ndarray],
    ) -> load_snapshot.QuokkaSnapshot:
        snapshot_dir = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory())) / "plt00000"
        write_plotfile.write_plotfile(
            snapshot_dir=snapshot_dir,
            sarray_lookup=sarray_lookup,
            num_box_cells=NUM_CELLS,
            metadata_text=metadata_text,
        )
        return self.enterContext(
            load_snapshot.QuokkaSnapshot(
                snapshot_dir=snapshot_dir,
                verbose=False,
            ),
        )

    def _assert_pressure_everywhere(
        self,
        *,
        snapshot: load_snapshot.QuokkaSnapshot,
        expected_sarray_3d: numpy.ndarray,
        given_eos: equation_of_state.EquationOfState | None = None,
    ) -> None:
        """Compare the pressure, and the plasma beta built on it, from every way of reading a snapshot."""
        b_sq_sarray_3d = sum(create_sarray_lookup()[f"{_axis}-BField"]**2 for _axis in ("x", "y", "z"))
        for field_name, expected_values in (
            ("pressure", expected_sarray_3d),
            ("plasma_beta", 2.0 * expected_sarray_3d / b_sq_sarray_3d),
        ):
            registered_field = field_registry.get_registered_field(
                field_name=field_name,
                given_eos=given_eos,
            )
            with self.subTest(field_name=field_name, path_name="whole domain"):
                for use_chunked_reader in (False, True):
                    field_3d = registered_field.load(
                        quokka_snapshot=snapshot,
                        use_chunked_reader=use_chunked_reader,
                    )
                    numpy.testing.assert_allclose(field_3d.fdata.farray, expected_values, rtol=1e-12)
            with self.subTest(field_name=field_name, path_name="AMR leaves"):
                amr_leaves = registered_field.load_amr_leaves(quokka_snapshot=snapshot)
                assert isinstance(amr_leaves, load_snapshot.AMRLeaves)
                numpy.testing.assert_allclose(
                    numpy.sort(amr_leaves.values),
                    numpy.sort(expected_values.ravel()),
                    rtol=1e-12,
                )
            with self.subTest(field_name=field_name, path_name="native slice"):
                native_slice = registered_field.load_native_slice(
                    quokka_snapshot=snapshot,
                    axis_to_slice=cartesian_axes.CartesianAxis_3D.X2,
                    slice_coordinate=(SLICE_INDEX + 0.5) / NUM_CELLS,
                )
                assert isinstance(native_slice, tuple)
                numpy.testing.assert_allclose(
                    numpy.sort(native_slice[0].ravel()),
                    numpy.sort(expected_values[:, :, SLICE_INDEX].ravel()),
                    rtol=1e-12,
                )
        with self.subTest(path_name="subdomain"):
            subdomain_fields = snapshot.load_subdomain_fields(
                subdomain_3d=domain_models.Subdomain_3D(
                    full_domain=snapshot.load_3d_uniform_grid_domain(),
                    cell_range=(slice(1, 5), slice(0, NUM_CELLS), slice(0, NUM_CELLS)),
                ),
                given_eos=given_eos,
            )
            assert subdomain_fields.pressure_sfield_3d is not None
            numpy.testing.assert_allclose(
                subdomain_fields.pressure_sfield_3d.fdata.farray,
                expected_sarray_3d[1:5],
                rtol=1e-12,
            )

    def test_uses_the_stored_adiabatic_index(
        self,
    ):
        sarray_lookup = create_sarray_lookup()
        self._assert_pressure_everywhere(
            snapshot=self._open_snapshot(
                metadata_text=IDEAL_TEXT,
                sarray_lookup=sarray_lookup,
            ),
            expected_sarray_3d=compute_expected_internal_energy(sarray_lookup),
        )

    def test_isothermal_pressure_follows_the_density(
        self,
    ):
        sarray_lookup = create_sarray_lookup()
        self._assert_pressure_everywhere(
            snapshot=self._open_snapshot(
                metadata_text=ISOTHERMAL_TEXT,
                sarray_lookup=sarray_lookup,
            ),
            expected_sarray_3d=9.0 * sarray_lookup["gasDensity"],
        )

    def test_uses_the_given_value_if_nothing_is_stored(
        self,
    ):
        sarray_lookup = create_sarray_lookup()
        self._assert_pressure_everywhere(
            snapshot=self._open_snapshot(
                metadata_text="{}",
                sarray_lookup=sarray_lookup,
            ),
            expected_sarray_3d=0.4 * compute_expected_internal_energy(sarray_lookup),
            given_eos=equation_of_state.EquationOfState(gamma=1.4),
        )

    def test_prefers_the_pressure_that_quokka_stored(
        self,
    ):
        sarray_lookup = create_sarray_lookup()
        gas_pressure = numpy.random.default_rng(seed=5).uniform(1.0, 2.0, sarray_lookup["gasDensity"].shape)
        ## the backend shows that the equation of state is not needed at all
        self._assert_pressure_everywhere(
            snapshot=self._open_snapshot(
                metadata_text="eos: {backend: multigamma}",
                sarray_lookup={**sarray_lookup, "gas_pressure": gas_pressure},
            ),
            expected_sarray_3d=gas_pressure,
        )

    def test_warns_if_the_given_value_is_not_used(
        self,
    ):
        sarray_lookup = create_sarray_lookup()
        snapshot = self._open_snapshot(
            metadata_text="{}",
            sarray_lookup={**sarray_lookup, "gas_pressure": sarray_lookup["gasDensity"]},
        )
        with unittest.mock.patch.object(manage_log, "log_outcome") as mock_log_outcome:
            _ = snapshot.compute_pressure_sfield(given_eos=equation_of_state.EquationOfState(gamma=1.4))
        self.assertIn("gamma=1.4 was not used", mock_log_outcome.call_args.args[0])

    def test_stops_if_nothing_is_known(
        self,
    ):
        snapshot = self._open_snapshot(
            metadata_text="{}",
            sarray_lookup=create_sarray_lookup(),
        )
        for field_name in ("pressure", "plasma_beta"):
            with self.subTest(field_name=field_name):
                with self.assertRaisesRegex(ValueError, "rest on a guess.*--adiabatic-index"):
                    _ = field_registry.REGISTERED_FIELD_LOOKUP[field_name].load(quokka_snapshot=snapshot)

    def test_fields_without_a_pressure_do_not_need_it(
        self,
    ):
        snapshot = self._open_snapshot(
            metadata_text="eos: {backend: multigamma}",
            sarray_lookup=create_sarray_lookup(),
        )
        _ = field_registry.REGISTERED_FIELD_LOOKUP["internal_energy"].load(quokka_snapshot=snapshot)
        subdomain_fields = snapshot.load_subdomain_fields(
            subdomain_3d=domain_models.Subdomain_3D(
                full_domain=snapshot.load_3d_uniform_grid_domain(),
                cell_range=(slice(0, 2), slice(0, NUM_CELLS), slice(0, NUM_CELLS)),
            ),
            include_pressure=False,
        )
        self.assertIsNone(subdomain_fields.pressure_sfield_3d)

    def test_stops_if_the_given_value_disagrees_with_the_stored_one(
        self,
    ):
        sarray_lookup = create_sarray_lookup()
        for extra_lookup in ({}, {"gas_pressure": sarray_lookup["gasDensity"]}):
            snapshot = self._open_snapshot(
                metadata_text=IDEAL_TEXT,
                sarray_lookup={**sarray_lookup, **extra_lookup},
            )
            for given_eos in (
                equation_of_state.EquationOfState(gamma=5.0 / 3.0),
                equation_of_state.EquationOfState(
                    gamma=1.0,
                    cs_isothermal=1.0,
                ),
            ):
                with self.subTest(given_eos=given_eos, stores_pressure=len(extra_lookup) > 0):
                    with self.assertRaisesRegex(ValueError, f"is gamma=2.0, but {given_eos.description} was given"):
                        _ = snapshot.compute_pressure_sfield(given_eos=given_eos)

    def test_warns_that_the_stored_value_replaces_a_rounded_one(
        self,
    ):
        sarray_lookup = create_sarray_lookup()
        snapshot = self._open_snapshot(
            metadata_text="eos: {backend: ideal, gamma: 1.6666666666666667}",
            sarray_lookup=sarray_lookup,
        )
        expected_sarray_3d = (5.0 / 3.0 - 1.0) * compute_expected_internal_energy(sarray_lookup)
        for gamma, num_warnings in ((5.0 / 3.0, 0), (1.667, 1)):
            with self.subTest(gamma=gamma):
                with unittest.mock.patch.object(manage_log, "log_outcome") as mock_log_outcome:
                    pressure_sfield_3d = snapshot.compute_pressure_sfield(
                        given_eos=equation_of_state.EquationOfState(gamma=gamma),
                    )
                numpy.testing.assert_allclose(pressure_sfield_3d.fdata.farray, expected_sarray_3d, rtol=1e-12)
                self.assertEqual(mock_log_outcome.call_count, num_warnings)
                if num_warnings > 0:
                    self.assertIn("gamma=1.667 was given", mock_log_outcome.call_args.args[0])

    def test_says_to_drop_a_given_value_if_a_multigamma_run_stored_the_pressure(
        self,
    ):
        sarray_lookup = create_sarray_lookup()
        snapshot = self._open_snapshot(
            metadata_text="eos: {backend: multigamma}",
            sarray_lookup={**sarray_lookup, "gas_pressure": sarray_lookup["gasDensity"]},
        )
        with self.assertRaisesRegex(ValueError, "drop the given value to use that.*multigamma"):
            _ = snapshot.compute_pressure_sfield(given_eos=equation_of_state.EquationOfState(gamma=1.4))


class TestGivenOnTheCommandLine(unittest.TestCase):

    def _parse(
        self,
        *user_args: str,
    ) -> equation_of_state.EquationOfState | None:
        parser = argparse.ArgumentParser(parents=[cli.base_parser()])
        return cli.parse_given_eos(user_args=parser.parse_args(user_args))

    def test_parses_numbers_and_fractions(
        self,
    ):
        self.assertIsNone(self._parse())
        self.assertEqual(self._parse("--adiabatic-index", "5/3"), equation_of_state.EquationOfState(gamma=5.0 / 3.0))
        self.assertEqual(self._parse("--adiabatic-index", "1.4"), equation_of_state.EquationOfState(gamma=1.4))
        self.assertEqual(
            self._parse("--isothermal-sound-speed", "2.5"),
            equation_of_state.EquationOfState(
                gamma=1.0,
                cs_isothermal=2.5,
            ),
        )

    def test_an_adiabatic_index_of_one_asks_for_the_sound_speed(
        self,
    ):
        with self.assertRaisesRegex(ValueError, "--isothermal-sound-speed"):
            _ = self._parse("--adiabatic-index", "1")

    def test_rejects_a_value_that_no_field_uses(
        self,
    ):
        given_eos = equation_of_state.EquationOfState(gamma=1.4)
        field_registry.validate_given_eos_is_needed(
            field_names=["density", "pressure"],
            given_eos=given_eos,
        )
        with self.assertRaisesRegex(ValueError, "do not depend on the equation of state"):
            field_registry.validate_given_eos_is_needed(
                field_names=["density"],
                given_eos=given_eos,
            )


class TestEOSTag(unittest.TestCase):

    def test_saved_results_are_named_after_the_equation_of_state(
        self,
    ):
        for field_name, given_eos, expected_tag in (
            ("density", None, ""),
            ("density", equation_of_state.EquationOfState(gamma=1.4), ""),
            ("pressure", None, "-eos=snapshot"),
            ("plasma_beta", equation_of_state.EquationOfState(gamma=1.4), "-gamma=1.4"),
            (
                "pressure",
                equation_of_state.EquationOfState(
                    gamma=1.0,
                    cs_isothermal=2.0,
                ),
                "-cs_isothermal=2.0",
            ),
        ):
            with self.subTest(field_name=field_name, given_eos=given_eos):
                registered_field = field_registry.get_registered_field(
                    field_name=field_name,
                    given_eos=given_eos,
                )
                self.assertEqual(registered_field.eos_tag, expected_tag)

    def test_every_field_that_takes_an_equation_of_state_is_marked(
        self,
    ):
        for registered_field in field_registry.REGISTERED_FIELD_LOOKUP.values():
            for loader_fn in (
                registered_field.field_loader_fn,
                registered_field.amr_leaf_loader_fn,
                registered_field.native_slice_loader_fn,
            ):
                if loader_fn is not None:
                    with self.subTest(field_name=registered_field.name, loader_name=loader_fn.__name__):
                        self.assertEqual("given_eos" in loader_fn.__annotations__, registered_field.needs_eos)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
