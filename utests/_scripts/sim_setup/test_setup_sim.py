## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import contextlib
import io
import pathlib
import tempfile
import unittest

## local
from ww_quokka_sims._scripts.sim_setup import setup_sim
from ww_quokka_sims.sim_setup import problem_setups

##
## === TEST SUITE
##

SCHEME_ARGS = [
    "--compute-scheme",
    "q26",
    "--averaging-scheme",
    "b25",
    "--reconstruction-order",
    "ppm_ep",
]


class TestSetupSim_Script(unittest.TestCase):

    sim_dir: pathlib.Path = pathlib.Path()
    output_path: pathlib.Path = pathlib.Path()

    def setUp(
        self,
    ) -> None:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.sim_dir = pathlib.Path(temp_dir.name).resolve() / "sim"
        self.output_path = self.sim_dir / "sim_params.toml"

    def run_script(
        self,
        *,
        problem_name: str,
        option_args: list[str],
    ) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            setup_sim.main(
                ["--problem", problem_name, "--sim-dir", str(self.sim_dir), *SCHEME_ARGS, *option_args],
            )

    def run_failing_script(
        self,
        *,
        problem_name: str,
        option_args: list[str],
    ) -> str:
        """Run the script, check that it stops, and return what it says."""
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as caught:
            self.run_script(
                problem_name=problem_name,
                option_args=option_args,
            )
        self.assertNotEqual(caught.exception.code, 0)
        return stderr.getvalue()

    def test_every_problem_has_options_for_all_its_parameters(
        self,
    ) -> None:
        for problem_setup in problem_setups.ProblemSetup:
            with self.subTest(problem=problem_setup.name):
                parser = setup_sim.create_parser(problem_name=problem_setup.name.lower())
                self.assertIn("--compute-scheme", parser.format_help())

    def test_saves_the_same_file_as_the_library(
        self,
    ) -> None:
        self.run_script(
            problem_name="blast_wave",
            option_args=[
                *["--num-cells", "128", "128", "8"],
                *["--blocking-factor", "16", "16", "8"],
                *["--max-grid-size", "32"],
                *["--max-time-steps", "4000"],
                *["--snapshot-time-interval", "0.01"],
                *["--derived-vars", "magnetic_divergence", "gas_pressure"],
            ],
        )
        expected_path = self.sim_dir.parent / "expected" / "sim_params.toml"
        problem_setups.blast_wave.build_sim_params(
            compute_scheme_key="q26",
            averaging_scheme_key="b25",
            reconstruction_order_key="ppm_ep",
            num_cells=(128, 128, 8),
            blocking_factor=(16, 16, 8),
            max_grid_size=32,
            max_time_steps=4000,
            snapshot_time_interval=0.01,
            derived_vars=("magnetic_divergence", "gas_pressure"),
        ).save_to_file(
            output_path=expected_path,
            verbose=False,
        )
        self.assertEqual(self.output_path.read_text(), expected_path.read_text())

    def test_keeps_an_existing_file_unless_told_to_overwrite(
        self,
    ) -> None:
        self.run_script(problem_name="carbuncle", option_args=[])
        saved_text = self.output_path.read_text()
        option_args = ["--snapshot-index-interval", "50"]
        message = self.run_failing_script(
            problem_name="carbuncle",
            option_args=option_args,
        )
        self.assertIn("--overwrite", message)
        self.assertEqual(self.output_path.read_text(), saved_text)
        self.run_script(
            problem_name="carbuncle",
            option_args=[*option_args, "--overwrite"],
        )
        self.assertIn("plotfile_interval = 50", self.output_path.read_text())

    def test_invalid_requests_stop_without_saving(
        self,
    ) -> None:
        failing_requests = {
            "missing parameter": ("blast_wave", [], "--num-cells"),
            "unknown problem": ("unknown", [], "invalid choice"),
            "option of another problem": ("carbuncle", ["--vortex-mach", "1"], "--vortex-mach"),
            "two axes": ("carbuncle", ["--max-grid-size", "32", "16"], "got 2"),
            "grid that does not divide": ("carbuncle", ["--num-cells", "100", "128", "8"], "divisible"),
        }
        for name, (problem_name, option_args, expected_text) in failing_requests.items():
            with self.subTest(request=name):
                message = self.run_failing_script(
                    problem_name=problem_name,
                    option_args=option_args,
                )
                self.assertIn(expected_text, message)
                self.assertFalse(self.output_path.exists())


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
