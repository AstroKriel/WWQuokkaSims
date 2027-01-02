## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import pathlib
import tempfile
import unittest

## local
from ww_quokka_sims.sim_io.sim_checks import read_simulation_log

##
## === HELPERS
##

START_LINES = (
    "Initializing AMReX (26.01)...",
    "AMReX (26.01) initialized",
    "Coarse STEP 1 at t = 0 (0%) starts ...",
    "Writing plotfile snapshots/plt0000001",
    "Coarse STEP 2 at t = 2.5e-05 (0.25%) starts ...",
)
IGNORED_LINES = (
    "Unused ParmParse Variables:",
    "  [TOP]::amr.plot_file(nvals = 1)  :: [snapshots/plt]",
    "  [TOP]::setup.num_orbits(nvals = 1)  :: [3]",
    "",
)
FINALIZED_LINE = "AMReX (26.01) finalized"


def read_log_lines(
    *log_lines: str,
) -> read_simulation_log.SimulationLog:
    with tempfile.TemporaryDirectory() as temp_dir:
        log_path = pathlib.Path(temp_dir) / "simulation.log"
        log_path.write_text("\n".join(log_lines) + "\n")
        return read_simulation_log.read_simulation_log(log_path)


##
## === TEST SUITE
##


class TestReadSimulationLog_Progress(unittest.TestCase):

    def test_reaches_stop_time(
        self,
    ) -> None:
        simulation_log = read_log_lines(*START_LINES, "Simulation ended at t = 0.01 (100%)", FINALIZED_LINE)
        self.assertTrue(simulation_log.reached_stop_time)
        self.assertEqual(simulation_log.end_time, 0.01)

    def test_ends_early(
        self,
    ) -> None:
        simulation_log = read_log_lines(*START_LINES, "Simulation ended at t = 0.004 (40%)", FINALIZED_LINE)
        self.assertFalse(simulation_log.reached_stop_time)
        self.assertEqual(simulation_log.end_percent, 40.0)

    def test_log_without_an_end(
        self,
    ) -> None:
        simulation_log = read_log_lines(*START_LINES)
        self.assertIsNone(simulation_log.end_time)
        self.assertFalse(simulation_log.reached_stop_time)
        self.assertEqual(simulation_log.last_step_index, 2)
        self.assertEqual(simulation_log.last_step_time, 2.5e-05)

    def test_only_the_last_start_is_read(
        self,
    ) -> None:
        simulation_log = read_log_lines(
            *START_LINES,
            "amrex::Error::0::VisMF::Write failed !!!",
            START_LINES[0],
            "Coarse STEP 3 at t = 5e-05 (0.5%) starts ...",
        )
        self.assertEqual(simulation_log.last_step_index, 3)
        self.assertEqual(simulation_log.error_messages, ())

    def test_log_of_something_else_raises(
        self,
    ) -> None:
        with self.assertRaisesRegex(ValueError, "no Quokka output found"):
            read_log_lines("slurmstepd: error: job cancelled")


class TestReadSimulationLog_Errors(unittest.TestCase):

    def test_same_message_from_every_process_is_kept_once(
        self,
    ) -> None:
        simulation_log = read_log_lines(
            *START_LINES,
            "amrex::Error::1::VisMF::Write failed !!!",
            "amrex::Error::0::VisMF::Write failed !!!",
        )
        self.assertEqual(simulation_log.error_messages, ("VisMF::Write failed", ))


class TestReadSimulationLog_IgnoredSettings(unittest.TestCase):

    def test_settings_are_listed(
        self,
    ) -> None:
        simulation_log = read_log_lines(*START_LINES, *IGNORED_LINES, FINALIZED_LINE)
        self.assertEqual(simulation_log.ignored_settings, ("amr.plot_file", "setup.num_orbits"))

    def test_clean_exit_without_a_list_means_none(
        self,
    ) -> None:
        simulation_log = read_log_lines(*START_LINES, FINALIZED_LINE)
        self.assertEqual(simulation_log.ignored_settings, ())

    def test_unknown_without_a_clean_exit(
        self,
    ) -> None:
        simulation_log = read_log_lines(*START_LINES)
        self.assertIsNone(simulation_log.ignored_settings)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
