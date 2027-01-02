## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import contextlib
import io
import os
import pathlib
import tempfile
import unittest
import unittest.mock

## third-party
import numpy

## local
from utests.sim_io.snapshots import write_plotfile
from ww_quokka_sims._scripts.sim_checks import check_simulation

##
## === HELPERS
##

LOG_TEXT = """Initializing AMReX (26.01)...
Coarse STEP 1 at t = 0 (0%) starts ...
Simulation ended at t = 1 (100%)
AMReX (26.01) finalized
"""

##
## === TEST SUITE
##


class TestCheckSimulationCommand(unittest.TestCase):
    sim_dir: pathlib.Path = pathlib.Path()
    log_path: pathlib.Path = pathlib.Path()
    snapshot_dir: pathlib.Path = pathlib.Path()

    def setUp(
        self,
    ) -> None:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.sim_dir = pathlib.Path(temp_dir.name)
        self.log_path = self.sim_dir / "simulation.log"
        self.log_path.write_text(LOG_TEXT)
        self.snapshot_dir = self.sim_dir / "snapshots" / "plt0000001"
        write_plotfile.write_plotfile(
            snapshot_dir=self.snapshot_dir,
            sarray_lookup={"gasDensity": numpy.ones((4, 4, 4))},
            num_box_cells=4,
        )

    def run_command(
        self,
    ) -> str:
        argv = [
            "quokka-check-simulation",
            "--input-dir",
            str(self.sim_dir / "snapshots"),
            "--log-path",
            str(self.log_path),
        ]
        output = io.StringIO()
        with unittest.mock.patch("sys.argv", argv), contextlib.redirect_stderr(output):
            check_simulation.main()
        return output.getvalue()

    def test_good_run_passes(
        self,
    ) -> None:
        output = self.run_command()
        self.assertIn("reached the stop time: t = 1", output)
        self.assertIn("complete snapshots: all 1", output)
        self.assertIn("ignored settings: none", output)

    def test_incomplete_snapshot_fails(
        self,
    ) -> None:
        os.truncate(self.snapshot_dir / "Level_0" / "Cell_D_00000", 0)
        with self.assertRaises(SystemExit) as caught:
            self.run_command()
        self.assertEqual(caught.exception.code, 1)

    def test_ignored_setting_fails(
        self,
    ) -> None:
        ignored_text = "Unused ParmParse Variables:\n  [TOP]::setup.width(nvals = 1)  :: [3]\n\nAMReX"
        self.log_path.write_text(LOG_TEXT.replace("\nAMReX", f"\n{ignored_text}"))
        with self.assertRaises(SystemExit) as caught:
            self.run_command()
        self.assertEqual(caught.exception.code, 1)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
