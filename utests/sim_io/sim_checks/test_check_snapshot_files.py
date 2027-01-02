## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import os
import pathlib
import tempfile
import unittest

## third-party
import numpy

## local
from utests.sim_io.snapshots import write_plotfile
from ww_quokka_sims.sim_io.sim_checks import check_snapshot_files

##
## === HELPERS
##


def write_snapshot(
    snapshot_dir: pathlib.Path,
) -> None:
    write_plotfile.write_plotfile(
        snapshot_dir=snapshot_dir,
        sarray_lookup={"gasDensity": numpy.ones((8, 8, 8))},
        num_box_cells=4,
    )


##
## === TEST SUITE
##


class TestFindSnapshotProblems(unittest.TestCase):
    snapshot_dir: pathlib.Path = pathlib.Path()
    data_path: pathlib.Path = pathlib.Path()

    def setUp(
        self,
    ) -> None:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.snapshot_dir = pathlib.Path(temp_dir.name) / "plt0000001"
        write_snapshot(self.snapshot_dir)
        self.data_path = self.snapshot_dir / "Level_0" / "Cell_D_00000"

    def assert_problems(
        self,
        *expected_problems: str,
    ) -> None:
        self.assertEqual(check_snapshot_files.find_snapshot_problems(self.snapshot_dir), expected_problems)

    def test_whole_snapshot_has_none(
        self,
    ) -> None:
        self.assert_problems()

    def test_data_file_one_byte_short(
        self,
    ) -> None:
        os.truncate(self.data_path, self.data_path.stat().st_size - 1)
        self.assert_problems("`Level_0/Cell_D_00000` is cut off")

    def test_data_file_empty(
        self,
    ) -> None:
        os.truncate(self.data_path, 0)
        self.assert_problems("`Level_0/Cell_D_00000` is cut off")

    def test_data_file_missing(
        self,
    ) -> None:
        self.data_path.unlink()
        self.assert_problems("`Level_0/Cell_D_00000` is missing")

    def test_list_of_boxes_missing(
        self,
    ) -> None:
        (self.snapshot_dir / "Level_0" / "Cell_H").unlink()
        self.assert_problems("`Level_0/Cell_H` is missing")

    def test_list_of_boxes_cut_off(
        self,
    ) -> None:
        list_path = self.snapshot_dir / "Level_0" / "Cell_H"
        list_path.write_text(list_path.read_text().split("FabOnDisk")[0])
        self.assert_problems("`Level_0/Cell_H` is cut off")

    def test_header_cut_off(
        self,
    ) -> None:
        header_path = self.snapshot_dir / "Header"
        header_path.write_text(header_path.read_text().removesuffix("Level_0/Cell\n"))
        self.assert_problems("`Header` is cut off")

    def test_metadata_missing(
        self,
    ) -> None:
        (self.snapshot_dir / "metadata.yaml").unlink()
        self.assert_problems("`metadata.yaml` is missing; Quokka writes it once all fields are saved")

    def test_face_fields_are_checked(
        self,
    ) -> None:
        face_fields_dir = self.snapshot_dir / "fc_vars" / "x0000001"
        write_snapshot(face_fields_dir)
        self.assert_problems()
        os.truncate(face_fields_dir / "Level_0" / "Cell_D_00000", 0)
        self.assert_problems("fc_vars/x0000001: `Level_0/Cell_D_00000` is cut off")


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
