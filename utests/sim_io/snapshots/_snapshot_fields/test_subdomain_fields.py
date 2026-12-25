## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import pathlib
import tempfile
import unittest

from unittest import mock

## third-party
import numpy

## personal
from jormi.ww_fields.uniform_grid.fields_3d import field_models

## local
from utests.sim_io.snapshots import write_plotfile
from ww_quokka_sims.sim_io.snapshots import load_snapshot
from ww_quokka_sims.sim_io.snapshots._snapshot_readers.uniform_resolution import level0_boxes

##
## === HELPER FUNCTIONS
##

NUM_CELLS = 16
NUM_BOX_CELLS = 8
GAMMA = 1.4


def create_sarray_lookup(
    *,
    has_b_field: bool,
) -> dict[str, numpy.ndarray]:
    """Create random stored fields with a positive density and internal energy."""
    rng = numpy.random.default_rng(seed=7)
    sarray_shape = (NUM_CELLS, NUM_CELLS, NUM_CELLS)
    sarray_lookup = {
        "gasDensity": rng.uniform(0.5, 2.0, sarray_shape),
        "gasEnergy": rng.uniform(20.0, 30.0, sarray_shape),
    }
    for axis_label in ("x", "y", "z"):
        sarray_lookup[f"{axis_label}-GasMomentum"] = rng.uniform(-1.0, 1.0, sarray_shape)
        if has_b_field:
            sarray_lookup[f"{axis_label}-BField"] = rng.uniform(-1.0, 1.0, sarray_shape)
    return sarray_lookup


##
## === TEST SUITE
##


class TestLoadFlowSlab(unittest.TestCase):

    tmp_dir: tempfile.TemporaryDirectory[str]  # pyright: ignore[reportUninitializedInstanceVariable]

    def setUp(
        self,
    ):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp_dir.cleanup)

    def _write_snapshot(
        self,
        *,
        sarray_lookup: dict[str, numpy.ndarray],
    ) -> load_snapshot.QuokkaSnapshot:
        snapshot_dir = pathlib.Path(self.tmp_dir.name) / "plt00000"
        write_plotfile.write_plotfile(
            snapshot_dir=snapshot_dir,
            sarray_lookup=sarray_lookup,
            num_box_cells=NUM_BOX_CELLS,
        )
        return load_snapshot.QuokkaSnapshot(
            snapshot_dir=snapshot_dir,
            verbose=False,
        )

    def test_slabs_put_together_match_whole_domain_loaders(
        self,
    ):
        snapshot = self._write_snapshot(sarray_lookup=create_sarray_lookup(has_b_field=True))
        with snapshot:
            rho_sarray_3d = field_models.extract_3d_sarray(snapshot.load_3d_density_sfield())
            v_varray_3d = field_models.extract_3d_varray(snapshot.compute_velocity_vfield())
            b_varray_3d = field_models.extract_3d_varray(snapshot.load_3d_magnetic_vfield())
            p_sarray_3d = field_models.extract_3d_sarray(snapshot.compute_pressure_sfield(gamma=GAMMA))
            ## planes per slab: aligned with the boxes, inside them, uneven, and one slab for everything
            for edges in ((0, 8, 16), (0, 4, 8, 12, 16), (0, 5, 11, 16), (0, 16)):
                with self.subTest(edges=edges):
                    slabs = [
                        snapshot.load_flow_slab(
                            planes=slice(_start, _stop),
                            gamma=GAMMA,
                        ) for _start, _stop in zip(edges[:-1], edges[1:], strict=True)
                    ]
                    numpy.testing.assert_array_equal(
                        numpy.concatenate([_slab.rho_sarray_3d for _slab in slabs], axis=0),
                        rho_sarray_3d,
                    )
                    numpy.testing.assert_array_equal(
                        numpy.concatenate([_slab.v_varray_3d for _slab in slabs], axis=1),
                        v_varray_3d,
                    )
                    numpy.testing.assert_array_equal(
                        numpy.concatenate(
                            [_slab.b_varray_3d for _slab in slabs if _slab.b_varray_3d is not None],
                            axis=1,
                        ),
                        b_varray_3d,
                    )
                    numpy.testing.assert_allclose(
                        numpy.concatenate(
                            [_slab.p_sarray_3d for _slab in slabs if _slab.p_sarray_3d is not None],
                            axis=0,
                        ),
                        p_sarray_3d,
                        rtol=1e-13,
                    )

    def test_loads_outside_a_with_block(
        self,
    ):
        sarray_lookup = create_sarray_lookup(has_b_field=True)
        snapshot = self._write_snapshot(sarray_lookup=sarray_lookup)
        slab = snapshot.load_flow_slab(
            planes=slice(3, 6),
            gamma=None,
        )
        numpy.testing.assert_array_equal(slab.rho_sarray_3d, sarray_lookup["gasDensity"][3:6])
        self.assertIsNone(slab.p_sarray_3d)
        self.assertFalse(snapshot.is_open)

    def test_hydro_snapshot_has_no_magnetic_field(
        self,
    ):
        sarray_lookup = create_sarray_lookup(has_b_field=False)
        snapshot = self._write_snapshot(sarray_lookup=sarray_lookup)
        with snapshot:
            slab = snapshot.load_flow_slab(
                planes=slice(0, NUM_CELLS),
                gamma=GAMMA,
            )
            p_sarray_3d = field_models.extract_3d_sarray(snapshot.compute_pressure_sfield(gamma=GAMMA))
        self.assertIsNone(slab.b_varray_3d)
        assert slab.p_sarray_3d is not None
        numpy.testing.assert_allclose(slab.p_sarray_3d, p_sarray_3d, rtol=1e-13)

    def test_single_precision_is_the_rounded_double(
        self,
    ):
        snapshot = self._write_snapshot(sarray_lookup=create_sarray_lookup(has_b_field=True))
        with snapshot:
            double_slab = snapshot.load_flow_slab(
                planes=slice(0, 8),
                gamma=GAMMA,
            )
            single_slab = snapshot.load_flow_slab(
                planes=slice(0, 8),
                gamma=GAMMA,
                dtype=numpy.float32,
            )
        for field_name in ("rho_sarray_3d", "v_varray_3d", "b_varray_3d", "p_sarray_3d"):
            with self.subTest(field_name=field_name):
                single_farray = getattr(single_slab, field_name)
                self.assertEqual(single_farray.dtype, numpy.float32)
                numpy.testing.assert_array_equal(
                    single_farray,
                    getattr(double_slab, field_name).astype(numpy.float32),
                )

    def test_reads_only_overlapping_boxes_and_releases_them(
        self,
    ):
        snapshot = self._write_snapshot(sarray_lookup=create_sarray_lookup(has_b_field=True))
        with snapshot:
            level0_boxes_in_snapshot = list(
                level0_boxes.iterate_amr_level_0_boxes(yt_dataset=snapshot._yt_dataset),
            )
            box_type = type(level0_boxes_in_snapshot[0].box)
            with mock.patch.object(box_type, "get_data", autospec=True, side_effect=box_type.get_data) as get_data:
                _ = snapshot.load_flow_slab(
                    planes=slice(9, 12),
                    gamma=GAMMA,
                )
            first_planes_read = {int(_call.args[0].get_global_startindex()[0]) for _call in get_data.call_args_list}
            self.assertEqual(first_planes_read, {8})
            self.assertEqual(get_data.call_count, 4)
            for level0_box in level0_boxes_in_snapshot:
                ## yt puts the box's own cell widths back when it clears, which hold one number each
                self.assertNotIn("boxlib", {_field_key[0] for _field_key in level0_box.box.field_data})

    def test_rejects_planes_outside_domain(
        self,
    ):
        snapshot = self._write_snapshot(sarray_lookup=create_sarray_lookup(has_b_field=False))
        for planes in (slice(0, 17), slice(-1, 4), slice(4, 4), slice(None, 4), slice(0, 8, 2)):
            with self.subTest(planes=planes), self.assertRaisesRegex(ValueError, "`planes` must"):
                _ = snapshot.load_flow_slab(
                    planes=planes,
                    gamma=None,
                )

    def test_rejects_bad_stored_values(
        self,
    ):
        for bad_value, message in ((0.0, "density must be positive"), (numpy.nan, "finite values")):
            with self.subTest(bad_value=bad_value):
                sarray_lookup = create_sarray_lookup(has_b_field=False)
                sarray_lookup["gasDensity"][1, 2, 3] = bad_value
                snapshot = self._write_snapshot(sarray_lookup=sarray_lookup)
                with self.assertRaisesRegex(ValueError, message):
                    _ = snapshot.load_flow_slab(
                        planes=slice(0, 4),
                        gamma=None,
                    )
                self.tmp_dir.cleanup()


##
## === ENTRY POINT
##

if __name__ == "__main__":
    _ = unittest.main()

## } U-TEST
