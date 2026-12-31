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
from heimdall import bounds_types
from jormi.ww_fields.uniform_grid.fields_3d import (
    domain_models,
    field_models,
)

## local
from utests.sim_io.snapshots import write_plotfile
from ww_quokka_sims.sim_io.snapshots import load_snapshot
from ww_quokka_sims.sim_io.snapshots._snapshot_readers.uniform_resolution import level0_boxes

##
## === HELPER FUNCTIONS
##

NUM_CELLS = 16
NUM_BOX_CELLS = 8
METADATA_TEXT = "eos: {backend: ideal, gamma: 1.4}"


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


def create_subdomain(
    *cell_range: slice,
    snapshot: load_snapshot.QuokkaSnapshot,
) -> domain_models.Subdomain_3D:
    range_0, range_1, range_2 = cell_range
    return domain_models.Subdomain_3D(
        full_domain=snapshot.load_3d_uniform_grid_domain(),
        cell_range=(range_0, range_1, range_2),
    )


##
## === TEST SUITE
##


class TestLoadSubdomainFields(unittest.TestCase):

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
            metadata_text=METADATA_TEXT,
        )
        return load_snapshot.QuokkaSnapshot(
            snapshot_dir=snapshot_dir,
            verbose=False,
        )

    def test_matches_whole_domain_loaders(
        self,
    ):
        snapshot = self._write_snapshot(sarray_lookup=create_sarray_lookup(has_b_field=True))
        whole = slice(0, NUM_CELLS)
        with snapshot:
            rho_sarray_3d = field_models.extract_3d_sarray(snapshot.load_3d_density_sfield())
            v_varray_3d = field_models.extract_3d_varray(snapshot.compute_velocity_vfield())
            b_varray_3d = field_models.extract_3d_varray(snapshot.load_3d_magnetic_vfield())
            p_sarray_3d = field_models.extract_3d_sarray(snapshot.compute_pressure_sfield())
            for cell_range in (
                    ## some planes: aligned with the boxes, inside them, and across their edges
                (slice(0, 8), whole, whole),
                (slice(4, 8), whole, whole),
                (slice(5, 11), whole, whole),
                (whole, whole, whole),
                    ## a region that is cut along every axis
                (slice(5, 11), slice(0, 3), slice(7, 16)),
            ):
                with self.subTest(cell_range=cell_range):
                    fields = snapshot.load_subdomain_fields(
                        subdomain_3d=create_subdomain(
                            *cell_range,
                            snapshot=snapshot,
                        ),
                    )
                    assert fields.magnetic_vfield_3d is not None
                    assert fields.pressure_sfield_3d is not None
                    numpy.testing.assert_array_equal(
                        field_models.extract_3d_sarray(fields.density_sfield_3d),
                        rho_sarray_3d[cell_range],
                    )
                    numpy.testing.assert_array_equal(
                        field_models.extract_3d_varray(fields.velocity_vfield_3d),
                        v_varray_3d[(slice(None), *cell_range)],
                    )
                    numpy.testing.assert_array_equal(
                        field_models.extract_3d_varray(fields.magnetic_vfield_3d),
                        b_varray_3d[(slice(None), *cell_range)],
                    )
                    numpy.testing.assert_allclose(
                        field_models.extract_3d_sarray(fields.pressure_sfield_3d),
                        p_sarray_3d[cell_range],
                        rtol=1e-13,
                    )

    def test_loads_outside_a_with_block(
        self,
    ):
        sarray_lookup = create_sarray_lookup(has_b_field=True)
        snapshot = self._write_snapshot(sarray_lookup=sarray_lookup)
        subdomain_3d = create_subdomain(slice(3, 6), slice(0, 16), slice(0, 16), snapshot=snapshot)
        fields = snapshot.load_subdomain_fields(
            subdomain_3d=subdomain_3d,
            include_pressure=False,
        )
        numpy.testing.assert_array_equal(
            field_models.extract_3d_sarray(fields.density_sfield_3d),
            sarray_lookup["gasDensity"][3:6],
        )
        self.assertEqual(fields.velocity_vfield_3d.domain, subdomain_3d)
        self.assertEqual(fields.density_sfield_3d.sim_time, 0.5)
        self.assertIsNone(fields.pressure_sfield_3d)
        self.assertFalse(snapshot.is_open)

    def test_hydro_snapshot_has_no_magnetic_field(
        self,
    ):
        snapshot = self._write_snapshot(sarray_lookup=create_sarray_lookup(has_b_field=False))
        with snapshot:
            fields = snapshot.load_subdomain_fields(
                subdomain_3d=create_subdomain(
                    slice(0, 16),
                    slice(0, 16),
                    slice(0, 16),
                    snapshot=snapshot,
                ),
            )
            p_sarray_3d = field_models.extract_3d_sarray(snapshot.compute_pressure_sfield())
        self.assertIsNone(fields.magnetic_vfield_3d)
        assert fields.pressure_sfield_3d is not None
        numpy.testing.assert_allclose(
            field_models.extract_3d_sarray(fields.pressure_sfield_3d),
            p_sarray_3d,
            rtol=1e-13,
        )

    def test_single_precision_is_the_rounded_double(
        self,
    ):
        snapshot = self._write_snapshot(sarray_lookup=create_sarray_lookup(has_b_field=True))
        with snapshot:
            subdomain_3d = create_subdomain(slice(0, 8), slice(0, 16), slice(0, 16), snapshot=snapshot)
            double_fields = snapshot.load_subdomain_fields(
                subdomain_3d=subdomain_3d,
            )
            single_fields = snapshot.load_subdomain_fields(
                subdomain_3d=subdomain_3d,
                dtype=numpy.float32,
            )
        for field_name in (
                "density_sfield_3d",
                "velocity_vfield_3d",
                "magnetic_vfield_3d",
                "pressure_sfield_3d",
        ):
            with self.subTest(field_name=field_name):
                single_farray = getattr(single_fields, field_name).fdata.farray
                self.assertEqual(single_farray.dtype, numpy.float32)
                numpy.testing.assert_array_equal(
                    single_farray,
                    getattr(double_fields, field_name).fdata.farray.astype(numpy.float32),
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
            with mock.patch.object(
                    box_type,
                    "get_data",
                    autospec=True,
                    side_effect=box_type.get_data,
            ) as get_data:
                _ = snapshot.load_subdomain_fields(
                    subdomain_3d=create_subdomain(
                        slice(9, 12),
                        slice(0, 16),
                        slice(0, 16),
                        snapshot=snapshot,
                    ),
                )
            first_planes_read = {
                int(_call.args[0].get_global_startindex()[0])
                for _call in get_data.call_args_list
            }
            self.assertEqual(first_planes_read, {8})
            self.assertEqual(get_data.call_count, 4)
            for level0_box in level0_boxes_in_snapshot:
                ## yt puts the box's own cell widths back when it clears, which hold one number each
                self.assertNotIn("boxlib", {_field_key[0] for _field_key in level0_box.box.field_data})

    def test_rejects_a_subdomain_of_another_grid(
        self,
    ):
        snapshot = self._write_snapshot(sarray_lookup=create_sarray_lookup(has_b_field=False))
        unit_bounds = bounds_types.StrictlyIncreasingBounds(
            lower=0.0,
            upper=1.0,
        )
        subdomain_3d = domain_models.Subdomain_3D(
            full_domain=domain_models.UniformGridDomain_3D(
                periodicity=(True, True, True),
                resolution=(32, 32, 32),
                domain_bounds=(unit_bounds, unit_bounds, unit_bounds),
            ),
            cell_range=(slice(0, 8), slice(0, 16), slice(0, 16)),
        )
        with self.assertRaisesRegex(ValueError, "snapshot's own domain"):
            _ = snapshot.load_subdomain_fields(
                subdomain_3d=subdomain_3d,
                include_pressure=False,
            )

    def test_rejects_bad_stored_values(
        self,
    ):
        for bad_value, message in (
            (0.0, "`density` is zero in 1 cell"),
            (
                numpy.nan,
                "`density` is NaN in 1 cell",
            ),
        ):
            with self.subTest(bad_value=bad_value):
                sarray_lookup = create_sarray_lookup(has_b_field=False)
                sarray_lookup["gasDensity"][1, 2, 3] = bad_value
                snapshot = self._write_snapshot(sarray_lookup=sarray_lookup)
                subdomain_3d = create_subdomain(slice(0, 4), slice(0, 16), slice(0, 16), snapshot=snapshot)
                with self.assertRaisesRegex(ValueError, message):
                    _ = snapshot.load_subdomain_fields(
                        subdomain_3d=subdomain_3d,
                        include_pressure=False,
                    )
                self.tmp_dir.cleanup()


##
## === ENTRY POINT
##

if __name__ == "__main__":
    _ = unittest.main()

## } U-TEST
