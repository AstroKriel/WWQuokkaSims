## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import pathlib
import tempfile
import unittest
import unittest.mock

## third-party
import numpy

## personal
from heimdall import bounds_types
from jormi.ww_fields.uniform_grid.fields_3d import domain_models, field_models
from saga import latex_labels

## local
from ww_quokka_sims.sim_io.field_diagnostics import time_series
from ww_quokka_sims.sim_io.snapshots import (
    field_labels,
    field_registry,
    load_snapshot,
)

##
## === HELPERS
##


def _make_scalar_field(
    *,
    latex_label: str = r"\rho",
    value: float = 1.0,
    sim_time: float = 0.5,
) -> field_models.ScalarField_3D:
    unit_bounds = bounds_types.StrictlyIncreasingBounds(
        lower=0.0,
        upper=1.0,
    )
    uniform_grid_domain_3d = domain_models.UniformGridDomain_3D(
        periodicity=(True, True, True),
        domain_bounds=(unit_bounds, unit_bounds, unit_bounds),
        resolution=(2, 2, 2),
    )
    return field_models.ScalarField_3D.from_3d_sarray(
        sarray_3d=numpy.full((2, 2, 2), value),
        uniform_grid_domain_3d=uniform_grid_domain_3d,
        field_name="density",
        latex_label=latex_label,
        sim_time=sim_time,
    )


def _stub_loader(
    _quokka_snapshot: load_snapshot.QuokkaSnapshot,
    *,
    amr_level: int = 0,
) -> field_models.ScalarField_3D:
    _ = amr_level
    return _make_scalar_field()


##
## === TEST SUITE
##


class TestComputeTimePointLabel(unittest.TestCase):

    def test_label_combines_statistic_and_field(
        self,
    ):
        registered_field = field_registry.RegisteredField(
            name="density",
            latex_label=field_labels.DENSITY,
            field_loader_fn=_stub_loader,
            expected_properties=field_registry.ExpectedProperties(
                pivot_value=None,
                is_strictly_positive=True,
            ),
        )
        field_statistic = time_series.FieldStatistic(
            name="rms",
            _compute_fn=lambda field_3d: 1.0,
        )
        time_point_args = time_series.TimePointArgs(
            snapshot_dir=pathlib.Path("/unused"),
            registered_field=registered_field,
            field_statistic=field_statistic,
        )
        with unittest.mock.patch.object(load_snapshot, "QuokkaSnapshot") as mock_snapshot_cls:
            mock_snapshot_cls.return_value.__enter__.return_value = unittest.mock.Mock()
            time_point = time_series.GenerateTimeSeries._compute_time_point(time_point_args)
        self.assertEqual(time_point.latex_label.label, r"$\mathrm{rms}\big(\rho\big)$")
        self.assertEqual(time_point.field_name, "density")
        self.assertEqual(time_point.statistic_name, "rms")

    def test_label_reflects_the_specific_statistic_used(
        self,
    ):
        registered_field = field_registry.RegisteredField(
            name="density",
            latex_label=field_labels.DENSITY,
            field_loader_fn=_stub_loader,
            expected_properties=field_registry.ExpectedProperties(
                pivot_value=None,
                is_strictly_positive=True,
            ),
        )
        field_statistic = time_series.FieldStatistic(
            name="total",
            _compute_fn=lambda field_3d: 1.0,
        )
        time_point_args = time_series.TimePointArgs(
            snapshot_dir=pathlib.Path("/unused"),
            registered_field=registered_field,
            field_statistic=field_statistic,
        )
        with unittest.mock.patch.object(load_snapshot, "QuokkaSnapshot") as mock_snapshot_cls:
            mock_snapshot_cls.return_value.__enter__.return_value = unittest.mock.Mock()
            time_point = time_series.GenerateTimeSeries._compute_time_point(time_point_args)
        ## a regression here (e.g. always saying "rms" regardless of which statistic ran) is exactly
        ## the bug this suite exists to catch
        self.assertEqual(time_point.latex_label.label, r"$\mathrm{total}\big(\rho\big)$")


class TestComputeStatistic(unittest.TestCase):

    def test_rejects_fields_with_undefined_values(
        self,
    ):
        field_statistic = time_series.FieldStatistic(
            name="rms",
            _compute_fn=lambda field_3d: 1.0,
        )
        self.assertEqual(field_statistic.compute_statistic(field_3d=_make_scalar_field()), 1.0)
        for bad_value in (numpy.nan, numpy.inf):
            with self.subTest(bad_value=bad_value):
                with self.assertRaisesRegex(ValueError, "the rms of `density`: 8 of 8 values"):
                    field_statistic.compute_statistic(field_3d=_make_scalar_field(value=bad_value))


class TestTimePointRoundTrip(unittest.TestCase):

    def test_save_and_load_preserves_all_fields(
        self,
    ):
        time_point = time_series.TimePoint(
            sim_time=0.25,
            value=3.5,
            field_name="density",
            statistic_name="rms",
            latex_label=latex_labels.LatexLabel(content=r"\mathrm{rms}\big(\rho\big)"),
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            file_path = pathlib.Path(tmp_dir) / "time_point.json"
            time_point.save_to_file(file_path=file_path)
            loaded = time_series.TimePoint.load_from_file(file_path=file_path)
        self.assertEqual(loaded, time_point)


class TestSavedTimePoints(unittest.TestCase):

    def test_undefined_values_stop_unless_they_are_overwritten(
        self,
    ):
        registered_field = field_registry.RegisteredField(
            name="density",
            latex_label=field_labels.DENSITY,
            field_loader_fn=_stub_loader,
            expected_properties=field_registry.ExpectedProperties(
                pivot_value=None,
                is_strictly_positive=True,
            ),
        )
        field_statistic = time_series.FieldStatistic(
            name="rms",
            _compute_fn=lambda field_3d: 1.0,
        )
        for bad_value in (numpy.nan, numpy.inf):
            with self.subTest(bad_value=bad_value), tempfile.TemporaryDirectory() as tmp_dir:
                snapshot_dir = pathlib.Path(tmp_dir) / "plt00000"
                generate_time_series, overwrite_time_series = [
                    time_series.GenerateTimeSeries(
                        snapshot_dirs=[snapshot_dir],
                        registered_field=registered_field,
                        field_statistic=field_statistic,
                        data_dir=pathlib.Path(tmp_dir),
                        figures_dir=pathlib.Path(tmp_dir),
                        save_data=True,
                        save_figure=False,
                        num_workers=1,
                        overwrite=_overwrite,
                    ) for _overwrite in (False, True)
                ]
                cache_path = generate_time_series._get_cache_path(snapshot_dir=snapshot_dir)
                cache_path.parent.mkdir(parents=True)
                saved_time_point = time_series.TimePoint(
                    sim_time=0.5,
                    value=bad_value,
                    field_name="density",
                    statistic_name="rms",
                    latex_label=latex_labels.LatexLabel(content=r"\mathrm{rms}\big(\rho\big)"),
                )
                saved_time_point.save_to_file(file_path=cache_path)
                saved_text = cache_path.read_text()
                with unittest.mock.patch.object(load_snapshot, "QuokkaSnapshot"):
                    with self.assertRaisesRegex(ValueError, "must hold a finite `value`"):
                        generate_time_series.run()
                    self.assertEqual(cache_path.read_text(), saved_text)
                    overwrite_time_series.run()
                loaded_time_point = time_series.TimePoint.load_from_file(file_path=cache_path)
                self.assertEqual(loaded_time_point.value, 1.0)


## } U-TEST
