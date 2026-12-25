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
from jormi.ww_fields.uniform_grid.fields_3d import domain_models, field_models
from jormi.ww_plots import manage_figure
from jormi.ww_types import bounds_types

## local
from ww_quokka_sims.sim_io.field_diagnostics import (
    name_output_files,
    pdfs,
    slices,
    spectra,
    time_series,
)
from ww_quokka_sims.sim_io.snapshots import field_labels, field_registry, load_snapshot

##
## === HELPERS
##

_SNAPSHOT_TAG = "plt"
_SNAPSHOT_DIR = pathlib.Path("/unused/plt0000010")


def _load_field_named_after_level(
    _quokka_snapshot: load_snapshot.QuokkaSnapshot,
    *,
    amr_level: int = 0,
) -> field_models.ScalarField_3D:
    """A field whose values and label depend on the AMR level, so results from different levels can be told apart."""
    unit_bounds = bounds_types.StrictlyIncreasingBounds(
        lower=0.0,
        upper=1.0,
    )
    uniform_grid_domain_3d = domain_models.UniformGridDomain_3D(
        periodicity=(True, True, True),
        domain_bounds=(unit_bounds, unit_bounds, unit_bounds),
        resolution=(8, 8, 8),
    )
    random_values = numpy.random.default_rng(seed=0).random((8, 8, 8))
    return field_models.ScalarField_3D.from_3d_sarray(
        sarray_3d=random_values + amr_level,
        uniform_grid_domain_3d=uniform_grid_domain_3d,
        field_name="density",
        latex_label=rf"\rho_{amr_level}",
        sim_time=0.5,
    )


def _make_registered_field() -> field_registry.RegisteredField:
    return field_registry.RegisteredField(
        name="density",
        latex_label=field_labels.DENSITY,
        field_loader_fn=_load_field_named_after_level,
        expected_properties=field_registry.ExpectedProperties(
            pivot_value=None,
            is_strictly_positive=True,
        ),
    )


def _compute_spectrum(
    *,
    data_dir: pathlib.Path,
    amr_level: int,
) -> spectra.FieldSpectrum:
    field_spectra = spectra.ComputeSpectra(
        snapshot_dirs=[_SNAPSHOT_DIR],
        snapshot_tag=_SNAPSHOT_TAG,
        registered_field=_make_registered_field(),
        index_width=7,
        save_data=True,
        data_dir=data_dir,
        amr_level=amr_level,
    ).run()
    return field_spectra[0]


def _compute_pdf(
    *,
    data_dir: pathlib.Path,
    amr_level: int,
    num_bins: int,
) -> pdfs.FieldPDF:
    field_pdfs = pdfs.ComputePDFs(
        snapshot_dirs=[_SNAPSHOT_DIR],
        snapshot_tag=_SNAPSHOT_TAG,
        registered_field=_make_registered_field(),
        index_width=7,
        comps_to_plot=(),
        num_bins=num_bins,
        save_data=True,
        data_dir=data_dir,
        amr_level=amr_level,
    ).run()
    return field_pdfs[0]


def _compute_time_point(
    *,
    data_dir: pathlib.Path,
    amr_level: int,
) -> time_series.TimePoint:
    computed_time_series = time_series.GenerateTimeSeries(
        snapshot_dirs=[_SNAPSHOT_DIR],
        registered_field=_make_registered_field(),
        field_statistic=time_series.FieldStatistic(
            name="min",
            _compute_fn=lambda field_3d: float(numpy.floor(field_3d.fdata.farray.min())),
        ),
        data_dir=data_dir,
        figures_dir=data_dir,
        save_data=True,
        save_figure=False,
        num_workers=1,
        amr_level=amr_level,
    )._compute_time_series()
    return computed_time_series.time_points[0]


def _compute_all(
    *,
    data_dir: pathlib.Path,
    amr_level: int,
) -> None:
    _ = _compute_spectrum(
        data_dir=data_dir,
        amr_level=amr_level,
    )
    _ = _compute_pdf(
        data_dir=data_dir,
        amr_level=amr_level,
        num_bins=5,
    )
    _ = _compute_time_point(
        data_dir=data_dir,
        amr_level=amr_level,
    )


##
## === TEST SUITE
##


class TestMakeSettingsTag(unittest.TestCase):

    def test_names_every_setting_that_is_given(
        self,
    ):
        self.assertEqual(
            name_output_files.make_settings_tag(
                amr_level=0,
                eos_tag="",
            ),
            "-amr_level=0",
        )
        self.assertEqual(
            name_output_files.make_settings_tag(
                amr_level=2,
                num_bins=30,
                eos_tag="",
            ),
            "-amr_level=2-num_bins=30",
        )
        self.assertEqual(
            name_output_files.make_settings_tag(
                amr_level=None,
                num_bins=30,
                eos_tag="",
            ),
            "-num_bins=30",
        )
        self.assertEqual(
            name_output_files.make_settings_tag(
                amr_level=None,
                eos_tag="-eos=snapshot",
            ),
            "-eos=snapshot",
        )


class TestSavedResults_SettingsChanged(unittest.TestCase):
    """A result saved with one setting must not be reused by a run that asks for another."""

    def test_spectrum_of_another_level_is_recomputed(
        self,
    ):
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            unittest.mock.patch.object(load_snapshot, "QuokkaSnapshot"),
        ):
            for amr_level in (0, 2):
                field_spectrum = _compute_spectrum(
                    data_dir=pathlib.Path(tmp_dir),
                    amr_level=amr_level,
                )
                self.assertEqual(field_spectrum.latex_label.content, rf"\rho_{amr_level}")

    def test_pdf_of_another_level_is_recomputed(
        self,
    ):
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            unittest.mock.patch.object(load_snapshot, "QuokkaSnapshot"),
        ):
            for amr_level in (0, 2):
                field_pdf = _compute_pdf(
                    data_dir=pathlib.Path(tmp_dir),
                    amr_level=amr_level,
                    num_bins=5,
                )
                self.assertEqual(field_pdf.comp_latex_labels[0].content, rf"\rho_{amr_level}")

    def test_pdf_with_other_bins_is_recomputed(
        self,
    ):
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            unittest.mock.patch.object(load_snapshot, "QuokkaSnapshot"),
        ):
            for num_bins in (5, 10):
                field_pdf = _compute_pdf(
                    data_dir=pathlib.Path(tmp_dir),
                    amr_level=0,
                    num_bins=num_bins,
                )
                self.assertEqual(len(field_pdf.grouped_bin_centers[0]), num_bins)

    def test_time_point_of_another_level_is_recomputed(
        self,
    ):
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            unittest.mock.patch.object(load_snapshot, "QuokkaSnapshot"),
        ):
            for amr_level in (0, 2):
                time_point = _compute_time_point(
                    data_dir=pathlib.Path(tmp_dir),
                    amr_level=amr_level,
                )
                self.assertEqual(time_point.value, float(amr_level))

    def test_same_settings_reuse_the_saved_results(
        self,
    ):
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            unittest.mock.patch.object(load_snapshot, "QuokkaSnapshot") as mock_snapshot_cls,
        ):
            for _ in range(2):
                _compute_all(
                    data_dir=pathlib.Path(tmp_dir),
                    amr_level=2,
                )
            ## one read per kind of result, all of them in the first round
            self.assertEqual(mock_snapshot_cls.call_count, 3)


class TestAnimateSavedFigures(unittest.TestCase):

    def test_only_frames_of_the_requested_level_are_used(
        self,
    ):
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            unittest.mock.patch.object(manage_figure, "animate_frames_to_video") as animate_frames,
        ):
            figures_dir = pathlib.Path(tmp_dir)
            for step_index in range(3):
                (figures_dir / f"density-slice-index={step_index}-amr_level=0.png").touch()
            for step_index in range(2):
                (figures_dir / f"density-slice-index={step_index}-amr_level=1.png").touch()
            slices.animate_saved_figures(
                figures_dir=figures_dir,
                fields_to_plot=("density",),
                amr_level=1,
            )
            ## level 1 has too few frames for a video, and must not borrow those of level 0
            animate_frames.assert_not_called()
            slices.animate_saved_figures(
                figures_dir=figures_dir,
                fields_to_plot=("density",),
                amr_level=0,
            )
            animate_frames.assert_called_once()
            self.assertEqual(
                animate_frames.call_args.kwargs["pattern"],
                "density-slice-index=*-amr_level=0.png",
            )


## } U-TEST
