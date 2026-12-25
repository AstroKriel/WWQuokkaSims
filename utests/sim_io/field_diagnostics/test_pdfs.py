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
from jormi.ww_plots import latex_labels

## local
from ww_quokka_sims.sim_io.field_diagnostics import pdfs
from ww_quokka_sims.sim_io.snapshots import field_registry, find_snapshots

##
## === TEST SUITE
##


class TestEstimatePDF(unittest.TestCase):

    ## a mix of positive, zero, and negative values: all have a place on a linear axis, but only
    ## the positive ones have a place on a log10 axis
    _FIELD_DATA: numpy.ndarray = numpy.array([1.0, 2.0, 4.0, 8.0, -1.0, 0.0])

    def test_linear_bins_span_the_full_raw_range(
        self,
    ):
        pdf = pdfs.ComputePDFs._estimate_pdf(
            sarray_3d=self._FIELD_DATA,
            num_bins=4,
            use_log10_bins=False,
        )
        self.assertEqual(len(pdf.bin_centers), 4)
        self.assertEqual(len(pdf.densities), 4)
        self.assertAlmostEqual(float(pdf.bin_centers.min()), -1.0, places=6)
        self.assertAlmostEqual(float(pdf.bin_centers.max()), 8.0, places=6)

    def test_log10_bins_span_the_range_in_log_space(
        self,
    ):
        pdf = pdfs.ComputePDFs._estimate_pdf(
            sarray_3d=numpy.array([1.0, 2.0, 4.0, 8.0]),
            num_bins=4,
            use_log10_bins=True,
        )
        self.assertEqual(len(pdf.bin_centers), 4)
        self.assertAlmostEqual(float(pdf.bin_centers.min()), numpy.log10(1.0), places=6)
        self.assertAlmostEqual(float(pdf.bin_centers.max()), numpy.log10(8.0), places=6)

    def test_log10_bins_reject_values_that_are_not_positive(
        self,
    ):
        with self.assertRaisesRegex(ValueError, "2 of 6 values"):
            pdfs.ComputePDFs._estimate_pdf(
                sarray_3d=self._FIELD_DATA,
                num_bins=4,
                use_log10_bins=True,
            )

    def test_linear_bins_reject_nan_and_infinite_values(
        self,
    ):
        for bad_value in (numpy.nan, numpy.inf, -numpy.inf):
            with self.subTest(bad_value=bad_value):
                with self.assertRaisesRegex(ValueError, "1 of 3 values"):
                    pdfs.ComputePDFs._estimate_pdf(
                        sarray_3d=numpy.array([1.0, bad_value, 2.0]),
                        num_bins=2,
                        use_log10_bins=False,
                    )

    def test_rejects_undefined_weights(
        self,
    ):
        with self.assertRaises(ValueError):
            pdfs.ComputePDFs._estimate_pdf(
                sarray_3d=numpy.array([1.0, 2.0]),
                num_bins=2,
                use_log10_bins=False,
                weights=numpy.array([1.0, numpy.nan]),
            )

    def test_weights_scale_each_bin_by_its_total_weight(
        self,
    ):
        pdf = pdfs.ComputePDFs._estimate_pdf(
            sarray_3d=numpy.array([0.0, 1.0]),
            num_bins=2,
            use_log10_bins=False,
            weights=numpy.array([1.0, 3.0]),
        )
        self.assertAlmostEqual(float(pdf.densities[1] / pdf.densities[0]), 3.0, places=6)


class TestComputePDFsOptions(unittest.TestCase):

    def test_rejects_volume_weighting_without_amr_leaves(
        self,
    ):
        with self.assertRaises(ValueError):
            pdfs.ComputePDFs(
                snapshot_dirs=[],
                snapshot_tag="plt",
                registered_field=field_registry.REGISTERED_FIELD_LOOKUP["density"],
                index_width=7,
                comps_to_plot=(),
                num_bins=10,
                save_data=False,
                data_dir=pathlib.Path("."),
                use_amr_leaves=False,
                weight_by_cell_volume=True,
            )


class TestExcludeUndefined(unittest.TestCase):

    _VALUES: numpy.ndarray = numpy.array([1.0, 10.0, 100.0, 0.0, numpy.nan])
    _STEP_INDEX: find_snapshots.StepIndex = find_snapshots.StepIndex.from_value(step_index_value=3)

    @staticmethod
    def _create_pipeline(
        *,
        exclude_undefined: bool,
        snapshot_dirs: list[pathlib.Path] | None = None,
        data_dir: pathlib.Path | None = None,
    ) -> pdfs.ComputePDFs:
        return pdfs.ComputePDFs(
            snapshot_dirs=snapshot_dirs or [],
            snapshot_tag="plt",
            registered_field=field_registry.REGISTERED_FIELD_LOOKUP["density"],
            index_width=5,
            comps_to_plot=(),
            num_bins=3,
            save_data=False,
            data_dir=data_dir or pathlib.Path("."),
            use_log10_bins=True,
            exclude_undefined=exclude_undefined,
        )

    def test_stops_by_default_and_names_the_field_and_step(
        self,
    ):
        pipeline = self._create_pipeline(exclude_undefined=False)
        with self.assertRaisesRegex(ValueError, "`density` at step 3.*2 of 5 values"):
            pipeline._estimate_comp_pdf(
                sarray_3d=self._VALUES,
                step_index=self._STEP_INDEX,
            )

    def test_excludes_and_counts_when_asked(
        self,
    ):
        pipeline = self._create_pipeline(exclude_undefined=True)
        pdf, num_excluded = pipeline._estimate_comp_pdf(
            sarray_3d=self._VALUES,
            step_index=self._STEP_INDEX,
            weights=numpy.ones(5),
        )
        self.assertEqual(num_excluded, 2)
        self.assertAlmostEqual(float(pdf.bin_centers.max()), 2.0, places=6)

    def test_the_two_choices_are_saved_under_different_names(
        self,
    ):
        data_paths = {
            self._create_pipeline(exclude_undefined=exclude_undefined)._get_data_path(
                padded_step_index_string="00003",
            )
            for exclude_undefined in (False, True)
        }
        self.assertEqual(len(data_paths), 2)

    def test_recomputes_a_saved_pdf_that_does_not_record_what_was_excluded(
        self,
    ):
        for num_values_excluded, should_recompute in ((None, True), ([0], False)):
            with self.subTest(num_values_excluded=num_values_excluded):
                saved_pdf = pdfs.FieldPDF(
                    sim_time=0.25,
                    step_index=self._STEP_INDEX,
                    grouped_bin_centers=[numpy.array([0.0, 1.0])],
                    grouped_densities=[numpy.array([-1.0, -2.0])],
                    comp_latex_labels=[latex_labels.LatexLabel(content=r"\rho")],
                    grouped_num_values_excluded=num_values_excluded,
                )
                with tempfile.TemporaryDirectory() as tmp_dir:
                    pipeline = self._create_pipeline(
                        exclude_undefined=False,
                        snapshot_dirs=[pathlib.Path(tmp_dir) / "plt00003"],
                        data_dir=pathlib.Path(tmp_dir),
                    )
                    saved_pdf.save_to_file(
                        file_path=pipeline._get_data_path(padded_step_index_string="00003"),
                    )
                    with unittest.mock.patch.object(
                            pipeline,
                            "_compute_snapshot",
                            return_value=saved_pdf,
                    ) as mock_compute_snapshot:
                        loaded_pdfs = pipeline.run()
                self.assertEqual(mock_compute_snapshot.called, should_recompute)
                self.assertEqual(loaded_pdfs[0].grouped_num_values_excluded, num_values_excluded)


class TestPDFDataRoundTrip(unittest.TestCase):

    def test_save_and_load_preserves_volume_weighting_flag(
        self,
    ):
        field_pdf = pdfs.FieldPDF(
            sim_time=0.25,
            step_index=find_snapshots.StepIndex.from_value(step_index_value=3),
            grouped_bin_centers=[numpy.array([0.0, 1.0])],
            grouped_densities=[numpy.array([-1.0, -2.0])],
            comp_latex_labels=[latex_labels.LatexLabel(content=r"\rho")],
            is_volume_weighted=True,
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            file_path = pathlib.Path(tmp_dir) / "pdf.json"
            field_pdf.save_to_file(file_path=file_path)
            loaded = pdfs.FieldPDF.load_from_file(file_path=file_path)
        self.assertTrue(loaded.is_volume_weighted)
        self.assertEqual(loaded.comp_latex_labels, field_pdf.comp_latex_labels)

    def test_loads_files_written_before_the_volume_weighting_flag_existed(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp_dir:
            file_path = pathlib.Path(tmp_dir) / "pdf.json"
            file_path.write_text(
                '{"sim_time": 0.25, "step_index": 3, "use_log10_bins": false,'
                ' "\\\\rho": {"bin_centers": [0.0, 1.0], "log10_density": [-1.0, -2.0]}}',
            )
            loaded = pdfs.FieldPDF.load_from_file(file_path=file_path)
        self.assertFalse(loaded.is_volume_weighted)
        self.assertEqual([_label.content for _label in loaded.comp_latex_labels], [r"\rho"])

    def test_loads_files_that_use_the_earlier_name_of_the_excluded_count(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp_dir:
            file_path = pathlib.Path(tmp_dir) / "pdf.json"
            file_path.write_text(
                '{"sim_time": 0.25, "step_index": 3, "use_log10_bins": false, "num_values_left_out": [0],'
                ' "\\\\rho": {"bin_centers": [0.0, 1.0], "log10_density": [-1.0, -2.0]}}',
            )
            loaded = pdfs.FieldPDF.load_from_file(file_path=file_path)
        self.assertIsNone(loaded.grouped_num_values_excluded)
        self.assertEqual([_label.content for _label in loaded.comp_latex_labels], [r"\rho"])

    def test_save_and_load_preserves_scalar_field_data(
        self,
    ):
        field_pdf = pdfs.FieldPDF(
            sim_time=0.25,
            step_index=find_snapshots.StepIndex.from_value(step_index_value=3),
            grouped_bin_centers=[numpy.array([0.0, 1.0, 2.0])],
            grouped_densities=[numpy.array([-1.0, -2.0, -3.0])],
            comp_latex_labels=[latex_labels.LatexLabel(content=r"\rho")],
            use_log10_bins=True,
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            file_path = pathlib.Path(tmp_dir) / "pdf.json"
            field_pdf.save_to_file(file_path=file_path)
            loaded = pdfs.FieldPDF.load_from_file(file_path=file_path)
        self.assertEqual(loaded.sim_time, field_pdf.sim_time)
        self.assertEqual(loaded.step_index, field_pdf.step_index)
        self.assertEqual(loaded.comp_latex_labels, field_pdf.comp_latex_labels)
        self.assertEqual(loaded.use_log10_bins, field_pdf.use_log10_bins)
        numpy.testing.assert_array_equal(loaded.grouped_bin_centers[0], field_pdf.grouped_bin_centers[0])
        numpy.testing.assert_array_equal(loaded.grouped_densities[0], field_pdf.grouped_densities[0])

    def test_save_and_load_preserves_multi_component_data(
        self,
    ):
        field_pdf = pdfs.FieldPDF(
            sim_time=0.5,
            step_index=find_snapshots.StepIndex.from_value(step_index_value=1),
            grouped_bin_centers=[numpy.array([0.0, 1.0]), numpy.array([2.0, 3.0])],
            grouped_densities=[
                numpy.array([-1.0, -2.0]),
                numpy.array([-3.0, -4.0]),
            ],
            comp_latex_labels=[
                latex_labels.LatexLabel(content=r"v_x"),
                latex_labels.LatexLabel(content=r"v_y"),
            ],
            use_log10_bins=False,
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            file_path = pathlib.Path(tmp_dir) / "pdf.json"
            field_pdf.save_to_file(file_path=file_path)
            loaded = pdfs.FieldPDF.load_from_file(file_path=file_path)
        self.assertEqual(
            sorted(comp_latex_label.content for comp_latex_label in loaded.comp_latex_labels),
            sorted(comp_latex_label.content for comp_latex_label in field_pdf.comp_latex_labels),
        )
        self.assertEqual(loaded.num_comps, field_pdf.num_comps)


class TestFieldPDFAsEstimatedPDF(unittest.TestCase):

    def test_recovers_the_densities_it_was_built_from(
        self,
    ):
        random_generator = numpy.random.default_rng(seed=7)
        estimated_pdf = pdfs.ComputePDFs._estimate_pdf(
            sarray_3d=random_generator.normal(size=2_000),
            num_bins=20,
            use_log10_bins=False,
        )
        field_pdf = pdfs.FieldPDF(
            sim_time=0.25,
            step_index=find_snapshots.StepIndex.from_value(step_index_value=3),
            grouped_bin_centers=[estimated_pdf.bin_centers],
            grouped_densities=[estimated_pdf.log10_densities],
            comp_latex_labels=[latex_labels.LatexLabel(content=r"\rho")],
        )
        recovered_pdf = field_pdf.get_estimated_pdf(comp_index=0)
        numpy.testing.assert_array_equal(recovered_pdf.bin_centers, estimated_pdf.bin_centers)
        numpy.testing.assert_allclose(recovered_pdf.densities, estimated_pdf.densities)

    def test_empty_bins_have_zero_density(
        self,
    ):
        log10_half = float(numpy.log10(0.5))
        field_pdf = pdfs.FieldPDF(
            sim_time=0.25,
            step_index=find_snapshots.StepIndex.from_value(step_index_value=3),
            grouped_bin_centers=[numpy.array([0.0, 1.0, 2.0, 3.0])],
            grouped_densities=[numpy.array([log10_half, numpy.nan, log10_half, numpy.nan])],
            comp_latex_labels=[latex_labels.LatexLabel(content=r"\rho")],
        )
        recovered_pdf = field_pdf.get_estimated_pdf(comp_index=0)
        numpy.testing.assert_allclose(recovered_pdf.densities, [0.5, 0.0, 0.5, 0.0])


## } U-TEST
