## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import json
import pathlib
import tempfile
import typing
import unittest
import unittest.mock

from collections import abc as collections_abc

## third-party
import numpy

## personal
from jormi.ww_fields import cartesian_axes

## local
from utests.sim_io.snapshots import write_plotfile
from ww_quokka_sims._scripts.snapshot_diagnostics import extract_dataset
from ww_quokka_sims.sim_io.field_diagnostics import (
    pdfs,
    profiles,
    slices,
    spectra,
    time_series,
)
from ww_quokka_sims.sim_io.snapshots import field_registry

##
## === HELPERS
##

NUM_CELLS = 8
SNAPSHOT_TAG = "plt"
AXES = (cartesian_axes.CartesianAxis_3D.X2, )


def _write_snapshot(
    *,
    snapshot_dir: pathlib.Path,
    metadata_text: str,
    stores_pressure: bool = False,
) -> None:
    rng = numpy.random.default_rng(seed=3)
    sarray_shape = (NUM_CELLS, NUM_CELLS, NUM_CELLS)
    sarray_lookup = {
        "gasDensity": rng.uniform(0.5, 2.0, sarray_shape),
        "gasEnergy": rng.uniform(20.0, 30.0, sarray_shape),
    }
    for axis_label in ("x", "y", "z"):
        sarray_lookup[f"{axis_label}-GasMomentum"] = rng.uniform(-1.0, 1.0, sarray_shape)
        sarray_lookup[f"{axis_label}-BField"] = rng.uniform(-1.0, 1.0, sarray_shape)
    if stores_pressure:
        sarray_lookup["gas_pressure"] = rng.uniform(1.0, 2.0, sarray_shape)
    write_plotfile.write_plotfile(
        snapshot_dir=snapshot_dir,
        sarray_lookup=sarray_lookup,
        num_box_cells=NUM_CELLS,
        metadata_text=metadata_text,
    )


def _make_shared_kwargs(
    *,
    snapshot_dir: pathlib.Path,
    data_dir: pathlib.Path,
    field_name: str,
    overwrite: bool = False,
) -> dict[str, typing.Any]:
    return {
        "snapshot_dirs": [snapshot_dir],
        "snapshot_tag": SNAPSHOT_TAG,
        "registered_field": field_registry.REGISTERED_FIELD_LOOKUP[field_name],
        "index_width": 5,
        "save_data": True,
        "data_dir": data_dir,
        "overwrite": overwrite,
    }


def _save_spectrum(
    **path_kwargs: typing.Any,
) -> None:
    _ = spectra.ComputeSpectra(**_make_shared_kwargs(**path_kwargs)).run()


def _save_pdf(
    **path_kwargs: typing.Any,
) -> None:
    _ = pdfs.ComputePDFs(
        **_make_shared_kwargs(**path_kwargs),
        comps_to_plot=(),
        num_bins=5,
    ).run()


def _save_profile(
    **path_kwargs: typing.Any,
) -> None:
    _ = profiles.ComputeCompProfiles(
        **_make_shared_kwargs(**path_kwargs),
        comps_to_plot=(),
        axes_to_slice=AXES,
    ).run()


def _save_time_series(
    *,
    snapshot_dir: pathlib.Path,
    data_dir: pathlib.Path,
    field_name: str,
    overwrite: bool = False,
) -> None:
    time_series.GenerateTimeSeries(
        snapshot_dirs=[snapshot_dir],
        registered_field=field_registry.REGISTERED_FIELD_LOOKUP[field_name],
        field_statistic=time_series.FieldStatistic(
            name="mean",
            _compute_fn=lambda field_3d: float(field_3d.fdata.farray.mean()),
        ),
        data_dir=data_dir,
        figures_dir=data_dir,
        save_data=True,
        save_figure=False,
        num_workers=1,
        overwrite=overwrite,
    ).run()


def _save_slices(
    *,
    snapshot_dir: pathlib.Path,
    data_dir: pathlib.Path,
    field_name: str,
    overwrite: bool = False,
    use_native_slice: bool = False,
) -> None:
    slices.generate_field_slices_in_serial(
        snapshot_tag=SNAPSHOT_TAG,
        fields_to_plot=(field_name, ),
        comps_to_plot=(),
        axes_to_slice=AXES,
        snapshot_dirs=[snapshot_dir],
        data_dir=data_dir,
        figures_dir=data_dir,
        index_width=5,
        save_data=True,
        save_figure=False,
        overwrite=overwrite,
        use_native_slice=use_native_slice,
    )


def _save_native_slices(
    **path_kwargs: typing.Any,
) -> None:
    _save_slices(
        **path_kwargs,
        use_native_slice=True,
    )


def _save_dataset(
    *,
    snapshot_dir: pathlib.Path,
    data_dir: pathlib.Path,
    field_name: str,
    overwrite: bool = False,
) -> None:
    extract_dataset.extract_fields_in_serial(
        snapshot_tag=SNAPSHOT_TAG,
        fields_to_extract=(field_name, ),
        comps_to_extract=(),
        snapshot_dirs=[snapshot_dir],
        data_dir=data_dir,
        index_width=5,
        overwrite=overwrite,
    )


SAVE_FN_LOOKUP: dict[str, collections_abc.Callable[..., None]] = {
    "spectrum": _save_spectrum,
    "pdf": _save_pdf,
    "profile": _save_profile,
    "time series": _save_time_series,
    "slice": _save_slices,
    "native slice": _save_native_slices,
    "dataset": _save_dataset,
}


def _load_saved(
    *,
    data_dir: pathlib.Path,
) -> dict[str, dict[str, typing.Any]]:
    """Load every saved file, with arrays as lists so that they can be compared."""
    saved_lookup: dict[str, dict[str, typing.Any]] = {}
    for file_path in sorted(data_dir.rglob("*")):
        if file_path.suffix == ".npz":
            with numpy.load(file_path) as npz:
                saved_lookup[file_path.name] = {_key: npz[_key].tolist() for _key in npz.files}
        elif file_path.suffix == ".json":
            saved_lookup[file_path.name] = json.loads(file_path.read_text())
    return saved_lookup


def _remove_recorded_sources(
    *,
    data_dir: pathlib.Path,
) -> None:
    for file_path in sorted(data_dir.rglob("*")):
        if file_path.suffix == ".npz":
            with numpy.load(file_path) as npz:
                saved_arrays = {_key: npz[_key] for _key in npz.files if _key != "pressure_source"}
            numpy.savez(file_path, **saved_arrays)
        elif file_path.suffix == ".json":
            saved_dict = json.loads(file_path.read_text())
            saved_dict.pop("pressure_source", None)
            file_path.write_text(json.dumps(saved_dict))


def _get_recorded_source(
    saved_dict: dict[str, typing.Any],
) -> typing.Any:
    if "pressure_sources" in saved_dict:
        assert len(saved_dict["pressure_sources"]) == 1
        return saved_dict["pressure_sources"][0]
    else:
        return saved_dict.get("pressure_source")


##
## === TEST SUITE
##


class TestSavedResults_PressureSource(unittest.TestCase):

    def test_every_result_records_its_source_and_is_computed_again_if_that_changes(
        self,
    ):
        for result_name, save_fn in SAVE_FN_LOOKUP.items():
            with self.subTest(result_name=result_name), tempfile.TemporaryDirectory() as tmp_dir:
                snapshot_dir = pathlib.Path(tmp_dir) / "plt00000"
                data_dir = pathlib.Path(tmp_dir) / "data"
                data_dir.mkdir()
                saved_lookups: list[dict[str, dict[str, typing.Any]]] = []
                for metadata_text, expected_source in (
                    ("eos: {backend: ideal, gamma: 1.4}", "gamma=1.4"),
                    ("eos: {backend: ideal, gamma: 1, cs_isothermal: 2}", "cs_isothermal=2.0"),
                ):
                    if snapshot_dir.exists():
                        (snapshot_dir / "metadata.yaml").write_text(metadata_text)
                    else:
                        _write_snapshot(
                            snapshot_dir=snapshot_dir,
                            metadata_text=metadata_text,
                        )
                    save_fn(
                        snapshot_dir=snapshot_dir,
                        data_dir=data_dir,
                        field_name="pressure",
                    )
                    saved_lookup = _load_saved(data_dir=data_dir)
                    self.assertGreater(len(saved_lookup), 0)
                    for file_name, saved_dict in saved_lookup.items():
                        self.assertNotIn("eos", file_name)
                        self.assertEqual(_get_recorded_source(saved_dict), expected_source)
                    saved_lookups.append(saved_lookup)
                self.assertEqual(saved_lookups[0].keys(), saved_lookups[1].keys())
                self.assertNotEqual(saved_lookups[0], saved_lookups[1])

    def test_results_without_a_source_stop_unless_they_are_overwritten(
        self,
    ):
        for result_name, save_fn in SAVE_FN_LOOKUP.items():
            with self.subTest(result_name=result_name), tempfile.TemporaryDirectory() as tmp_dir:
                snapshot_dir = pathlib.Path(tmp_dir) / "plt00000"
                data_dir = pathlib.Path(tmp_dir) / "data"
                data_dir.mkdir()
                _write_snapshot(
                    snapshot_dir=snapshot_dir,
                    metadata_text="eos: {backend: ideal, gamma: 1.4}",
                )
                path_kwargs = {
                    "snapshot_dir": snapshot_dir,
                    "data_dir": data_dir,
                    "field_name": "pressure",
                }
                save_fn(**path_kwargs)
                expected_lookup = _load_saved(data_dir=data_dir)
                _remove_recorded_sources(data_dir=data_dir)
                lookup_without_sources = _load_saved(data_dir=data_dir)
                self.assertNotEqual(lookup_without_sources, expected_lookup)
                with self.assertRaisesRegex(ValueError, "must hold `pressure_source`"):
                    save_fn(**path_kwargs)
                self.assertEqual(_load_saved(data_dir=data_dir), lookup_without_sources)
                save_fn(
                    **path_kwargs,
                    overwrite=True,
                )
                self.assertEqual(_load_saved(data_dir=data_dir), expected_lookup)

    def test_results_with_the_same_source_are_reused(
        self,
    ):
        for result_name, save_fn in SAVE_FN_LOOKUP.items():
            with self.subTest(result_name=result_name), tempfile.TemporaryDirectory() as tmp_dir:
                snapshot_dir = pathlib.Path(tmp_dir) / "plt00000"
                data_dir = pathlib.Path(tmp_dir) / "data"
                data_dir.mkdir()
                _write_snapshot(
                    snapshot_dir=snapshot_dir,
                    metadata_text="{}",
                    stores_pressure=True,
                )
                path_kwargs = {
                    "snapshot_dir": snapshot_dir,
                    "data_dir": data_dir,
                    "field_name": "pressure",
                }
                save_fn(**path_kwargs)
                saved_lookup = _load_saved(data_dir=data_dir)
                for saved_dict in saved_lookup.values():
                    self.assertEqual(_get_recorded_source(saved_dict), "gas_pressure")
                with unittest.mock.patch.object(field_registry.RegisteredField, "load") as mock_load:
                    with unittest.mock.patch.object(
                            field_registry.RegisteredField,
                            "load_native_slice",
                    ) as mock_load_native_slice:
                        save_fn(**path_kwargs)
                mock_load.assert_not_called()
                mock_load_native_slice.assert_not_called()

    def test_other_fields_record_no_source(
        self,
    ):
        for result_name, save_fn in SAVE_FN_LOOKUP.items():
            with self.subTest(result_name=result_name), tempfile.TemporaryDirectory() as tmp_dir:
                snapshot_dir = pathlib.Path(tmp_dir) / "plt00000"
                data_dir = pathlib.Path(tmp_dir) / "data"
                data_dir.mkdir()
                _write_snapshot(
                    snapshot_dir=snapshot_dir,
                    metadata_text="{}",
                )
                save_fn(
                    snapshot_dir=snapshot_dir,
                    data_dir=data_dir,
                    field_name="density",
                )
                for saved_dict in _load_saved(data_dir=data_dir).values():
                    self.assertNotIn("pressure_source", saved_dict)
                    self.assertNotIn("pressure_sources", saved_dict)

    def test_only_fields_that_need_the_pressure_have_a_source(
        self,
    ):
        field_names = {
            registered_field.name
            for registered_field in field_registry.REGISTERED_FIELD_LOOKUP.values()
            if registered_field.needs_pressure
        }
        self.assertEqual(field_names, {"pressure", "plasma_beta"})


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
