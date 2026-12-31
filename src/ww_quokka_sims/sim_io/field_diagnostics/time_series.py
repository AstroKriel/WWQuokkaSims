## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
import pathlib
import typing

from collections import abc as collections_abc

## third-party
import numpy

## personal
from heimdall import (
    layer_errors,
    validate_arrays,
    validate_types,
)
from jormi.ww_arrays import guard_nonfinite_values
from jormi.ww_fields.uniform_grid.fields_3d import field_models
from jormi.ww_fns import parallel_dispatch
from jormi.ww_io import json_io, manage_io
from saga import (
    annotate_panel,
    latex_labels,
    manage_figure,
)

## local
from ww_quokka_sims.sim_io.field_diagnostics import (
    check_saved_results,
    ensure_finite_fields,
    name_output_files,
)
from ww_quokka_sims.sim_io.snapshots import field_registry, load_snapshot

##
## === TIME POINT
##


@dataclasses.dataclass(frozen=True)
class TimePoint:
    sim_time: float
    value: float
    field_name: str
    statistic_name: str
    latex_label: latex_labels.LatexLabel
    pressure_source: str | None = None

    def save_to_file(
        self,
        *,
        file_path: pathlib.Path,
    ) -> None:
        json_io.save_dict_to_json_file(
            file_path=file_path,
            input_dict={
                "sim_time": self.sim_time,
                "value": self.value,
                "field_name": self.field_name,
                "statistic_name": self.statistic_name,
                "latex_label": self.latex_label.content,
                **check_saved_results.make_pressure_source_entry(pressure_source=self.pressure_source),
            },
            overwrite=True,
            verbose=False,
        )

    @classmethod
    def load_from_file(
        cls,
        *,
        file_path: pathlib.Path,
    ) -> "TimePoint":
        data = json_io.load_json_file_as_dict(
            file_path=file_path,
            verbose=False,
        )
        validate_types.ensure_dict_has_keys(
            param=data,
            param_name="<TimePoint JSON>",
            required_keys={
                "sim_time",
                "value",
                "field_name",
                "statistic_name",
                "latex_label",
            },
        )
        value = float(data["value"])
        value_is_finite = bool(numpy.isfinite(value))
        if not value_is_finite:
            raise ValueError(
                f"cannot read the time point saved in {file_path}: its `value` is {value}, so it has no place in a time"
                " series. The file must hold a finite `value`; compute it again (`--overwrite` on the command line),"
                " which stops and says why if the field itself holds NaN or infinite values.",
            )
        return cls(
            sim_time=float(data["sim_time"]),
            value=value,
            field_name=data["field_name"],
            statistic_name=data["statistic_name"],
            latex_label=latex_labels.LatexLabel(content=data["latex_label"]),
            pressure_source=data.get(check_saved_results.PRESSURE_SOURCE_KEY),
        )


##
## === TIME SERIES
##


@dataclasses.dataclass(frozen=True)
class TimeSeries:
    """An in-memory collection of `TimePoint`s, one per snapshot; assembled by loading however many
    of the underlying per-snapshot files already exist, not itself saved as one file.
    """

    time_points: list[TimePoint]

    @property
    def num_time_points(
        self,
    ) -> int:
        return len(self.time_points)

    @property
    def latex_label(
        self,
    ) -> latex_labels.LatexLabel:
        return self.time_points[0].latex_label

    def get_sorted_time_points(
        self,
    ) -> list[TimePoint]:
        return sorted(
            self.time_points,
            key=lambda time_point: time_point.sim_time,
        )


##
## === STATISTIC
##


@dataclasses.dataclass(frozen=True)
class FieldStatistic:
    name: str
    _compute_fn: collections_abc.Callable[[field_models.ScalarField_3D], float]

    def compute_statistic(
        self,
        *,
        field_3d: field_models.ScalarField_3D,
    ) -> float:
        """Compute the statistic; raises if any value is NaN or infinite, since the statistic would be too."""
        ensure_finite_fields.ensure_finite_field(
            field_3d=field_3d,
            result_name=self.name,
        )
        return self._compute_fn(field_3d)


##
## === GENERATE TIME SERIES
##


@dataclasses.dataclass(frozen=True)
class TimePointArgs:
    snapshot_dir: pathlib.Path
    registered_field: field_registry.RegisteredField
    field_statistic: FieldStatistic
    amr_level: int = 0
    use_chunked_reader: bool = False
    cache_path: pathlib.Path | None = None
    pressure_source: str | None = None


@typing.final
class GenerateTimeSeries:

    def __init__(
        self,
        *,
        snapshot_dirs: list[pathlib.Path],
        registered_field: field_registry.RegisteredField,
        field_statistic: FieldStatistic,
        data_dir: pathlib.Path,
        figures_dir: pathlib.Path,
        save_data: bool,
        save_figure: bool,
        num_workers: int | None = None,
        overwrite: bool = False,
        amr_level: int = 0,
        use_chunked_reader: bool = False,
        apply_log10_plot: bool = False,
    ):
        self.snapshot_dirs = sorted(snapshot_dirs)
        self.registered_field = registered_field
        self.field_statistic = field_statistic
        self.data_dir = data_dir
        self.figures_dir = figures_dir
        self.save_data = save_data
        self.save_figure = save_figure
        self.num_workers = num_workers
        self.overwrite = overwrite
        self.amr_level = amr_level
        self.use_chunked_reader = use_chunked_reader
        self.apply_log10_plot = apply_log10_plot

    def _get_cache_path(
        self,
        *,
        snapshot_dir: pathlib.Path,
    ) -> pathlib.Path:
        """Per-snapshot resume-cache path, hidden under `.cache/` so it is never mistaken for real output."""
        settings_tag = name_output_files.make_settings_tag(amr_level=self.amr_level)
        return self.data_dir / ".cache" / "time_series" / self.field_statistic.name / f"{self.registered_field.name}-{snapshot_dir.name}{settings_tag}.json"

    @staticmethod
    def _compute_time_point(
        time_point_args: TimePointArgs,
    ) -> TimePoint:
        with load_snapshot.QuokkaSnapshot(
                snapshot_dir=time_point_args.snapshot_dir,
                verbose=False,
        ) as quokka_snapshot:
            field_3d = time_point_args.registered_field.load(
                quokka_snapshot=quokka_snapshot,
                amr_level=time_point_args.amr_level,
                use_chunked_reader=time_point_args.use_chunked_reader,
            )
        assert isinstance(field_3d, field_models.ScalarField_3D)
        try:
            statistic = time_point_args.field_statistic.compute_statistic(field_3d=field_3d)
        except ValueError as error:
            raise ValueError(
                layer_errors.add_context(
                    context=f"no time series from `{time_point_args.snapshot_dir}`.",
                    caused_by=error,
                ),
            ) from error
        sim_time = field_3d.sim_time
        validate_types.ensure_finite_float(
            param=sim_time,
            param_name="sim_time",
        )
        assert sim_time is not None
        latex_label = latex_labels.LatexLabel(
            content=rf"\mathrm{{{time_point_args.field_statistic.name}}}\big({field_3d.latex_label}\big)",
        )
        time_point = TimePoint(
            sim_time=float(sim_time),
            value=float(statistic),
            field_name=time_point_args.registered_field.name,
            statistic_name=time_point_args.field_statistic.name,
            latex_label=latex_label,
            pressure_source=time_point_args.pressure_source,
        )
        if time_point_args.cache_path is not None:
            manage_io.create_directory(
                directory=time_point_args.cache_path.parent,
                verbose=False,
            )
            time_point.save_to_file(file_path=time_point_args.cache_path)
        return time_point

    def _compute_time_series(
        self,
    ) -> TimeSeries:
        time_points: list[TimePoint] = []
        time_series_args: list[TimePointArgs] = []
        for snapshot_dir in self.snapshot_dirs:
            snapshot_dir = pathlib.Path(snapshot_dir)
            cache_path = self._get_cache_path(snapshot_dir=snapshot_dir)
            pressure_source = self.registered_field.read_pressure_source(snapshot_dir=snapshot_dir)
            time_point = None
            if (not self.overwrite) and check_saved_results.can_reuse_saved_result(
                    file_path=cache_path,
                    pressure_source=pressure_source,
            ):
                time_point = TimePoint.load_from_file(file_path=cache_path)
            if time_point is not None:
                time_points.append(time_point)
            else:
                time_point_args = TimePointArgs(
                    snapshot_dir=snapshot_dir,
                    registered_field=self.registered_field,
                    field_statistic=self.field_statistic,
                    amr_level=self.amr_level,
                    use_chunked_reader=self.use_chunked_reader,
                    cache_path=cache_path,
                    pressure_source=pressure_source,
                )
                time_series_args.append(time_point_args)
        if (self.num_workers != 1) and (len(time_series_args) > 5):
            new_time_points: list[TimePoint] = parallel_dispatch.run_in_parallel(
                worker_fn=GenerateTimeSeries._compute_time_point,
                grouped_args=time_series_args,
                num_workers=self.num_workers,
                timeout_seconds=120,
                show_progress=True,
                enable_plotting=True,
            )
            time_points.extend(new_time_points)
        else:
            for time_point_args in time_series_args:
                time_point = GenerateTimeSeries._compute_time_point(time_point_args=time_point_args)
                time_points.append(time_point)
        return TimeSeries(time_points=time_points)

    @staticmethod
    def _as_arrays(
        *,
        time_points: list[TimePoint],
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        if not (time_points):
            return (
                numpy.asarray([], dtype=float),
                numpy.asarray([], dtype=float),
            )
        else:
            time_array = validate_arrays.as_1d_float64_array(
                [time_point.sim_time for time_point in time_points],
            )
            value_array = validate_arrays.as_1d_float64_array(
                [time_point.value for time_point in time_points],
            )
            return (
                time_array,
                value_array,
            )

    def _save(
        self,
        *,
        time_series: TimeSeries,
    ) -> None:
        manage_io.create_directory(
            directory=self.data_dir,
            verbose=False,
        )
        time_points = time_series.get_sorted_time_points()
        time_array, value_array = self._as_arrays(time_points=time_points)
        output_dict: dict = {
            "sim_times": time_array,
            "values": value_array,
            "field_name": self.registered_field.name,
            "statistic_name": self.field_statistic.name,
            "latex_label": time_series.latex_label.content,
        }
        if self.registered_field.needs_pressure:
            ## one per value, since each snapshot stores its own
            output_dict["pressure_sources"] = [time_point.pressure_source for time_point in time_points]
        json_io.save_dict_to_json_file(
            file_path=self.data_dir /
            f"{self.registered_field.name}-{self.field_statistic.name}-time_series.json",
            input_dict=output_dict,
            overwrite=True,
            verbose=False,
        )

    def _plot(
        self,
        *,
        time_series: TimeSeries,
    ) -> None:
        figure, panel = manage_figure.create_figure()
        time_array, value_array = self._as_arrays(time_points=time_series.get_sorted_time_points())
        if time_array.size == 0:
            annotate_panel.add_text(
                panel=panel,
                x_pos_fraction=0.5,
                y_pos_fraction=0.5,
                label="no data",
                x_alignment="center",
                y_alignment="center",
            )
        else:
            ylabel_content = time_series.latex_label.content
            figure_name = f"{self.registered_field.name}-{self.field_statistic.name}-time_series.png"
            if self.apply_log10_plot:
                if self.registered_field.expected_properties.is_strictly_positive:
                    value_array = guard_nonfinite_values.compute_safe_log10(value_array)
                else:
                    value_array = guard_nonfinite_values.compute_safe_log10(numpy.abs(value_array))
                ylabel_content = rf"\log_{{10}}\big({ylabel_content}\big)"
                figure_name = f"log10_{figure_name}"
            y_latex_label = latex_labels.LatexLabel(content=ylabel_content)
            panel.plot(
                time_array,
                value_array,
                color="black",
                marker="o",
                ls="-",
            )
            panel.set_xlabel("time")
            panel.set_ylabel(y_latex_label.label)
            figure_path = self.figures_dir / figure_name
            manage_figure.save_and_close_figure(
                figure=figure,
                figure_path=figure_path,
                verbose=True,
            )

    def run(
        self,
    ) -> None:
        time_series = self._compute_time_series()
        if self.save_data:
            self._save(time_series=time_series)
        if self.save_figure:
            self._plot(time_series=time_series)


## } MODULE
