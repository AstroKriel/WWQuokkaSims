## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
import pathlib
import typing

## third-party
import numpy

## personal
from heimdall import (
    bounds_types,
    validate_arrays,
    validate_types,
)
from huginn import manage_log
from jormi.ww_arrays import bin_types, estimate_distributions
from jormi.ww_fields import cartesian_axes
from jormi.ww_fields.uniform_grid.fields_3d import field_models
from jormi.ww_io import json_io, manage_io
from saga import (
    add_color,
    annotate_panel,
    latex_labels,
    manage_figure,
    plot_data,
)

## local
from ww_quokka_sims.sim_io.field_diagnostics import check_saved_results, field_palettes, name_output_files
from ww_quokka_sims.sim_io.snapshots import (
    field_registry,
    find_snapshots,
    load_snapshot,
)

##
## === PDF DATA
##

## the saved JSON also holds one dictionary per component, keyed by its latex-label string, and a
## pressure source where the field depends on the pressure
_REQUIRED_METADATA_KEYS: set[str] = {
    "sim_time",
    "step_index",
    "use_log10_bins",
    "is_volume_weighted",
    "num_values_excluded",
}


def _get_bin_edges_key(
    *,
    use_log10_bins: bool,
) -> str:
    if use_log10_bins:
        return "log10_bin_edges"
    else:
        return "bin_edges"


def _find_comp_label_strings(
    *,
    input_dict: dict[str, typing.Any],
) -> list[str]:
    return [_key for _key, _value in input_dict.items() if isinstance(_value, dict)]


def _find_missing_keys(
    *,
    input_dict: dict[str, typing.Any],
) -> list[str]:
    """Return the keys that a saved PDF needs and `input_dict` does not hold."""
    missing_keys = sorted(_REQUIRED_METADATA_KEYS - input_dict.keys())
    bin_edges_key = _get_bin_edges_key(use_log10_bins=bool(input_dict.get("use_log10_bins", False)))
    for comp_label_string in _find_comp_label_strings(input_dict=input_dict):
        if bin_edges_key not in input_dict[comp_label_string]:
            missing_keys.append(f"{comp_label_string}: {bin_edges_key}")
    return missing_keys


@dataclasses.dataclass(frozen=True)
class FieldPDF:
    sim_time: float
    step_index: find_snapshots.StepIndex
    grouped_bins: list[bin_types.Bins]
    grouped_densities: list[numpy.ndarray]
    grouped_num_values_excluded: list[int]
    comp_latex_labels: list[latex_labels.LatexLabel]
    use_log10_bins: bool = False
    is_volume_weighted: bool = False
    pressure_source: str | None = None

    def __post_init__(
        self,
    ) -> None:
        validate_types.ensure_sequence(
            param=self.grouped_bins,
            valid_seq_types=(list, tuple),
            valid_elem_types=bin_types.Bins,
            param_name="<grouped_bins>",
            seq_length=len(self.comp_latex_labels),
        )
        validate_types.ensure_sequence(
            param=self.grouped_densities,
            valid_seq_types=(list, tuple),
            param_name="<grouped_densities>",
            seq_length=len(self.comp_latex_labels),
        )
        validate_types.ensure_sequence(
            param=self.grouped_num_values_excluded,
            valid_seq_types=(list, tuple),
            valid_elem_types=int,
            param_name="<grouped_num_values_excluded>",
            seq_length=len(self.comp_latex_labels),
        )
        for (bins, densities) in zip(self.grouped_bins, self.grouped_densities):
            validate_arrays.ensure_array(array=densities)
            validate_arrays.ensure_1d(array=densities)
            validate_arrays.ensure_shape(
                array=densities,
                param_name="<densities>",
                expected_shape=(bins.num_bins, ),
            )

    @property
    def num_comps(
        self,
    ) -> int:
        return len(self.comp_latex_labels)

    @property
    def is_scalar(
        self,
    ) -> bool:
        return self.num_comps == 1

    def get_estimated_pdf(
        self,
        *,
        comp_index: int = 0,
    ) -> estimate_distributions.EstimatedPDF:
        """The PDF of one component as a jormi `EstimatedPDF`; empty bins, stored as non-finite log10 densities, have zero density."""
        if (comp_index < 0) or (comp_index >= self.num_comps):
            raise IndexError(f"comp_index {comp_index} out of range [0, {self.num_comps - 1}]")
        log10_densities = self.grouped_densities[comp_index]
        filled_log10_densities = numpy.ma.filled(log10_densities, numpy.nan)
        density_is_nonzero = numpy.isfinite(filled_log10_densities)
        densities = numpy.zeros_like(filled_log10_densities, dtype=numpy.float64)
        densities[density_is_nonzero] = 10.0**filled_log10_densities[density_is_nonzero]
        return estimate_distributions.EstimatedPDF(
            bins=self.grouped_bins[comp_index],
            densities=densities,
        )

    def save_to_file(
        self,
        *,
        file_path: pathlib.Path,
    ) -> None:
        bin_edges_key = _get_bin_edges_key(use_log10_bins=self.use_log10_bins)
        output_dict: dict = {
            "sim_time": self.sim_time,
            "step_index": self.step_index.value,
            "use_log10_bins": self.use_log10_bins,
            "is_volume_weighted": self.is_volume_weighted,
            "num_values_excluded": self.grouped_num_values_excluded,
            **check_saved_results.make_pressure_source_entry(pressure_source=self.pressure_source),
        }
        for comp_index, comp_latex_label in enumerate(self.comp_latex_labels):
            output_dict[comp_latex_label.content] = {
                bin_edges_key: self.grouped_bins[comp_index].bin_edges,
                ## masked entries default to `None` under plain `.tolist()`, not `nan`,
                ## which reloads as an object-dtype array; fill explicitly instead
                "log10_density": numpy.ma.filled(self.grouped_densities[comp_index], numpy.nan),
            }
        json_io.save_dict_to_json_file(
            file_path=file_path,
            input_dict=output_dict,
            overwrite=True,
            verbose=False,
        )

    @staticmethod
    def find_missing_keys_in_file(
        *,
        file_path: pathlib.Path,
    ) -> list[str]:
        """Return the keys that `load_from_file` needs and the file does not hold; empty iff the file can be read."""
        input_dict = json_io.load_json_file_as_dict(
            file_path=file_path,
            verbose=False,
        )
        return _find_missing_keys(input_dict=input_dict)

    @classmethod
    def load_from_file(
        cls,
        *,
        file_path: pathlib.Path,
    ) -> "FieldPDF":
        input_dict = json_io.load_json_file_as_dict(
            file_path=file_path,
            verbose=False,
        )
        missing_keys = _find_missing_keys(input_dict=input_dict)
        keys_are_missing = len(missing_keys) > 0
        if keys_are_missing:
            raise ValueError(
                f"cannot read the PDF saved in {file_path}: it does not hold {missing_keys}, so it was saved in another"
                " format; compute it again from its snapshot.",
            )
        sim_time = float(input_dict["sim_time"])
        step_index = find_snapshots.StepIndex.from_value(step_index_value=int(input_dict["step_index"]))
        comp_label_strings = _find_comp_label_strings(input_dict=input_dict)
        use_log10_bins = bool(input_dict["use_log10_bins"])
        is_volume_weighted = bool(input_dict["is_volume_weighted"])
        bin_edges_key = _get_bin_edges_key(use_log10_bins=use_log10_bins)
        grouped_bins = [
            bin_types.Bins(bin_edges=numpy.array(input_dict[_comp_label_string][bin_edges_key]))
            for _comp_label_string in comp_label_strings
        ]
        grouped_densities = [
            numpy.array(input_dict[_comp_label_string]["log10_density"])
            for _comp_label_string in comp_label_strings
        ]
        comp_latex_labels = [
            latex_labels.LatexLabel(content=_comp_label_string) for _comp_label_string in comp_label_strings
        ]
        return cls(
            sim_time=sim_time,
            step_index=step_index,
            grouped_bins=grouped_bins,
            grouped_densities=grouped_densities,
            grouped_num_values_excluded=input_dict["num_values_excluded"],
            comp_latex_labels=comp_latex_labels,
            use_log10_bins=use_log10_bins,
            is_volume_weighted=is_volume_weighted,
            pressure_source=input_dict.get(check_saved_results.PRESSURE_SOURCE_KEY),
        )


##
## === FILE NAMES
##


def _make_data_tag(
    *,
    registered_field: field_registry.RegisteredField,
    use_amr_leaves: bool,
    weight_by_cell_volume: bool,
    use_log10_bins: bool,
    exclude_undefined: bool,
) -> str:
    """Filename stem, tagged with `exclude_undefined_`, `amr_leaves_`, `volume_weighted_` and/or `log10_` to keep each
    mode's cached output from colliding with (and being silently reused as) another mode's.

    The filename is a hint for humans browsing the directory, not the source of truth (it can
    be renamed); the saved `use_log10_bins`/`is_volume_weighted` flags and `log10_bin_edges`
    key inside the file itself are what downstream code should actually check.
    """
    data_tag = registered_field.name
    if use_amr_leaves:
        data_tag = f"amr_leaves_{data_tag}"
    if weight_by_cell_volume:
        data_tag = f"volume_weighted_{data_tag}"
    if use_log10_bins:
        data_tag = f"log10_{data_tag}"
    if exclude_undefined:
        data_tag = f"exclude_undefined_{data_tag}"
    return data_tag


def _make_settings_tag(
    *,
    use_amr_leaves: bool,
    amr_level: int,
    num_bins: int,
) -> str:
    """AMR leaves pool the cells of every level, so `amr_level` does not change their PDF and is left out."""
    if use_amr_leaves:
        return name_output_files.make_settings_tag(
            amr_level=None,
            num_bins=num_bins,
        )
    else:
        return name_output_files.make_settings_tag(
            amr_level=amr_level,
            num_bins=num_bins,
        )


##
## === FIELD PROCESSING
##


def _find_defined_values(
    *,
    values: numpy.ndarray,
    use_log10_bins: bool,
) -> numpy.ndarray:
    """Return a mask of the values that have a place on the PDF's axis: finite and, for log10 bins, positive."""
    if use_log10_bins:
        return numpy.isfinite(values) & (values > 0.0)
    else:
        return numpy.isfinite(values)


@typing.final
class ComputePDFs:

    def __init__(
        self,
        *,
        snapshot_dirs: list[pathlib.Path],
        snapshot_tag: str,
        registered_field: field_registry.RegisteredField,
        index_width: int,
        comps_to_plot: tuple[cartesian_axes.AxisLike_3D, ...],
        num_bins: int,
        save_data: bool,
        data_dir: pathlib.Path,
        overwrite: bool = False,
        use_log10_bins: bool = False,
        amr_level: int = 0,
        use_amr_leaves: bool = False,
        weight_by_cell_volume: bool = False,
        exclude_undefined: bool = False,
    ):
        if weight_by_cell_volume and not use_amr_leaves:
            raise ValueError("`weight_by_cell_volume` only applies to pooled AMR-leaf PDFs; set `use_amr_leaves` too.")
        self.snapshot_dirs = snapshot_dirs
        self.snapshot_tag = snapshot_tag
        self.registered_field = registered_field
        self.index_width = index_width
        self.comps_to_plot = comps_to_plot
        self.num_bins = int(num_bins)
        self.save_data = save_data
        self.data_dir = data_dir
        self.overwrite = overwrite
        self.use_log10_bins = use_log10_bins
        self.amr_level = amr_level
        self.use_amr_leaves = use_amr_leaves
        self.weight_by_cell_volume = weight_by_cell_volume
        self.exclude_undefined = exclude_undefined

    def _get_data_path(
        self,
        *,
        padded_step_index_string: str,
    ) -> pathlib.Path:
        data_tag = _make_data_tag(
            registered_field=self.registered_field,
            use_amr_leaves=self.use_amr_leaves,
            weight_by_cell_volume=self.weight_by_cell_volume,
            use_log10_bins=self.use_log10_bins,
            exclude_undefined=self.exclude_undefined,
        )
        settings_tag = _make_settings_tag(
            use_amr_leaves=self.use_amr_leaves,
            amr_level=self.amr_level,
            num_bins=self.num_bins,
        )
        return self.data_dir / f"{data_tag}-pdf-index={padded_step_index_string}{settings_tag}.json"

    @staticmethod
    def _estimate_pdf(
        *,
        sarray_3d: numpy.ndarray,
        num_bins: int,
        use_log10_bins: bool,
        weights: numpy.ndarray | None = None,
    ) -> estimate_distributions.EstimatedPDF:
        """Estimate a 1D PDF of `sarray_3d`, optionally binned in log10-space and weighted per value.

        When `use_log10_bins` is set, bins are placed in log10-space of the field itself (not
        just the density axis), since fields spanning orders of magnitude (eg. current density)
        get almost all of their linearly-spaced bins wasted on the rare, large-valued tail,
        leaving the bulk of the distribution unresolved in a single bin.

        Raises if any value is undefined: NaN or infinite or, with `use_log10_bins`, not positive. Leaving
        such values out is the caller's choice; see `_estimate_comp_pdf`.
        """
        flattened_values = sarray_3d.ravel()
        value_is_defined = _find_defined_values(
            values=flattened_values,
            use_log10_bins=use_log10_bins,
        )
        num_undefined = int(numpy.count_nonzero(~value_is_defined))
        if num_undefined > 0:
            if use_log10_bins:
                reason = "NaN, infinite, zero or negative, so they have no place on a log10 axis"
            else:
                reason = "NaN or infinite, so they have no place on the axis"
            raise ValueError(
                f"cannot estimate a PDF: {num_undefined} of {flattened_values.size} values are {reason}. Find out why"
                " they are there, or choose to exclude them with `exclude_undefined`"
                " (`--exclude-undefined` on the command line).",
            )
        if use_log10_bins:
            binned_values = numpy.log10(flattened_values)
        else:
            binned_values = flattened_values
        flattened_weights = None
        if weights is not None:
            flattened_weights = weights.ravel()
            validate_arrays.ensure_finite_array(
                array=flattened_weights,
                param_name="weights",
            )
        return estimate_distributions.estimate_pdf(
            values=binned_values,
            weights=flattened_weights,
            num_bins=num_bins,
        )

    def _estimate_comp_pdf(
        self,
        *,
        sarray_3d: numpy.ndarray,
        step_index: find_snapshots.StepIndex,
        weights: numpy.ndarray | None = None,
    ) -> tuple[estimate_distributions.EstimatedPDF, int]:
        """Estimate the PDF of one component; also return how many values `exclude_undefined` excluded."""
        values = sarray_3d.ravel()
        num_excluded = 0
        if self.exclude_undefined:
            value_is_defined = _find_defined_values(
                values=values,
                use_log10_bins=self.use_log10_bins,
            )
            num_excluded = int(numpy.count_nonzero(~value_is_defined))
            if num_excluded > 0:
                manage_log.log_outcome(
                    f"excluded {num_excluded} of {values.size} values of `{self.registered_field.name}`,"
                    " which have no place on the axis of its PDF.",
                    status=manage_log.OutcomeStatus.WARNING,
                )
            values = values[value_is_defined]
            if weights is not None:
                weights = weights.ravel()[value_is_defined]
        try:
            pdf = self._estimate_pdf(
                sarray_3d=values,
                num_bins=self.num_bins,
                use_log10_bins=self.use_log10_bins,
                weights=weights,
            )
        except ValueError as error:
            raise ValueError(
                f"no PDF of `{self.registered_field.name}` at step {step_index.value}: {error}",
            ) from error
        return pdf, num_excluded

    def _get_leaf_weights(
        self,
        *,
        amr_leaves: load_snapshot.AMRLeaves,
    ) -> numpy.ndarray | None:
        if self.weight_by_cell_volume:
            return amr_leaves.get_cell_volumes()
        return None

    def _compute_vfield_pdf(
        self,
        *,
        vfield_3d: field_models.VectorField_3D,
        step_index: find_snapshots.StepIndex,
    ) -> FieldPDF:
        if len(self.comps_to_plot) == 0:
            raise ValueError(
                f"Vector field `{self.registered_field.name}` requires at least one component to plot; none provided.",
            )
        field_models.ensure_3d_vfield(vfield_3d)
        sim_time = vfield_3d.sim_time
        assert sim_time is not None
        comp_names = sorted(self.comps_to_plot)
        comp_latex_labels = [
            field_models.get_vcomp_latex_label(
                vfield_3d=vfield_3d,
                comp_axis=comp_name,
            ) for comp_name in comp_names
        ]
        grouped_bins: list[bin_types.Bins] = []
        grouped_densities: list[numpy.ndarray] = []
        grouped_num_values_excluded: list[int] = []
        for comp_name in comp_names:
            sarray_3d = vfield_3d.fdata.farray[cartesian_axes.get_axis_index(comp_name)]
            pdf, num_excluded = self._estimate_comp_pdf(
                sarray_3d=sarray_3d,
                step_index=step_index,
            )
            grouped_bins.append(pdf.bins)
            grouped_densities.append(pdf.log10_densities)
            grouped_num_values_excluded.append(num_excluded)
        return FieldPDF(
            sim_time=sim_time,
            step_index=step_index,
            grouped_bins=grouped_bins,
            grouped_densities=grouped_densities,
            grouped_num_values_excluded=grouped_num_values_excluded,
            comp_latex_labels=comp_latex_labels,
            use_log10_bins=self.use_log10_bins,
        )

    def _compute_sfield_pdf(
        self,
        *,
        sfield_3d: field_models.ScalarField_3D,
        step_index: find_snapshots.StepIndex,
    ) -> FieldPDF:
        field_models.ensure_3d_sfield(sfield_3d)
        sim_time = sfield_3d.sim_time
        assert sim_time is not None
        pdf, num_excluded = self._estimate_comp_pdf(
            sarray_3d=sfield_3d.fdata.farray,
            step_index=step_index,
        )
        return FieldPDF(
            sim_time=sim_time,
            step_index=step_index,
            grouped_bins=[pdf.bins],
            grouped_densities=[pdf.log10_densities],
            grouped_num_values_excluded=[num_excluded],
            comp_latex_labels=[field_models.get_sfield_latex_label(sfield_3d=sfield_3d)],
            use_log10_bins=self.use_log10_bins,
        )

    def _compute_sfield_pdf_from_amr_leaves(
        self,
        *,
        amr_leaves: load_snapshot.AMRLeaves,
        sim_time: float,
        step_index: find_snapshots.StepIndex,
    ) -> FieldPDF:
        leaf_weights = self._get_leaf_weights(amr_leaves=amr_leaves)
        pdf, num_excluded = self._estimate_comp_pdf(
            sarray_3d=amr_leaves.values,
            step_index=step_index,
            weights=leaf_weights,
        )
        return FieldPDF(
            sim_time=sim_time,
            step_index=step_index,
            grouped_bins=[pdf.bins],
            grouped_densities=[pdf.log10_densities],
            grouped_num_values_excluded=[num_excluded],
            comp_latex_labels=[self.registered_field.latex_label],
            use_log10_bins=self.use_log10_bins,
            is_volume_weighted=self.weight_by_cell_volume,
        )

    def _compute_vfield_pdf_from_amr_leaves(
        self,
        *,
        amr_leaves_by_axis: dict[cartesian_axes.CartesianAxis_3D, load_snapshot.AMRLeaves],
        sim_time: float,
        step_index: find_snapshots.StepIndex,
    ) -> FieldPDF:
        if len(self.comps_to_plot) == 0:
            raise ValueError(
                f"Vector field `{self.registered_field.name}` requires at least one component to plot; none provided.",
            )
        comp_names = sorted(self.comps_to_plot)
        grouped_bins: list[bin_types.Bins] = []
        grouped_densities: list[numpy.ndarray] = []
        grouped_num_values_excluded: list[int] = []
        comp_latex_labels: list[latex_labels.LatexLabel] = []
        for comp_name in comp_names:
            comp_axis = cartesian_axes.as_axis(comp_name)
            leaf_weights = self._get_leaf_weights(amr_leaves=amr_leaves_by_axis[comp_axis])
            pdf, num_excluded = self._estimate_comp_pdf(
                sarray_3d=amr_leaves_by_axis[comp_axis].values,
                step_index=step_index,
                weights=leaf_weights,
            )
            grouped_bins.append(pdf.bins)
            grouped_densities.append(pdf.log10_densities)
            grouped_num_values_excluded.append(num_excluded)
            comp_latex_labels.append(
                latex_labels.LatexLabel(
                    content=rf"\left[{self.registered_field.latex_label.content}\right]_{comp_axis.axis_index}",
                ),
            )
        return FieldPDF(
            sim_time=sim_time,
            step_index=step_index,
            grouped_bins=grouped_bins,
            grouped_densities=grouped_densities,
            grouped_num_values_excluded=grouped_num_values_excluded,
            comp_latex_labels=comp_latex_labels,
            use_log10_bins=self.use_log10_bins,
            is_volume_weighted=self.weight_by_cell_volume,
        )

    def _compute_snapshot(
        self,
        *,
        snapshot_dir: pathlib.Path,
        step_index: find_snapshots.StepIndex,
    ) -> FieldPDF:
        with load_snapshot.QuokkaSnapshot(
                snapshot_dir=snapshot_dir,
                verbose=False,
        ) as quokka_snapshot:
            if self.use_amr_leaves:
                amr_leaves = self.registered_field.load_amr_leaves(quokka_snapshot=quokka_snapshot)
                sim_time = quokka_snapshot.sim_time
                if isinstance(amr_leaves, dict):
                    return self._compute_vfield_pdf_from_amr_leaves(
                        amr_leaves_by_axis=amr_leaves,
                        sim_time=sim_time,
                        step_index=step_index,
                    )
                else:
                    return self._compute_sfield_pdf_from_amr_leaves(
                        amr_leaves=amr_leaves,
                        sim_time=sim_time,
                        step_index=step_index,
                    )
            else:
                field_3d = self.registered_field.load(
                    quokka_snapshot=quokka_snapshot,
                    amr_level=self.amr_level,
                )
                if isinstance(field_3d, field_models.ScalarField_3D):
                    return self._compute_sfield_pdf(
                        sfield_3d=field_3d,
                        step_index=step_index,
                    )
                elif isinstance(field_3d, field_models.VectorField_3D):
                    return self._compute_vfield_pdf(
                        vfield_3d=field_3d,
                        step_index=step_index,
                    )
                else:
                    raise ValueError(f"{self.registered_field.name} is an unrecognised field type.")

    def run(
        self,
    ) -> list[FieldPDF]:
        field_pdfs: list[FieldPDF] = []
        for snapshot_dir in self.snapshot_dirs:
            step_index = find_snapshots.get_step_index(
                snapshot_dir=snapshot_dir,
                snapshot_tag=self.snapshot_tag,
            )
            padded_step_index_string = step_index.get_padded_string(index_width=self.index_width)
            data_path = self._get_data_path(padded_step_index_string=padded_step_index_string)
            pressure_source = self.registered_field.read_pressure_source(snapshot_dir=snapshot_dir)
            field_pdf = None
            if (not self.overwrite) and check_saved_results.can_reuse_saved_result(
                    file_path=data_path,
                    pressure_source=pressure_source,
            ):
                missing_keys = FieldPDF.find_missing_keys_in_file(file_path=data_path)
                keys_are_missing = len(missing_keys) > 0
                if keys_are_missing:
                    manage_log.log_outcome(
                        f"computing `{data_path.name}` again: the saved copy does not hold {missing_keys}.",
                        status=manage_log.OutcomeStatus.WARNING,
                    )
                else:
                    field_pdf = FieldPDF.load_from_file(file_path=data_path)
            if field_pdf is None:
                field_pdf = dataclasses.replace(
                    self._compute_snapshot(
                        snapshot_dir=snapshot_dir,
                        step_index=step_index,
                    ),
                    pressure_source=pressure_source,
                )
                if self.save_data:
                    manage_io.create_directory(
                        directory=self.data_dir,
                        verbose=False,
                    )
                    field_pdf.save_to_file(file_path=data_path)
            field_pdfs.append(field_pdf)
        field_pdfs.sort(key=lambda _field_pdf: _field_pdf.sim_time)
        return field_pdfs


##
## === FIGURE RENDERING
##


@typing.final
class GeneratePDFs:

    def __init__(
        self,
        *,
        snapshot_dirs: list[pathlib.Path],
        snapshot_tag: str,
        index_width: int,
        data_dir: pathlib.Path,
        figures_dir: pathlib.Path,
        registered_field: field_registry.RegisteredField,
        comps_to_plot: tuple[cartesian_axes.AxisLike_3D, ...],
        num_bins: int,
        save_data: bool,
        save_figure: bool,
        overwrite: bool = False,
        use_log10_bins: bool = False,
        amr_level: int = 0,
        use_amr_leaves: bool = False,
        weight_by_cell_volume: bool = False,
        exclude_undefined: bool = False,
    ):
        self.snapshot_dirs = snapshot_dirs
        self.snapshot_tag = snapshot_tag
        self.index_width = index_width
        self.data_dir = data_dir
        self.figures_dir = figures_dir
        self.registered_field = registered_field
        self.comps_to_plot = comps_to_plot
        self.num_bins = int(num_bins)
        self.save_data = save_data
        self.save_figure = save_figure
        self.overwrite = overwrite
        self.use_log10_bins = use_log10_bins
        self.amr_level = amr_level
        self.use_amr_leaves = use_amr_leaves
        self.weight_by_cell_volume = weight_by_cell_volume
        self.exclude_undefined = exclude_undefined

    @staticmethod
    def _style_panel_grid(
        *,
        panel_grid: manage_figure.PanelGrid,
        comp_latex_labels: list[latex_labels.LatexLabel],
        use_log10_bins: bool,
    ) -> None:
        for comp_index, comp_latex_label in enumerate(comp_latex_labels):
            panel = panel_grid[0][comp_index]
            if use_log10_bins:
                x_latex_label = latex_labels.LatexLabel(
                    content=rf"x \equiv \log_{{10}}({comp_latex_label.content})",
                )
            else:
                x_latex_label = latex_labels.LatexLabel(content=rf"x \equiv {comp_latex_label.content}")
            panel.set_xlabel(x_latex_label.label)
            if comp_index == 0:
                panel.set_ylabel(r"$\log_{10}\big(p(x)\big)$")

    @staticmethod
    def _plot_snapshot(
        *,
        panel_grid: manage_figure.PanelGrid,
        field_pdf: FieldPDF,
        color: annotate_panel.ColorType,
    ) -> None:
        for comp_index in range(field_pdf.num_comps):
            panel = panel_grid[0][comp_index]
            estimated_pdf = field_pdf.get_estimated_pdf(comp_index=comp_index)
            plot_data.plot_pdf(
                panel=panel,
                bin_edges=estimated_pdf.bins.bin_edges,
                densities=estimated_pdf.densities,
                color=color,
            )

    @staticmethod
    def _plot_series(
        *,
        panel_grid: manage_figure.PanelGrid,
        field_pdfs: list[FieldPDF],
    ) -> None:
        last_series_index = max(0, len(field_pdfs) - 1)
        palette = add_color.make_palette(
            config=add_color.SequentialPaletteConfig(
                palette_name=field_palettes.SEQUENTIAL_PALETTE_NAME,
                palette_bounds=bounds_types.IncreasingBounds(
                    lower=0.25,
                    upper=1.0,
                ),
            ),
            value_bounds=bounds_types.IncreasingBounds(
                lower=0.0,
                upper=float(last_series_index),
            ),
        )
        for series_index, field_pdf in enumerate(field_pdfs):
            color = palette.get_color(series_index)
            GeneratePDFs._plot_snapshot(
                panel_grid=panel_grid,
                field_pdf=field_pdf,
                color=color,
            )
        add_color.add_colorbar(
            panels=panel_grid[-1][-1],
            palette=palette,
            label=r"snapshot index",
            colorbar_gap_pt=15.0,
            label_gap_pt=10.0,
        )

    def _save_snapshot_figure(
        self,
        *,
        field_pdf: FieldPDF,
        figure_path: pathlib.Path,
    ) -> None:
        figure, panel_grid = manage_figure.create_figure_grid(
            num_panel_rows=1,
            num_panel_cols=field_pdf.num_comps,
            panel_col_gap_pt=30.0,
        )
        self._plot_snapshot(
            panel_grid=panel_grid,
            field_pdf=field_pdf,
            color="black",
        )
        self._style_panel_grid(
            panel_grid=panel_grid,
            comp_latex_labels=field_pdf.comp_latex_labels,
            use_log10_bins=self.use_log10_bins,
        )
        manage_figure.save_and_close_figure(
            figure=figure,
            figure_path=figure_path,
            verbose=False,
        )

    def _save_summary_figure(
        self,
        *,
        field_pdfs: list[FieldPDF],
        figures_dir: pathlib.Path,
    ) -> None:
        """Combined overlay across every snapshot processed this run; always rebuilt fresh."""
        num_cols = field_pdfs[0].num_comps
        figure, panel_grid = manage_figure.create_figure_grid(
            num_panel_rows=1,
            num_panel_cols=num_cols,
            panel_col_gap_pt=30.0,
        )
        if len(field_pdfs) == 1:
            self._plot_snapshot(
                panel_grid=panel_grid,
                field_pdf=field_pdfs[0],
                color="black",
            )
        else:
            self._plot_series(
                panel_grid=panel_grid,
                field_pdfs=field_pdfs,
            )
        self._style_panel_grid(
            panel_grid=panel_grid,
            comp_latex_labels=field_pdfs[0].comp_latex_labels,
            use_log10_bins=self.use_log10_bins,
        )
        data_tag = _make_data_tag(
            registered_field=self.registered_field,
            use_amr_leaves=self.use_amr_leaves,
            weight_by_cell_volume=self.weight_by_cell_volume,
            exclude_undefined=self.exclude_undefined,
            use_log10_bins=self.use_log10_bins,
        )
        figure_path = figures_dir / f"{data_tag}-pdfs-summary.png"
        manage_figure.save_and_close_figure(
            figure=figure,
            figure_path=figure_path,
            verbose=True,
        )

    def run(
        self,
    ) -> None:
        compute_pdfs_pipeline = ComputePDFs(
            snapshot_dirs=self.snapshot_dirs,
            snapshot_tag=self.snapshot_tag,
            registered_field=self.registered_field,
            index_width=self.index_width,
            comps_to_plot=self.comps_to_plot,
            num_bins=self.num_bins,
            save_data=self.save_data,
            data_dir=self.data_dir,
            overwrite=self.overwrite,
            use_log10_bins=self.use_log10_bins,
            amr_level=self.amr_level,
            use_amr_leaves=self.use_amr_leaves,
            weight_by_cell_volume=self.weight_by_cell_volume,
            exclude_undefined=self.exclude_undefined,
        )
        field_pdfs = compute_pdfs_pipeline.run()
        if field_pdfs and self.save_figure:
            data_tag = _make_data_tag(
                registered_field=self.registered_field,
                use_amr_leaves=self.use_amr_leaves,
                weight_by_cell_volume=self.weight_by_cell_volume,
                exclude_undefined=self.exclude_undefined,
                use_log10_bins=self.use_log10_bins,
            )
            settings_tag = _make_settings_tag(
                use_amr_leaves=self.use_amr_leaves,
                amr_level=self.amr_level,
                num_bins=self.num_bins,
            )
            for field_pdf in field_pdfs:
                padded_step_index_string = field_pdf.step_index.get_padded_string(
                    index_width=self.index_width,
                )
                figure_path = self.figures_dir / f"{data_tag}-pdf-index={padded_step_index_string}{settings_tag}.png"
                if self.overwrite or self.registered_field.needs_pressure or not figure_path.exists():
                    self._save_snapshot_figure(
                        field_pdf=field_pdf,
                        figure_path=figure_path,
                    )
            self._save_summary_figure(
                field_pdfs=field_pdfs,
                figures_dir=self.figures_dir,
            )


## } MODULE
