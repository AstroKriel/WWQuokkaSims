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
from heimdall import bounds_types
from huginn import manage_log
from jormi.ww_arrays import guard_nonfinite_values
from jormi.ww_fields import cartesian_axes
from jormi.ww_fields.uniform_grid.fields_3d import domain_models, field_models
from jormi.ww_fns import parallel_dispatch
from jormi.ww_io import manage_io
from saga import (
    add_color,
    annotate_panel,
    latex_labels,
    manage_figure,
    plot_data,
)

## local
from ww_quokka_sims.sim_io.field_diagnostics import (
    check_saved_results,
    field_palettes,
    name_output_files,
)
from ww_quokka_sims.sim_io.snapshots import (
    field_registry,
    find_snapshots,
    load_snapshot,
)

##
## === SLICED FIELD
##

AxisBounds = tuple[tuple[float, float], tuple[float, float]]


@dataclasses.dataclass(frozen=True)
class FieldSlice:
    """A single 2D slice, self-contained enough to plot without the raw snapshot or uniform_grid_domain."""

    sarray_2d: numpy.ndarray
    axis_bounds: AxisBounds
    min_value: float
    max_value: float
    comp_latex_label: latex_labels.LatexLabel
    sim_time: float
    step_index: find_snapshots.StepIndex
    amr_level: int = 0
    pressure_source: str | None = None

    def save_to_file(
        self,
        *,
        file_path: pathlib.Path,
    ) -> None:
        numpy.savez(
            file_path,
            sarray_2d=self.sarray_2d,
            axis_bounds=numpy.array(self.axis_bounds),
            comp_label=self.comp_latex_label.content,
            min_value=self.min_value,
            max_value=self.max_value,
            sim_time=self.sim_time,
            step_index=self.step_index.value,
            amr_level=self.amr_level,
            **check_saved_results.make_pressure_source_entry(pressure_source=self.pressure_source),
        )

    @classmethod
    def load_from_file(
        cls,
        *,
        file_path: pathlib.Path,
    ) -> "FieldSlice":
        with numpy.load(file_path) as npz:
            pressure_source = None
            if check_saved_results.PRESSURE_SOURCE_KEY in npz:
                pressure_source = str(npz[check_saved_results.PRESSURE_SOURCE_KEY])
            saved_bounds = npz["axis_bounds"]
            axis_bounds: AxisBounds = (
                (float(saved_bounds[0][0]), float(saved_bounds[0][1])),
                (float(saved_bounds[1][0]), float(saved_bounds[1][1])),
            )
            return cls(
                sarray_2d=npz["sarray_2d"],
                axis_bounds=axis_bounds,
                min_value=float(npz["min_value"]),
                max_value=float(npz["max_value"]),
                comp_latex_label=latex_labels.LatexLabel(content=str(npz["comp_label"])),
                sim_time=float(npz["sim_time"]),
                step_index=find_snapshots.StepIndex.from_value(step_index_value=int(npz["step_index"])),
                amr_level=int(npz["amr_level"]),
                pressure_source=pressure_source,
            )


##
## === DATA CLASSES
##


@dataclasses.dataclass(frozen=True)
class ResolvedFieldArgs:
    registered_field: field_registry.RegisteredField
    amr_level: int = 0
    use_native_slice: bool = False


class WorkerArgs(typing.NamedTuple):
    """Flat, pickleable argument bundle passed to the parallel slice-render worker."""

    snapshot_dir: str
    snapshot_tag: str
    registered_field: field_registry.RegisteredField
    comps_to_plot: tuple[cartesian_axes.CartesianAxis_3D, ...]
    axes_to_slice: tuple[cartesian_axes.CartesianAxis_3D, ...]
    data_dir: str
    figures_dir: str
    index_width: int
    save_data: bool
    save_figure: bool
    overwrite: bool
    hide_annotations: bool
    amr_level: int = 0
    apply_log10_plot: bool = False
    use_native_slice: bool = False


@dataclasses.dataclass(frozen=True)
class SnapshotData:
    uniform_grid_domain: domain_models.UniformGridDomain_3D
    field_3d: field_models.AnyField_3D

    @property
    def sim_time(
        self,
    ) -> float:
        sim_time = self.field_3d.sim_time
        if (sim_time is None) or (not numpy.isfinite(sim_time)):
            msg = f"Invalid sim_time for field: {sim_time!r}."
            manage_log.log_outcome(
                msg,
                status=manage_log.OutcomeStatus.ERROR,
            )
            raise RuntimeError(msg)
        return float(sim_time)


@dataclasses.dataclass(frozen=True)
class FieldComp:
    sarray_3d: numpy.ndarray
    latex_label: latex_labels.LatexLabel
    comp_axis: cartesian_axes.CartesianAxis_3D | None = None


class SlicedComp(typing.NamedTuple):
    """One field component, sliced along every requested axis."""

    comp_latex_label: latex_labels.LatexLabel
    sliced_by_axis: dict[cartesian_axes.CartesianAxis_3D, "FieldSlice"]


##
## === FIELD PROCESSING
##


def _axis_to_index(
    *,
    axis: cartesian_axes.CartesianAxis_3D,
) -> int:
    return cartesian_axes.get_axis_index(axis)


def get_slice_bounds(
    *,
    uniform_grid_domain: domain_models.UniformGridDomain_3D,
    axis_to_slice: cartesian_axes.CartesianAxis_3D,
) -> AxisBounds:
    """Return physical bounds of the two plane axes (i.e. those not being sliced)."""
    x0_bounds, x1_bounds, x2_bounds = uniform_grid_domain.domain_bounds
    x0_pair = (x0_bounds.lower, x0_bounds.upper)
    x1_pair = (x1_bounds.lower, x1_bounds.upper)
    x2_pair = (x2_bounds.lower, x2_bounds.upper)
    if axis_to_slice == cartesian_axes.CartesianAxis_3D.X2:
        return (x0_pair, x1_pair)
    elif axis_to_slice == cartesian_axes.CartesianAxis_3D.X1:
        return (x0_pair, x2_pair)
    else:
        return (x1_pair, x2_pair)


def get_slice_labels(
    *,
    axis_to_slice: cartesian_axes.CartesianAxis_3D,
) -> tuple[latex_labels.LatexLabel, latex_labels.LatexLabel]:
    axes_plane = [axis for axis in cartesian_axes.DEFAULT_3D_AXES_ORDER if axis != axis_to_slice]
    return (
        axes_plane[0].axis_latex_label,
        axes_plane[1].axis_latex_label,
    )


def get_slice_plane_label(
    *,
    axis_to_slice: cartesian_axes.CartesianAxis_3D,
) -> latex_labels.LatexLabel:
    """Return the "which plane was sliced" annotation text; a pure function of `axis_to_slice` alone."""
    label_parts: list[str] = []
    for axis in cartesian_axes.DEFAULT_3D_AXES_ORDER:
        if axis == axis_to_slice:
            label_parts.append(rf"{axis.axis_latex_label.content}=L_{axis.axis_index}/2")
        else:
            label_parts.append(axis.axis_latex_label.content)
    return latex_labels.LatexLabel(content="(" + ", ".join(label_parts) + ")")


def _compute_min_max(
    *,
    sarray_2d: numpy.ndarray,
) -> tuple[float, float]:
    return (
        float(numpy.nanmin(sarray_2d)),
        float(numpy.nanmax(sarray_2d)),
    )


def slice_3d_farray(
    *,
    farray_3d: numpy.ndarray,
    axis_to_slice: cartesian_axes.CartesianAxis_3D,
    uniform_grid_domain: domain_models.UniformGridDomain_3D,
    comp_latex_label: latex_labels.LatexLabel,
    sim_time: float,
    step_index: find_snapshots.StepIndex,
    amr_level: int,
) -> FieldSlice:
    num_cells_x0, num_cells_x1, num_cells_x2 = farray_3d.shape
    if axis_to_slice == cartesian_axes.CartesianAxis_3D.X2:
        sarray_2d = farray_3d[:, :, num_cells_x2 // 2]
    elif axis_to_slice == cartesian_axes.CartesianAxis_3D.X1:
        sarray_2d = farray_3d[:, num_cells_x1 // 2, :]
    else:
        sarray_2d = farray_3d[num_cells_x0 // 2, :, :]
    axis_bounds = get_slice_bounds(
        uniform_grid_domain=uniform_grid_domain,
        axis_to_slice=axis_to_slice,
    )
    min_value, max_value = _compute_min_max(sarray_2d=sarray_2d)
    return FieldSlice(
        sarray_2d=sarray_2d,
        axis_bounds=axis_bounds,
        min_value=min_value,
        max_value=max_value,
        comp_latex_label=comp_latex_label,
        sim_time=sim_time,
        step_index=step_index,
        amr_level=amr_level,
    )


##
## === FIGURE RENDERING
##


@dataclasses.dataclass(frozen=True)
class GenerateFieldSlices:
    snapshot_tag: str
    field_args: ResolvedFieldArgs
    comps_to_plot: tuple[cartesian_axes.CartesianAxis_3D, ...]
    axes_to_slice: tuple[cartesian_axes.CartesianAxis_3D, ...]
    save_data: bool
    save_figure: bool
    overwrite: bool = False
    hide_annotations: bool = False
    apply_log10_plot: bool = False

    @staticmethod
    def plot_slice(
        *,
        panel: manage_figure.Panel,
        sim_time: float,
        field_slice: FieldSlice,
        plane_latex_label: latex_labels.LatexLabel,
        comp_latex_label: latex_labels.LatexLabel,
        palette_config: add_color.PaletteConfig,
        show_colorbar_label: bool = True,
        hide_annotations: bool = False,
    ) -> None:
        (axis0_lower, axis0_upper), (axis1_lower, axis1_upper) = field_slice.axis_bounds
        array_axes = plot_data.ArrayAxes(
            data_format="xy",
            axis0_bounds=bounds_types.StrictlyIncreasingBounds(
                lower=axis0_lower,
                upper=axis0_upper,
            ),
            axis1_bounds=bounds_types.StrictlyIncreasingBounds(
                lower=axis1_lower,
                upper=axis1_upper,
            ),
        )
        palette = plot_data.plot_2d_array(
            panel=panel,
            array_2d=field_slice.sarray_2d,
            array_axes=array_axes,
            data_aspect_ratio="equal",
            colorbar_bounds=bounds_types.IncreasingBounds(
                lower=field_slice.min_value,
                upper=field_slice.max_value,
            ),
            palette_config=palette_config,
            add_colorbar=False,
        )
        ## every column in a row shares the same quantity, so only the rightmost one
        ## needs the label; the bar and its own tick values still belong on every column
        if show_colorbar_label:
            colorbar_label = comp_latex_label.label
        else:
            colorbar_label = None
        add_color.add_colorbar(
            panels=panel,
            palette=palette,
            label=colorbar_label,
            colorbar_side="right",
            colorbar_gap_pt=15.0,
            label_gap_pt=10.0,
        )
        if not hide_annotations:
            annotate_panel.add_text(
                panel=panel,
                x_pos_fraction=0.5,
                y_pos_fraction=0.95,
                x_alignment="center",
                y_alignment="top",
                label=f"min-value = {field_slice.min_value:.2e}\nmax-value = {field_slice.max_value:.2e}",
                box_alpha=0.5,
            )
            annotate_panel.add_text(
                panel=panel,
                x_pos_fraction=0.5,
                y_pos_fraction=0.5,
                x_alignment="center",
                y_alignment="center",
                label=rf"$t = {sim_time:.2f}$",
                box_alpha=0.5,
            )
            annotate_panel.add_text(
                panel=panel,
                x_pos_fraction=0.5,
                y_pos_fraction=0.05,
                x_alignment="center",
                y_alignment="bottom",
                label=plane_latex_label.label,
                box_alpha=0.5,
            )

    def _load_snapshot(
        self,
        *,
        snapshot_dir: pathlib.Path,
    ) -> SnapshotData:
        amr_level = self.field_args.amr_level
        with load_snapshot.QuokkaSnapshot(
                snapshot_dir=snapshot_dir,
                verbose=False,
        ) as quokka_snapshot:
            uniform_grid_domain = quokka_snapshot.load_3d_uniform_grid_domain(amr_level=amr_level)
            field_3d = self.field_args.registered_field.load(
                quokka_snapshot=quokka_snapshot,
                amr_level=amr_level,
            )
        return SnapshotData(
            uniform_grid_domain=uniform_grid_domain,
            field_3d=field_3d,
        )

    def _get_field_comps(
        self,
        *,
        field_3d: field_models.AnyField_3D,
    ) -> list[FieldComp]:
        field_name = self.field_args.registered_field.name
        if isinstance(field_3d, field_models.ScalarField_3D):
            sarray_3d = field_models.extract_3d_sarray(
                sfield_3d=field_3d,
                param_name=f"<{field_name}_sfield_3d>",
            )
            return [
                FieldComp(
                    sarray_3d=sarray_3d,
                    latex_label=field_models.get_sfield_latex_label(sfield_3d=field_3d),
                ),
            ]
        elif isinstance(field_3d, field_models.VectorField_3D):
            if not self.comps_to_plot:
                raise ValueError(
                    f"Vector field `{field_name}` requires at least one component to plot; none provided.",
                )
            varray_3d = field_models.extract_3d_varray(
                vfield_3d=field_3d,
                param_name=f"<{field_name}_vfield_3d>",
            )
            return [
                FieldComp(
                    sarray_3d=varray_3d[_axis_to_index(axis=comp_axis)],
                    latex_label=field_models.get_vcomp_latex_label(
                        vfield_3d=field_3d,
                        comp_axis=comp_axis,
                    ),
                    comp_axis=comp_axis,
                ) for comp_axis in self.comps_to_plot
            ]
        else:
            raise ValueError(f"{field_name} is an unrecognised field type.")

    def _slice_field_comps(
        self,
        *,
        field_comps: list[FieldComp],
        uniform_grid_domain: domain_models.UniformGridDomain_3D,
        sim_time: float,
        step_index: find_snapshots.StepIndex,
    ) -> list[SlicedComp]:
        return [
            SlicedComp(
                comp_latex_label=field_comp.latex_label,
                sliced_by_axis={
                    axis_to_slice:
                    slice_3d_farray(
                        farray_3d=field_comp.sarray_3d,
                        axis_to_slice=axis_to_slice,
                        uniform_grid_domain=uniform_grid_domain,
                        comp_latex_label=field_comp.latex_label,
                        sim_time=sim_time,
                        step_index=step_index,
                        amr_level=self.field_args.amr_level,
                    )
                    for axis_to_slice in self.axes_to_slice
                },
            )
            for field_comp in field_comps
        ]

    @staticmethod
    def _build_native_field_slice(
        *,
        sarray_2d: numpy.ndarray,
        axis_bounds: AxisBounds,
        comp_latex_label: latex_labels.LatexLabel,
        sim_time: float,
        step_index: find_snapshots.StepIndex,
    ) -> FieldSlice:
        ## `load_native_slice`-family readers return [row=height_axis, col=width_axis] ("ij");
        ## the `FieldSlice`/`plot_2d_array` convention this feeds into is [x, y] ("xy")
        sarray_2d = sarray_2d.T
        min_value, max_value = _compute_min_max(sarray_2d=sarray_2d)
        return FieldSlice(
            sarray_2d=sarray_2d,
            axis_bounds=axis_bounds,
            min_value=min_value,
            max_value=max_value,
            comp_latex_label=comp_latex_label,
            sim_time=sim_time,
            step_index=step_index,
            amr_level=0,
        )

    def _load_native_sliced_comps(
        self,
        *,
        snapshot_dir: pathlib.Path,
        step_index: find_snapshots.StepIndex,
    ) -> tuple[list[tuple[cartesian_axes.CartesianAxis_3D | None, SlicedComp]], float]:
        """
        Native-resolution equivalent of `_load_snapshot`+`_get_field_comps`+`_slice_field_comps`
        combined: never materializes a dense whole-domain array, since a native-slice loader
        already returns one already-sliced 2D array per (axis, component) pair. Always reads
        the domain's own midpoint coordinate along each sliced axis, matching `slice_3d_farray`'s
        whole-domain mid-index convention; ignores `amr_level` (every level is read natively).
        """
        registered_field = self.field_args.registered_field
        field_name = registered_field.name
        grouped_field_slices: dict[
            cartesian_axes.CartesianAxis_3D | None,
            dict[cartesian_axes.CartesianAxis_3D, FieldSlice],
        ] = {}
        grouped_comp_labels: dict[cartesian_axes.CartesianAxis_3D | None, latex_labels.LatexLabel] = {}
        with load_snapshot.QuokkaSnapshot(
                snapshot_dir=snapshot_dir,
                verbose=False,
        ) as quokka_snapshot:
            sim_time = quokka_snapshot.sim_time
            uniform_grid_domain = quokka_snapshot.load_3d_uniform_grid_domain(amr_level=0)
            for axis_to_slice in self.axes_to_slice:
                sliced_axis_bounds = uniform_grid_domain.domain_bounds[
                    cartesian_axes.get_axis_index(axis_to_slice)]
                slice_coordinate = (sliced_axis_bounds.lower + sliced_axis_bounds.upper) / 2.0
                axis_bounds = get_slice_bounds(
                    uniform_grid_domain=uniform_grid_domain,
                    axis_to_slice=axis_to_slice,
                )
                native_result = registered_field.load_native_slice(
                    quokka_snapshot=quokka_snapshot,
                    axis_to_slice=axis_to_slice,
                    slice_coordinate=slice_coordinate,
                )
                if isinstance(native_result, dict):
                    if not self.comps_to_plot:
                        raise ValueError(
                            f"Vector field `{field_name}` requires at least one component to plot; none provided.",
                        )
                    for comp_axis in self.comps_to_plot:
                        sarray_2d, _ = native_result[comp_axis]
                        comp_latex_label = latex_labels.LatexLabel(
                            content=
                            rf"\left[{registered_field.latex_label.content}\right]_{comp_axis.axis_index}",
                        )
                        field_slice = self._build_native_field_slice(
                            sarray_2d=sarray_2d,
                            axis_bounds=axis_bounds,
                            comp_latex_label=comp_latex_label,
                            sim_time=sim_time,
                            step_index=step_index,
                        )
                        if comp_axis not in grouped_field_slices:
                            grouped_field_slices[comp_axis] = {}
                        grouped_field_slices[comp_axis][axis_to_slice] = field_slice
                        grouped_comp_labels[comp_axis] = comp_latex_label
                else:
                    sarray_2d, _ = native_result
                    comp_latex_label = registered_field.latex_label
                    field_slice = self._build_native_field_slice(
                        sarray_2d=sarray_2d,
                        axis_bounds=axis_bounds,
                        comp_latex_label=comp_latex_label,
                        sim_time=sim_time,
                        step_index=step_index,
                    )
                    if None not in grouped_field_slices:
                        grouped_field_slices[None] = {}
                    grouped_field_slices[None][axis_to_slice] = field_slice
                    grouped_comp_labels[None] = comp_latex_label
        comp_sliced_pairs = [
            (
                comp_axis,
                SlicedComp(
                    comp_latex_label=grouped_comp_labels[comp_axis],
                    sliced_by_axis=sliced_by_axis,
                ),
            ) for comp_axis, sliced_by_axis in grouped_field_slices.items()
        ]
        return comp_sliced_pairs, sim_time

    def _save_native_sliced_comps(
        self,
        *,
        comp_sliced_pairs: list[tuple[cartesian_axes.CartesianAxis_3D | None, SlicedComp]],
        padded_step_index_string: str,
        data_dir: pathlib.Path,
        pressure_source: str | None,
    ) -> None:
        for comp_axis, sliced_comp in comp_sliced_pairs:
            for axis_to_slice, field_slice in sliced_comp.sliced_by_axis.items():
                data_file_name = self._get_data_file_name(
                    comp_axis=comp_axis,
                    axis_to_slice=axis_to_slice,
                    padded_step_index_string=padded_step_index_string,
                )
                dataclasses.replace(
                    field_slice,
                    pressure_source=pressure_source,
                ).save_to_file(file_path=data_dir / data_file_name)

    def _plot_sliced_comps(
        self,
        *,
        panel_grid: manage_figure.PanelGrid,
        sliced_comps: list[SlicedComp],
        sim_time: float,
    ) -> None:
        num_cols = len(self.axes_to_slice)
        expected_properties = self.field_args.registered_field.expected_properties
        pivot_value = expected_properties.pivot_value
        if self.apply_log10_plot:
            ## log10 of a strictly-positive field diverges around log10(1) = 0; log10 of a signed
            ## field is taken of its abs value (see above), which has no sign left to pivot around
            if expected_properties.is_strictly_positive:
                pivot_value = 0.0
            else:
                pivot_value = None
        for row_index, sliced_comp in enumerate(sliced_comps):
            for col_index, axis_to_slice in enumerate(self.axes_to_slice):
                panel = panel_grid[row_index][col_index]
                field_slice = sliced_comp.sliced_by_axis[axis_to_slice]
                self.plot_slice(
                    panel=panel,
                    sim_time=sim_time,
                    field_slice=field_slice,
                    plane_latex_label=get_slice_plane_label(axis_to_slice=axis_to_slice),
                    comp_latex_label=sliced_comp.comp_latex_label,
                    palette_config=add_color.create_continuous_palette_config(
                        pivot_value=pivot_value,
                        value_bounds=bounds_types.IncreasingBounds(
                            lower=field_slice.min_value,
                            upper=field_slice.max_value,
                        ),
                        sequential_palette_name=field_palettes.SEQUENTIAL_PALETTE_NAME,
                        diverging_palette_name=field_palettes.DIVERGING_PALETTE_NAME,
                    ),
                    show_colorbar_label=col_index == num_cols - 1,
                    hide_annotations=self.hide_annotations,
                )

    def _label_axes(
        self,
        *,
        panel_grid: manage_figure.PanelGrid,
    ) -> None:
        num_rows = len(panel_grid)
        for row_index in range(num_rows):
            for col_index, axis_to_slice in enumerate(self.axes_to_slice):
                panel = panel_grid[row_index][col_index]
                x_axis_latex_label, y_axis_latex_label = get_slice_labels(axis_to_slice=axis_to_slice)
                if (num_rows == 1) or (row_index == num_rows - 1):
                    panel.set_xlabel(x_axis_latex_label.label)
                panel.set_ylabel(y_axis_latex_label.label)

    def _get_data_file_name(
        self,
        *,
        comp_axis: cartesian_axes.CartesianAxis_3D | None,
        axis_to_slice: cartesian_axes.CartesianAxis_3D,
        padded_step_index_string: str,
    ) -> str:
        field_name = self.field_args.registered_field.name
        if comp_axis is not None:
            comp_tag = f"-comp={comp_axis.axis_label}"
        else:
            comp_tag = ""
        ## tagged by read mode so a native-slice run's cache is never silently reused as (or
        ## silently overwrites) a whole-domain run's, and vice versa
        if self.field_args.use_native_slice:
            mode_tag = "-native_slice"
        else:
            mode_tag = name_output_files.make_settings_tag(amr_level=self.field_args.amr_level)
        return (
            f"{field_name}{comp_tag}-slice={axis_to_slice.axis_label}-index={padded_step_index_string}"
            f"{mode_tag}.npz"
        )

    def _get_figure_file_name(
        self,
        *,
        padded_step_index_string: str,
    ) -> str:
        field_name = self.field_args.registered_field.name
        if self.field_args.use_native_slice:
            field_tag = f"native_slice_{field_name}"
            settings_tag = name_output_files.make_settings_tag(amr_level=None)
        else:
            field_tag = field_name
            settings_tag = name_output_files.make_settings_tag(amr_level=self.field_args.amr_level)
        if self.apply_log10_plot:
            field_tag = f"log10_{field_tag}"
        return f"{field_tag}-slice-index={padded_step_index_string}{settings_tag}.png"

    @staticmethod
    def _can_reuse_all(
        *,
        file_paths: list[pathlib.Path],
        pressure_source: str | None,
    ) -> bool:
        return (len(file_paths) > 0) and all(
            check_saved_results.can_reuse_saved_result(
                file_path=file_path,
                pressure_source=pressure_source,
            ) for file_path in file_paths
        )

    def _find_comp_axes(
        self,
        *,
        padded_step_index_string: str,
        data_dir: pathlib.Path,
        pressure_source: str | None,
    ) -> list[cartesian_axes.CartesianAxis_3D | None] | None:
        """Return the comp identities of a complete saved dataset for this snapshot, without loading
        the raw field; `[None]` for a scalar field, `self.comps_to_plot` for a vector field, or `None`
        if neither is fully present on disk.
        """
        sfield_paths = [
            data_dir / self._get_data_file_name(
                comp_axis=None,
                axis_to_slice=axis_to_slice,
                padded_step_index_string=padded_step_index_string,
            ) for axis_to_slice in self.axes_to_slice
        ]
        if self._can_reuse_all(
                file_paths=sfield_paths,
                pressure_source=pressure_source,
        ):
            return [None]
        else:
            vfield_paths = [
                data_dir / self._get_data_file_name(
                    comp_axis=comp_axis,
                    axis_to_slice=axis_to_slice,
                    padded_step_index_string=padded_step_index_string,
                ) for comp_axis in self.comps_to_plot for axis_to_slice in self.axes_to_slice
            ]
            if self._can_reuse_all(
                    file_paths=vfield_paths,
                    pressure_source=pressure_source,
            ):
                return list(self.comps_to_plot)
            else:
                return None

    def _save_field_comps(
        self,
        *,
        field_comps: list[FieldComp],
        uniform_grid_domain: domain_models.UniformGridDomain_3D,
        sim_time: float,
        step_index: find_snapshots.StepIndex,
        padded_step_index_string: str,
        data_dir: pathlib.Path,
        pressure_source: str | None,
    ) -> None:
        for field_comp in field_comps:
            for axis_to_slice in self.axes_to_slice:
                field_slice = slice_3d_farray(
                    farray_3d=field_comp.sarray_3d,
                    axis_to_slice=axis_to_slice,
                    uniform_grid_domain=uniform_grid_domain,
                    comp_latex_label=field_comp.latex_label,
                    sim_time=sim_time,
                    step_index=step_index,
                    amr_level=self.field_args.amr_level,
                )
                data_file_name = self._get_data_file_name(
                    comp_axis=field_comp.comp_axis,
                    axis_to_slice=axis_to_slice,
                    padded_step_index_string=padded_step_index_string,
                )
                dataclasses.replace(
                    field_slice,
                    pressure_source=pressure_source,
                ).save_to_file(file_path=data_dir / data_file_name)

    def _load_sliced_comps(
        self,
        *,
        comp_axes: list[cartesian_axes.CartesianAxis_3D | None],
        padded_step_index_string: str,
        data_dir: pathlib.Path,
    ) -> tuple[list[SlicedComp], float]:
        sliced_comps: list[SlicedComp] = []
        sim_time: float | None = None
        for comp_axis in comp_axes:
            sliced_by_axis: dict[cartesian_axes.CartesianAxis_3D, FieldSlice] = {}
            comp_latex_label: latex_labels.LatexLabel | None = None
            for axis_to_slice in self.axes_to_slice:
                data_file_name = self._get_data_file_name(
                    comp_axis=comp_axis,
                    axis_to_slice=axis_to_slice,
                    padded_step_index_string=padded_step_index_string,
                )
                field_slice = FieldSlice.load_from_file(file_path=data_dir / data_file_name)
                sliced_by_axis[axis_to_slice] = field_slice
                comp_latex_label = field_slice.comp_latex_label
                sim_time = field_slice.sim_time
            assert comp_latex_label is not None
            sliced_comps.append(
                SlicedComp(
                    comp_latex_label=comp_latex_label,
                    sliced_by_axis=sliced_by_axis,
                ),
            )
        assert sim_time is not None
        return sliced_comps, sim_time

    def _apply_log10_transform(
        self,
        *,
        sliced_comps: list[SlicedComp],
    ) -> list[SlicedComp]:
        """Convert every component's slices to log10-space, dropping any that are exactly zero everywhere."""
        is_strictly_positive = self.field_args.registered_field.expected_properties.is_strictly_positive
        log10_sliced_comps: list[SlicedComp] = []
        for sliced_comp in sliced_comps:
            if all(numpy.all(field_slice.sarray_2d == 0)
                   for field_slice in sliced_comp.sliced_by_axis.values()):
                continue
            log10_sliced_by_axis: dict[cartesian_axes.CartesianAxis_3D, FieldSlice] = {}
            for axis_to_slice, field_slice in sliced_comp.sliced_by_axis.items():
                if is_strictly_positive:
                    sarray_2d = field_slice.sarray_2d
                else:
                    sarray_2d = numpy.abs(field_slice.sarray_2d)
                log10_sarray_2d = guard_nonfinite_values.compute_safe_log10(sarray_2d)
                min_value, max_value = _compute_min_max(sarray_2d=log10_sarray_2d)
                log10_sliced_by_axis[axis_to_slice] = FieldSlice(
                    sarray_2d=log10_sarray_2d,
                    axis_bounds=field_slice.axis_bounds,
                    min_value=min_value,
                    max_value=max_value,
                    comp_latex_label=field_slice.comp_latex_label,
                    sim_time=field_slice.sim_time,
                    step_index=field_slice.step_index,
                    amr_level=field_slice.amr_level,
                )
            log10_comp_latex_label = latex_labels.LatexLabel(
                content=rf"\log_{{10}}({sliced_comp.comp_latex_label.content})",
            )
            log10_sliced_comps.append(
                SlicedComp(
                    comp_latex_label=log10_comp_latex_label,
                    sliced_by_axis=log10_sliced_by_axis,
                ),
            )
        return log10_sliced_comps

    def _render_figure(
        self,
        *,
        sliced_comps: list[SlicedComp],
        sim_time: float,
        step_index: find_snapshots.StepIndex,
        padded_step_index_string: str,
        figures_dir: pathlib.Path,
        verbose: bool,
    ) -> None:
        if self.apply_log10_plot:
            sliced_comps = self._apply_log10_transform(sliced_comps=sliced_comps)
            if not sliced_comps:
                manage_log.log_note(
                    f"Skipping `{self.field_args.registered_field.name}` at snapshot {step_index.value}: "
                    f"all components are exactly zero, so there is no data to safely log10.",
                )
                return
        num_rows = len(sliced_comps)
        figure, panel_grid = manage_figure.create_figure_grid(
            num_panel_rows=num_rows,
            num_panel_cols=len(self.axes_to_slice),
            panel_width_cm=8.0,
            panel_aspect_ratio=1.0,
            panel_row_gap_pt=40.0,
            panel_col_gap_pt=100.0,
        )
        self._plot_sliced_comps(
            panel_grid=panel_grid,
            sliced_comps=sliced_comps,
            sim_time=sim_time,
        )
        self._label_axes(panel_grid=panel_grid)
        figure_path = figures_dir / self._get_figure_file_name(
            padded_step_index_string=padded_step_index_string,
        )
        manage_figure.save_and_close_figure(
            figure=figure,
            figure_path=figure_path,
            verbose=verbose,
        )

    def generate_snapshot_slices(
        self,
        *,
        snapshot_dir: pathlib.Path,
        data_dir: pathlib.Path,
        figures_dir: pathlib.Path,
        index_width: int,
        verbose: bool,
    ) -> None:
        step_index = find_snapshots.get_step_index(
            snapshot_dir=snapshot_dir,
            snapshot_tag=self.snapshot_tag,
        )
        padded_step_index_string = step_index.get_padded_string(index_width=index_width)
        figure_path = figures_dir / self._get_figure_file_name(
            padded_step_index_string=padded_step_index_string,
        )
        registered_field = self.field_args.registered_field
        pressure_source = registered_field.read_pressure_source(snapshot_dir=snapshot_dir)
        figure_is_needed = self.save_figure and (
            self.overwrite or registered_field.needs_pressure or not figure_path.exists()
        )
        if self.save_data and self.overwrite:
            ## the saved data is about to be replaced, so whether it can be reused does not matter
            comp_axes = None
        else:
            comp_axes = self._find_comp_axes(
                padded_step_index_string=padded_step_index_string,
                data_dir=data_dir,
                pressure_source=pressure_source,
            )
        data_is_complete = comp_axes is not None
        data_is_needed = self.save_data and (self.overwrite or not data_is_complete)
        if data_is_needed or figure_is_needed:
            if figure_is_needed and not data_is_needed and data_is_complete:
                ## cheap path: reconstruct the figure from already-saved data, skip the raw snapshot entirely
                assert comp_axes is not None
                manage_log.log_note(
                    f"`{self.field_args.registered_field.name}` at snapshot {step_index.value}: "
                    f"building figure from saved data, skipping the raw snapshot.",
                )
                sliced_comps, sim_time = self._load_sliced_comps(
                    comp_axes=comp_axes,
                    padded_step_index_string=padded_step_index_string,
                    data_dir=data_dir,
                )
                self._render_figure(
                    sliced_comps=sliced_comps,
                    sim_time=sim_time,
                    step_index=step_index,
                    padded_step_index_string=padded_step_index_string,
                    figures_dir=figures_dir,
                    verbose=verbose,
                )
            elif self.field_args.use_native_slice:
                comp_sliced_pairs, sim_time = self._load_native_sliced_comps(
                    snapshot_dir=snapshot_dir,
                    step_index=step_index,
                )
                if data_is_needed:
                    self._save_native_sliced_comps(
                        comp_sliced_pairs=comp_sliced_pairs,
                        padded_step_index_string=padded_step_index_string,
                        data_dir=data_dir,
                        pressure_source=pressure_source,
                    )
                if figure_is_needed:
                    sliced_comps = [sliced_comp for _, sliced_comp in comp_sliced_pairs]
                    self._render_figure(
                        sliced_comps=sliced_comps,
                        sim_time=sim_time,
                        step_index=step_index,
                        padded_step_index_string=padded_step_index_string,
                        figures_dir=figures_dir,
                        verbose=verbose,
                    )
            else:
                snapshot_data = self._load_snapshot(snapshot_dir=snapshot_dir)
                field_comps = self._get_field_comps(field_3d=snapshot_data.field_3d)
                if data_is_needed:
                    self._save_field_comps(
                        field_comps=field_comps,
                        uniform_grid_domain=snapshot_data.uniform_grid_domain,
                        sim_time=snapshot_data.sim_time,
                        step_index=step_index,
                        padded_step_index_string=padded_step_index_string,
                        data_dir=data_dir,
                        pressure_source=pressure_source,
                    )
                if figure_is_needed:
                    sliced_comps = self._slice_field_comps(
                        field_comps=field_comps,
                        uniform_grid_domain=snapshot_data.uniform_grid_domain,
                        sim_time=snapshot_data.sim_time,
                        step_index=step_index,
                    )
                    self._render_figure(
                        sliced_comps=sliced_comps,
                        sim_time=snapshot_data.sim_time,
                        step_index=step_index,
                        padded_step_index_string=padded_step_index_string,
                        figures_dir=figures_dir,
                        verbose=verbose,
                    )


def generate_field_slices_in_serial(
    *,
    snapshot_tag: str,
    fields_to_plot: tuple[str, ...],
    comps_to_plot: tuple[cartesian_axes.CartesianAxis_3D, ...],
    axes_to_slice: tuple[cartesian_axes.CartesianAxis_3D, ...],
    snapshot_dirs: list[pathlib.Path],
    data_dir: pathlib.Path,
    figures_dir: pathlib.Path,
    index_width: int,
    save_data: bool,
    save_figure: bool,
    overwrite: bool = False,
    hide_annotations: bool = False,
    apply_log10_plot: bool = False,
    amr_level: int = 0,
    use_native_slice: bool = False,
) -> None:
    for field_name in fields_to_plot:
        registered_field = field_registry.REGISTERED_FIELD_LOOKUP[field_name]
        field_args = ResolvedFieldArgs(
            registered_field=registered_field,
            amr_level=amr_level,
            use_native_slice=use_native_slice,
        )
        generate_field_slices = GenerateFieldSlices(
            snapshot_tag=snapshot_tag,
            field_args=field_args,
            comps_to_plot=comps_to_plot,
            axes_to_slice=axes_to_slice,
            save_data=save_data,
            save_figure=save_figure,
            overwrite=overwrite,
            hide_annotations=hide_annotations,
            apply_log10_plot=apply_log10_plot,
        )
        for snapshot_dir in snapshot_dirs:
            generate_field_slices.generate_snapshot_slices(
                snapshot_dir=snapshot_dir,
                data_dir=data_dir,
                figures_dir=figures_dir,
                index_width=index_width,
                verbose=False,
            )


def _generate_snapshot_slices_worker(
    *user_args,
) -> None:
    """Positional-only signature required so WorkerArgs elements survive multiprocessing pickling."""
    worker_args = WorkerArgs(*user_args)
    field_args = ResolvedFieldArgs(
        registered_field=worker_args.registered_field,
        amr_level=worker_args.amr_level,
        use_native_slice=worker_args.use_native_slice,
    )
    generate_field_slices = GenerateFieldSlices(
        snapshot_tag=worker_args.snapshot_tag,
        field_args=field_args,
        comps_to_plot=worker_args.comps_to_plot,
        axes_to_slice=worker_args.axes_to_slice,
        save_data=worker_args.save_data,
        save_figure=worker_args.save_figure,
        overwrite=worker_args.overwrite,
        hide_annotations=worker_args.hide_annotations,
        apply_log10_plot=worker_args.apply_log10_plot,
    )
    generate_field_slices.generate_snapshot_slices(
        snapshot_dir=pathlib.Path(worker_args.snapshot_dir),
        data_dir=pathlib.Path(worker_args.data_dir),
        figures_dir=pathlib.Path(worker_args.figures_dir),
        index_width=int(worker_args.index_width),
        verbose=False,
    )


def generate_field_slices_in_parallel(
    *,
    snapshot_tag: str,
    fields_to_plot: tuple[str, ...],
    comps_to_plot: tuple[cartesian_axes.CartesianAxis_3D, ...],
    axes_to_slice: tuple[cartesian_axes.CartesianAxis_3D, ...],
    snapshot_dirs: list[pathlib.Path],
    data_dir: pathlib.Path,
    figures_dir: pathlib.Path,
    index_width: int,
    save_data: bool,
    save_figure: bool,
    overwrite: bool = False,
    hide_annotations: bool = False,
    apply_log10_plot: bool = False,
    amr_level: int = 0,
    use_native_slice: bool = False,
    num_workers: int | None = None,
) -> None:
    grouped_args: list[WorkerArgs] = []
    for field_name in fields_to_plot:
        registered_field = field_registry.REGISTERED_FIELD_LOOKUP[field_name]
        for snapshot_dir in snapshot_dirs:
            worker_args = WorkerArgs(
                snapshot_dir=str(snapshot_dir),
                snapshot_tag=snapshot_tag,
                registered_field=registered_field,
                comps_to_plot=comps_to_plot,
                axes_to_slice=axes_to_slice,
                data_dir=str(data_dir),
                figures_dir=str(figures_dir),
                index_width=index_width,
                save_data=save_data,
                save_figure=save_figure,
                overwrite=overwrite,
                hide_annotations=hide_annotations,
                amr_level=amr_level,
                apply_log10_plot=apply_log10_plot,
                use_native_slice=use_native_slice,
            )
            grouped_args.append(worker_args)
    parallel_dispatch.run_in_parallel(
        worker_fn=_generate_snapshot_slices_worker,
        grouped_args=grouped_args,
        num_workers=num_workers,
        timeout_seconds=120,
        show_progress=True,
        enable_plotting=True,
    )


##
## === ANIMATION
##
## `--animate` stitches already-saved figures into an MP4; unlike the rest of this module, it
## needs no snapshot source at all.
##


def resolve_figures_dir_to_animate(
    *,
    figures_dir: pathlib.Path | None,
    data_dir: pathlib.Path | None,
    input_dir: pathlib.Path | None,
) -> pathlib.Path:
    if figures_dir is not None:
        resolved_figures_dir = figures_dir
    elif data_dir is not None:
        resolved_figures_dir = data_dir
    elif input_dir is not None:
        resolved_figures_dir = input_dir
    else:
        raise ValueError(
            "`--animate` also needs `--figures-dir` (or `--data-dir`/`--input-dir`) to know where to look.",
        )
    return resolved_figures_dir


def animate_saved_figures(
    *,
    figures_dir: pathlib.Path,
    fields_to_plot: tuple[str, ...],
    apply_log10_plot: bool = False,
    amr_level: int = 0,
) -> None:
    """Stitch the saved slice figures of each field into a video, using only those made at `amr_level`."""
    settings_tag = name_output_files.make_settings_tag(amr_level=amr_level)
    figure_suffix = f"{settings_tag}.png"
    for field_name in fields_to_plot:
        if apply_log10_plot:
            field_tag = f"log10_{field_name}"
        else:
            field_tag = field_name
        figure_prefix = f"{field_tag}-slice-index="
        figure_paths = manage_io.get_matching_directory_entries(
            directory=figures_dir,
            prefix=figure_prefix,
            suffix=figure_suffix,
            include_folders=False,
        )
        if len(figure_paths) < 3:
            manage_log.log_note(
                f"Skipping animation for `{field_tag}`: "
                f"found {len(figure_paths)} frame(s), but need at least 3.",
            )
            continue
        video_path = figures_dir / f"{field_tag}-slices.mp4"
        manage_figure.animate_frames_to_video(
            frames_dir=figures_dir,
            video_path=video_path,
            pattern=f"{figure_prefix}*{figure_suffix}",
            frames_per_second=60,
            timeout_seconds=120,
        )


## } MODULE
