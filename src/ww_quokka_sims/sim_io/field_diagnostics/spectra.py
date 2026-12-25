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
from jormi.ww_arrays import guard_nonfinite_values
from jormi.ww_fields.uniform_grid.fields_3d import compute_spectra, field_models
from jormi.ww_io import json_io, manage_io
from jormi.ww_plots import (
    add_color,
    annotate_panel,
    latex_labels,
    manage_figure,
)
from jormi.ww_types import bounds_types
from jormi.ww_validation import validate_arrays, validate_types

## local
from ww_quokka_sims.sim_io.field_diagnostics import ensure_finite_fields, field_palettes, name_output_files
from ww_quokka_sims.sim_io.snapshots import (
    field_registry,
    find_snapshots,
    load_snapshot,
)

##
## === SPECTRA DATA
##


@dataclasses.dataclass(frozen=True)
class FieldSpectrum:
    sim_time: float
    step_index: find_snapshots.StepIndex
    latex_label: latex_labels.LatexLabel
    log10_k_bin_centers: numpy.ndarray
    log10_power_spectrum: numpy.ndarray
    ## signed shell sums of Re[conj(v(k)) . (i k_hat x v(k))]; vector fields only
    helical_power_spectrum: numpy.ndarray | None = None

    def __post_init__(
        self,
    ) -> None:
        validate_arrays.ensure_array(array=self.log10_k_bin_centers)
        validate_arrays.ensure_array(array=self.log10_power_spectrum)
        validate_arrays.ensure_1d(array=self.log10_k_bin_centers)
        validate_arrays.ensure_1d(array=self.log10_power_spectrum)
        validate_arrays.ensure_same_shape(
            array_a=self.log10_k_bin_centers,
            array_b=self.log10_power_spectrum,
        )
        if self.helical_power_spectrum is not None:
            validate_arrays.ensure_array(array=self.helical_power_spectrum)
            validate_arrays.ensure_same_shape(
                array_a=self.log10_k_bin_centers,
                array_b=self.helical_power_spectrum,
            )

    def save_to_file(
        self,
        *,
        file_path: pathlib.Path,
    ) -> None:
        spectrum_dict = {
            "sim_time": self.sim_time,
            "step_index": self.step_index.value,
            "latex_label": self.latex_label.content,
            "log10_k_bin_centers": self.log10_k_bin_centers,
            "log10_power_spectrum": self.log10_power_spectrum,
        }
        if self.helical_power_spectrum is not None:
            spectrum_dict["helical_power_spectrum"] = self.helical_power_spectrum
        json_io.save_dict_to_json_file(
            file_path=file_path,
            input_dict=spectrum_dict,
            overwrite=True,
            verbose=False,
        )

    @classmethod
    def load_from_file(
        cls,
        *,
        file_path: pathlib.Path,
    ) -> "FieldSpectrum":
        data = json_io.load_json_file_as_dict(
            file_path=file_path,
            verbose=False,
        )
        validate_types.ensure_dict_has_keys(
            param=data,
            required_keys={
                "sim_time",
                "step_index",
                "latex_label",
                "log10_k_bin_centers",
                "log10_power_spectrum",
            },
            param_name="<FieldSpectrum JSON>",
        )
        helical_power_spectrum = None
        if "helical_power_spectrum" in data:
            helical_power_spectrum = numpy.asarray(data["helical_power_spectrum"])
        return cls(
            sim_time=float(data["sim_time"]),
            step_index=find_snapshots.StepIndex.from_value(step_index_value=int(data["step_index"])),
            latex_label=latex_labels.LatexLabel(content=data["latex_label"]),
            log10_k_bin_centers=numpy.asarray(data["log10_k_bin_centers"]),
            log10_power_spectrum=numpy.asarray(data["log10_power_spectrum"]),
            helical_power_spectrum=helical_power_spectrum,
        )


##
## === FIELD PROCESSING
##


@typing.final
class ComputeSpectra:

    def __init__(
        self,
        *,
        snapshot_dirs: list[pathlib.Path],
        snapshot_tag: str,
        registered_field: field_registry.RegisteredField,
        index_width: int,
        save_data: bool,
        data_dir: pathlib.Path,
        overwrite: bool = False,
        amr_level: int = 0,
        use_chunked_reader: bool = False,
    ):
        self.snapshot_dirs = snapshot_dirs
        self.snapshot_tag = snapshot_tag
        self.registered_field = registered_field
        self.index_width = index_width
        self.save_data = save_data
        self.data_dir = data_dir
        self.overwrite = overwrite
        self.amr_level = amr_level
        self.use_chunked_reader = use_chunked_reader

    def _get_data_path(
        self,
        *,
        padded_step_index_string: str,
    ) -> pathlib.Path:
        settings_tag = name_output_files.make_settings_tag(
            amr_level=self.amr_level,
            eos_tag=self.registered_field.eos_tag,
        )
        return self.data_dir / f"{self.registered_field.name}-spectrum-index={padded_step_index_string}{settings_tag}.json"

    def _compute_spectrum(
        self,
        *,
        snapshot_dir: pathlib.Path,
        step_index: find_snapshots.StepIndex,
    ) -> FieldSpectrum:
        with load_snapshot.QuokkaSnapshot(
                snapshot_dir=snapshot_dir,
                verbose=False,
        ) as quokka_snapshot:
            field_3d = self.registered_field.load(
                quokka_snapshot=quokka_snapshot,
                amr_level=self.amr_level,
                use_chunked_reader=self.use_chunked_reader,
            )
        try:
            ensure_finite_fields.ensure_finite_field(
                field_3d=field_3d,
                result_name="power spectrum",
            )
        except ValueError as error:
            raise ValueError(f"no spectrum from `{snapshot_dir}`: {error}") from error
        spectrum = compute_spectra.compute_isotropic_power_spectrum_field(field_3d)
        sim_time = field_3d.sim_time
        assert sim_time is not None
        log10_k_bin_centers = guard_nonfinite_values.compute_safe_log10(spectrum.k_bin_centers_1d)
        log10_power_spectrum = guard_nonfinite_values.compute_safe_log10(spectrum.power_spectrum_1d)
        helical_power_spectrum = None
        if isinstance(field_3d, field_models.VectorField_3D):
            helical_spectrum = compute_spectra.compute_isotropic_helical_power_spectrum_vfield(field_3d)
            helical_power_spectrum = helical_spectrum.power_spectrum_1d
        return FieldSpectrum(
            sim_time=sim_time,
            step_index=step_index,
            latex_label=latex_labels.LatexLabel(content=field_3d.latex_label),
            log10_k_bin_centers=log10_k_bin_centers,
            log10_power_spectrum=log10_power_spectrum,
            helical_power_spectrum=helical_power_spectrum,
        )

    def run(
        self,
    ) -> list[FieldSpectrum]:
        field_spectra: list[FieldSpectrum] = []
        for snapshot_dir in self.snapshot_dirs:
            step_index = find_snapshots.get_step_index(
                snapshot_dir=snapshot_dir,
                snapshot_tag=self.snapshot_tag,
            )
            padded_step_index_string = step_index.get_padded_string(index_width=self.index_width)
            data_path = self._get_data_path(padded_step_index_string=padded_step_index_string)
            field_spectrum = None
            if (not self.overwrite) and data_path.exists():
                field_spectrum = FieldSpectrum.load_from_file(file_path=data_path)
                if not numpy.any(numpy.isfinite(field_spectrum.log10_power_spectrum)):
                    ## saved before undefined values stopped the run; computing it again explains the problem
                    field_spectrum = None
            if field_spectrum is None:
                field_spectrum = self._compute_spectrum(
                    snapshot_dir=snapshot_dir,
                    step_index=step_index,
                )
                if self.save_data:
                    manage_io.create_directory(
                        directory=self.data_dir,
                        verbose=False,
                    )
                    field_spectrum.save_to_file(file_path=data_path)
            field_spectra.append(field_spectrum)
        field_spectra.sort(key=lambda _field_spectrum: _field_spectrum.sim_time)
        return field_spectra


##
## === FIGURE RENDERING
##


@typing.final
class GenerateSpectra:

    def __init__(
        self,
        *,
        snapshot_dirs: list[pathlib.Path],
        snapshot_tag: str,
        index_width: int,
        data_dir: pathlib.Path,
        figures_dir: pathlib.Path,
        registered_field: field_registry.RegisteredField,
        save_data: bool,
        save_figure: bool,
        overwrite: bool = False,
        amr_level: int = 0,
        use_chunked_reader: bool = False,
    ):
        self.snapshot_dirs = snapshot_dirs
        self.snapshot_tag = snapshot_tag
        self.index_width = index_width
        self.data_dir = data_dir
        self.figures_dir = figures_dir
        self.registered_field = registered_field
        self.save_data = save_data
        self.save_figure = save_figure
        self.overwrite = overwrite
        self.amr_level = amr_level
        self.use_chunked_reader = use_chunked_reader

    @staticmethod
    def _style_panel(
        *,
        panel: manage_figure.Panel,
        field_latex_label: latex_labels.LatexLabel,
    ) -> None:
        ylabel_latex_label = latex_labels.LatexLabel(
            content=rf"\log_{{10}}\big(\mathcal{{P}}_{{{field_latex_label.content}}}(k)\big)",
        )
        panel.set_xlabel(r"$\log_{10}(k)$")
        panel.set_ylabel(ylabel_latex_label.label)

    @staticmethod
    def _plot_snapshot(
        *,
        panel: manage_figure.Panel,
        field_spectrum: FieldSpectrum,
        color: annotate_panel.ColorType,
    ) -> None:
        panel.plot(
            field_spectrum.log10_k_bin_centers,
            field_spectrum.log10_power_spectrum,
            color=color,
        )

    @staticmethod
    def _plot_series(
        *,
        panel: manage_figure.Panel,
        field_spectra: list[FieldSpectrum],
    ) -> None:
        last_series_index = max(0, len(field_spectra) - 1)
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
        for series_index, field_spectrum in enumerate(field_spectra):
            color = palette.get_color(series_index)
            GenerateSpectra._plot_snapshot(
                panel=panel,
                field_spectrum=field_spectrum,
                color=color,
            )
        add_color.add_colorbar(
            panels=panel,
            palette=palette,
            label=r"snapshot index",
            colorbar_gap_pt=5.0,
            label_gap_pt=10.0,
        )

    def _save_snapshot_figure(
        self,
        *,
        field_spectrum: FieldSpectrum,
        figure_path: pathlib.Path,
    ) -> None:
        figure, panel = manage_figure.create_figure()
        self._plot_snapshot(
            panel=panel,
            field_spectrum=field_spectrum,
            color="black",
        )
        self._style_panel(
            panel=panel,
            field_latex_label=field_spectrum.latex_label,
        )
        manage_figure.save_and_close_figure(
            figure=figure,
            figure_path=figure_path,
            verbose=False,
        )

    def _save_summary_figure(
        self,
        *,
        field_spectra: list[FieldSpectrum],
        figures_dir: pathlib.Path,
    ) -> None:
        """Combined overlay across every snapshot processed this run; always rebuilt fresh."""
        figure, panel = manage_figure.create_figure()
        if len(field_spectra) == 1:
            self._plot_snapshot(
                panel=panel,
                field_spectrum=field_spectra[0],
                color="black",
            )
        else:
            self._plot_series(
                panel=panel,
                field_spectra=field_spectra,
            )
        self._style_panel(
            panel=panel,
            field_latex_label=field_spectra[0].latex_label,
        )
        figure_path = figures_dir / f"{self.registered_field.name}-spectra-summary.png"
        manage_figure.save_and_close_figure(
            figure=figure,
            figure_path=figure_path,
            verbose=True,
        )

    def run(
        self,
    ) -> None:
        compute_spectra_pipeline = ComputeSpectra(
            snapshot_dirs=self.snapshot_dirs,
            snapshot_tag=self.snapshot_tag,
            registered_field=self.registered_field,
            index_width=self.index_width,
            save_data=self.save_data,
            data_dir=self.data_dir,
            overwrite=self.overwrite,
            amr_level=self.amr_level,
            use_chunked_reader=self.use_chunked_reader,
        )
        field_spectra = compute_spectra_pipeline.run()
        if field_spectra and self.save_figure:
            settings_tag = name_output_files.make_settings_tag(
                amr_level=self.amr_level,
                eos_tag=self.registered_field.eos_tag,
            )
            for field_spectrum in field_spectra:
                padded_step_index_string = field_spectrum.step_index.get_padded_string(
                    index_width=self.index_width,
                )
                figure_path = self.figures_dir / f"{self.registered_field.name}-spectrum-index={padded_step_index_string}{settings_tag}.png"
                if self.overwrite or not figure_path.exists():
                    self._save_snapshot_figure(
                        field_spectrum=field_spectrum,
                        figure_path=figure_path,
                    )
            self._save_summary_figure(
                field_spectra=field_spectra,
                figures_dir=self.figures_dir,
            )


## } MODULE
