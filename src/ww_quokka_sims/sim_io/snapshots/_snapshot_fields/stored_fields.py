## { MODULE

##
## === DEPENDENCIES
##

## third-party
import numpy

## personal
from huginn import manage_log
from jormi.ww_fields import cartesian_axes
from jormi.ww_fields.uniform_grid.fields_3d import field_models

## local
## direct-name import, not the usual module import: `_snapshot_fields/__init__.py`
## re-exports this file's own contents, so `from . import fields_protocol` would need
## the package fully resolved while it is still mid-import -- a real circular dependency
from .fields_protocol import FieldsProtocol
from .. import field_labels
from .._snapshot_readers import read_fields

##
## === LOAD CLASS
##


class _LoadStoredFields:
    """Fields read directly from the snapshot (not computed from other fields)."""

    ##
    ## --- STORED FIELDS
    ##

    def _field_cache_key(
        self: FieldsProtocol,
        *,
        field_name: str,
        amr_level: int,
        use_chunked_reader: bool = False,
    ) -> str:
        """Build the `_field_cache` key for `field_name` at `amr_level`."""
        if use_chunked_reader:
            reader_label = "chunked"
        else:
            reader_label = "whole_domain"
        return f"{field_name}:level-{amr_level}:reader-{reader_label}"

    def load_3d_density_sfield(
        self: FieldsProtocol,
        *,
        amr_level: int = 0,
        use_chunked_reader: bool = False,
    ) -> field_models.ScalarField_3D:
        """Load gas density: `rho`. See `_load_3d_sarray` for `use_chunked_reader`."""
        cache_key = self._field_cache_key(
            field_name="density",
            amr_level=amr_level,
            use_chunked_reader=use_chunked_reader,
        )
        cached_field = self._field_cache.get_cached_field(cache_key=cache_key)
        if isinstance(cached_field, field_models.ScalarField_3D):
            return cached_field
        else:
            density_key = self._get_sfield_key(field_name="density")
            rho_sfield_3d = self.load_3d_sfield(
                field_key=density_key,
                field_name="density",
                latex_label=field_labels.DENSITY.content,
                amr_level=amr_level,
                use_chunked_reader=use_chunked_reader,
            )
            self._field_cache.cache_field(
                cache_key=cache_key,
                field_data=rho_sfield_3d,
            )
            return rho_sfield_3d

    def load_3d_density_amr_leaves(
        self: FieldsProtocol,
    ) -> read_fields.AMRLeaves:
        """Load density at every leaf cell across the full AMR hierarchy."""
        density_key = self._get_sfield_key(field_name="density")
        return self.load_amr_leaves(field_key=density_key)

    def load_3d_density_native_slice(
        self: FieldsProtocol,
        *,
        axis_to_slice: cartesian_axes.CartesianAxis_3D,
        slice_coordinate: float,
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Load density, and its per-pixel native `dx`, on a genuine AMR-native slice."""
        density_key = self._get_sfield_key(field_name="density")
        return self.load_native_slice_sarray(
            field_key=density_key,
            axis_to_slice=axis_to_slice,
            slice_coordinate=slice_coordinate,
        )

    def load_3d_momentum_vfield(
        self: FieldsProtocol,
        *,
        amr_level: int = 0,
        use_chunked_reader: bool = False,
    ) -> field_models.VectorField_3D:
        """Load momentum field: `vec(m) = rho vec(v)`. See `_load_3d_sarray` for `use_chunked_reader`."""
        cache_key = self._field_cache_key(
            field_name="momentum",
            amr_level=amr_level,
            use_chunked_reader=use_chunked_reader,
        )
        cached_field = self._field_cache.get_cached_field(cache_key=cache_key)
        if isinstance(cached_field, field_models.VectorField_3D):
            return cached_field
        else:
            momentum_key_lookup = self._get_vfield_key_lookup(field_name="momentum")
            mom_vfield_3d = self.load_3d_vfield(
                vfield_key_lookup=momentum_key_lookup,
                field_name="momentum",
                latex_label=r"\rho \,\vec{v}",
                amr_level=amr_level,
                use_chunked_reader=use_chunked_reader,
            )
            self._field_cache.cache_field(
                cache_key=cache_key,
                field_data=mom_vfield_3d,
            )
            return mom_vfield_3d

    def load_3d_magnetic_vfield(
        self: FieldsProtocol,
        *,
        amr_level: int = 0,
        use_chunked_reader: bool = False,
    ) -> field_models.VectorField_3D:
        """Load magnetic field: `vec(b)`. See `_load_3d_sarray` for `use_chunked_reader`."""
        cache_key = self._field_cache_key(
            field_name="magnetic",
            amr_level=amr_level,
            use_chunked_reader=use_chunked_reader,
        )
        cached_field = self._field_cache.get_cached_field(cache_key=cache_key)
        if isinstance(cached_field, field_models.VectorField_3D):
            return cached_field
        else:
            b_key_lookup = self._get_vfield_key_lookup(field_name="magnetic")
            b_vfield_3d = self.load_3d_vfield(
                vfield_key_lookup=b_key_lookup,
                field_name="magnetic",
                latex_label=field_labels.MAGNETIC.content,
                amr_level=amr_level,
                use_chunked_reader=use_chunked_reader,
            )
            self._field_cache.cache_field(
                cache_key=cache_key,
                field_data=b_vfield_3d,
            )
            return b_vfield_3d

    def load_3d_total_energy_sfield(
        self: FieldsProtocol,
        *,
        amr_level: int = 0,
        use_chunked_reader: bool = False,
    ) -> field_models.ScalarField_3D:
        """Load total energy: `e_tot = e_int + e_kin + e_mag` (code units). See `_load_3d_sarray`
        for `use_chunked_reader`."""
        cache_key = self._field_cache_key(
            field_name="total_energy",
            amr_level=amr_level,
            use_chunked_reader=use_chunked_reader,
        )
        cached_field = self._field_cache.get_cached_field(cache_key=cache_key)
        if isinstance(cached_field, field_models.ScalarField_3D):
            return cached_field
        else:
            E_tot_key = self._get_sfield_key(field_name="total_energy")
            E_tot_sfield_3d = self.load_3d_sfield(
                field_key=E_tot_key,
                field_name="total_energy",
                latex_label=field_labels.TOTAL_ENERGY.content,
                amr_level=amr_level,
                use_chunked_reader=use_chunked_reader,
            )
            self._field_cache.cache_field(
                cache_key=cache_key,
                field_data=E_tot_sfield_3d,
            )
            return E_tot_sfield_3d

    def load_3d_total_energy_amr_leaves(
        self: FieldsProtocol,
    ) -> read_fields.AMRLeaves:
        """Load total energy at every leaf cell across the full AMR hierarchy."""
        total_energy_key = self._get_sfield_key(field_name="total_energy")
        return self.load_amr_leaves(field_key=total_energy_key)

    def load_3d_total_energy_native_slice(
        self: FieldsProtocol,
        *,
        axis_to_slice: cartesian_axes.CartesianAxis_3D,
        slice_coordinate: float,
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Load total energy, and its per-pixel native `dx`, on a genuine AMR-native slice."""
        total_energy_key = self._get_sfield_key(field_name="total_energy")
        return self.load_native_slice_sarray(
            field_key=total_energy_key,
            axis_to_slice=axis_to_slice,
            slice_coordinate=slice_coordinate,
        )

    def load_3d_magnetic_divergence_sfield(
        self: FieldsProtocol,
        *,
        amr_level: int = 0,
        use_chunked_reader: bool = False,
    ) -> field_models.ScalarField_3D:
        """
        Load magnetic field divergence: div(b).

        Quokka's native value, computed on its div-preserving staggered mesh, is used when available.
        Otherwise, a fallback estimate using a different stencil is calculated. The native value
        requires `derived_vars = "magnetic_divergence"` in the param TOML file. See
        `_load_3d_sarray`/`compute_div_b_sfield` for `use_chunked_reader` in each case.
        """
        cache_key = self._field_cache_key(
            field_name="magnetic_divergence",
            amr_level=amr_level,
            use_chunked_reader=use_chunked_reader,
        )
        cached_field = self._field_cache.get_cached_field(cache_key=cache_key)
        if isinstance(cached_field, field_models.ScalarField_3D):
            return cached_field
        else:
            div_b_key = self._resolve_sfield_key(field_name="magnetic_divergence")
            if self.is_field_key_available(field_key=div_b_key):
                div_b_sfield_3d = self.load_3d_sfield(
                    field_key=div_b_key,
                    field_name="magnetic_divergence",
                    latex_label=field_labels.MAGNETIC_DIVERGENCE.content,
                    amr_level=amr_level,
                    use_chunked_reader=use_chunked_reader,
                )
            else:
                manage_log.log_outcome(
                    f"native `magnetic_divergence` field was not found in {self.snapshot_dir}; falling back "
                    "to an estimated field instead. Set derived_vars = \"magnetic_divergence\" in the "
                    "param TOML file to get the more accurate, solver-native value instead.",
                    status=manage_log.OutcomeStatus.WARNING,
                )
                div_b_sfield_3d = self.compute_div_b_sfield(
                    amr_level=amr_level,
                    use_chunked_reader=use_chunked_reader,
                )
            self._field_cache.cache_field(
                cache_key=cache_key,
                field_data=div_b_sfield_3d,
            )
            return div_b_sfield_3d

    def load_3d_magnetic_divergence_amr_leaves(
        self: FieldsProtocol,
    ) -> read_fields.AMRLeaves:
        """
        Load Quokka's native div(b) at every leaf cell across the full AMR hierarchy.

        Unlike `load_3d_magnetic_divergence_sfield`, there is no derived-field fallback:
        this requires `derived_vars = "magnetic_divergence"` in the param TOML file, since
        a leaf-cell finite-difference fallback is not implemented.
        """
        div_b_key = self._get_sfield_key(field_name="magnetic_divergence")
        return self.load_amr_leaves(field_key=div_b_key)

    def load_3d_magnetic_divergence_dimensionless_amr_leaves(
        self: FieldsProtocol,
    ) -> read_fields.AMRLeaves:
        """
        Load `dx * |div(b)|` at every leaf cell across the full AMR hierarchy.

        Removes the resolution-dependence a bare `|div(b)|` would have: since div(b) is only
        preserved to roundoff (not a fixed truncation order), its roundoff scales as
        `~epsilon * |b| / dx`, so multiplying by each leaf cell's own native `dx` cancels
        that level dependence, making the result comparable across native resolutions.
        """
        div_b_leaves = self.load_3d_magnetic_divergence_amr_leaves()
        cell_width = div_b_leaves.get_isotropic_cell_width()
        return read_fields.AMRLeaves(
            values=cell_width * numpy.abs(div_b_leaves.values),
            cell_widths=div_b_leaves.cell_widths,
            positions=div_b_leaves.positions,
        )

    def load_3d_magnetic_amr_leaves_by_axis(
        self: FieldsProtocol,
    ) -> dict[cartesian_axes.CartesianAxis_3D, read_fields.AMRLeaves]:
        """Load `b_x`, `b_y`, `b_z` at every leaf cell across the full AMR hierarchy, keyed by axis."""
        b_key_lookup = self._get_vfield_key_lookup(field_name="magnetic")
        return {axis: self.load_amr_leaves(field_key=key) for axis, key in b_key_lookup.items()}

    def load_3d_magnetic_divergence_native_slice(
        self: FieldsProtocol,
        *,
        axis_to_slice: cartesian_axes.CartesianAxis_3D,
        slice_coordinate: float,
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Load Quokka's native div(b), and its per-pixel native `dx`, on a genuine AMR-native slice."""
        div_b_key = self._get_sfield_key(field_name="magnetic_divergence")
        return self.load_native_slice_sarray(
            field_key=div_b_key,
            axis_to_slice=axis_to_slice,
            slice_coordinate=slice_coordinate,
        )

    def load_3d_magnetic_divergence_dimensionless_native_slice(
        self: FieldsProtocol,
        *,
        axis_to_slice: cartesian_axes.CartesianAxis_3D,
        slice_coordinate: float,
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Load `dx * |div(b)|`, and its per-pixel native `dx`, on a genuine AMR-native slice.
        See `load_3d_magnetic_divergence_dimensionless_amr_leaves` for the normalisation."""
        div_b_sarray_2d, cell_width_2d = self.load_3d_magnetic_divergence_native_slice(
            axis_to_slice=axis_to_slice,
            slice_coordinate=slice_coordinate,
        )
        return cell_width_2d * numpy.abs(div_b_sarray_2d), cell_width_2d

    def load_3d_magnetic_native_slice_by_axis(
        self: FieldsProtocol,
        *,
        axis_to_slice: cartesian_axes.CartesianAxis_3D,
        slice_coordinate: float,
    ) -> dict[cartesian_axes.CartesianAxis_3D, tuple[numpy.ndarray, numpy.ndarray]]:
        """Load `b_x`, `b_y`, `b_z`, each with its per-pixel native `dx`, on a genuine AMR-native slice."""
        b_key_lookup = self._get_vfield_key_lookup(field_name="magnetic")
        return {
            axis:
            self.load_native_slice_sarray(
                field_key=key,
                axis_to_slice=axis_to_slice,
                slice_coordinate=slice_coordinate,
            )
            for axis, key in b_key_lookup.items()
        }

    def load_3d_current_density_vfield(
        self: FieldsProtocol,
        *,
        amr_level: int = 0,
        use_chunked_reader: bool = False,
    ) -> field_models.VectorField_3D:
        """
        Load current density: curl(b).

        Quokka's native value, computed on its staggered mesh, is used when available. Otherwise,
        a fallback estimate using a different stencil is calculated. The native value requires
        `derived_vars = ["x-CurrentDensity", "y-CurrentDensity", "z-CurrentDensity"]` in the param
        TOML file. See `_load_3d_sarray`/`compute_current_density_vfield` for `use_chunked_reader`
        in each case.
        """
        cache_key = self._field_cache_key(
            field_name="current_density",
            amr_level=amr_level,
            use_chunked_reader=use_chunked_reader,
        )
        cached_field = self._field_cache.get_cached_field(cache_key=cache_key)
        if isinstance(cached_field, field_models.VectorField_3D):
            return cached_field
        else:
            if self._is_vfield_keys_available(field_name="current_density"):
                j_key_lookup = self._get_vfield_key_lookup(field_name="current_density")
                j_vfield_3d = self.load_3d_vfield(
                    vfield_key_lookup=j_key_lookup,
                    field_name="current_density",
                    latex_label=field_labels.CURRENT_DENSITY.content,
                    amr_level=amr_level,
                    use_chunked_reader=use_chunked_reader,
                )
            else:
                manage_log.log_outcome(
                    f"native `current_density` field was not found in {self.snapshot_dir}; falling back "
                    "to an estimated field instead. Set derived_vars = [\"x-CurrentDensity\", "
                    "\"y-CurrentDensity\", \"z-CurrentDensity\"] in the param TOML file to get the more "
                    "accurate, solver-native value instead.",
                    status=manage_log.OutcomeStatus.WARNING,
                )
                j_vfield_3d = self.compute_current_density_vfield(
                    grad_order=2,
                    amr_level=amr_level,
                    use_chunked_reader=use_chunked_reader,
                )
            self._field_cache.cache_field(
                cache_key=cache_key,
                field_data=j_vfield_3d,
            )
            return j_vfield_3d

    def load_3d_current_density_amr_leaves_by_axis(
        self: FieldsProtocol,
    ) -> dict[cartesian_axes.CartesianAxis_3D, read_fields.AMRLeaves]:
        """
        Load Quokka's native `j_x`, `j_y`, `j_z` at every leaf cell across the full AMR hierarchy, keyed by axis.

        Unlike `load_3d_current_density_vfield`, there is no fallback: this requires the
        `x-/y-/z-CurrentDensity` entries in `derived_vars`.
        """
        j_key_lookup = self._get_vfield_key_lookup(field_name="current_density")
        return {_axis: self.load_amr_leaves(field_key=_key) for _axis, _key in j_key_lookup.items()}

    def load_3d_current_density_native_slice_by_axis(
        self: FieldsProtocol,
        *,
        axis_to_slice: cartesian_axes.CartesianAxis_3D,
        slice_coordinate: float,
    ) -> dict[cartesian_axes.CartesianAxis_3D, tuple[numpy.ndarray, numpy.ndarray]]:
        """Load Quokka's native `j_x`, `j_y`, `j_z`, each with its per-pixel native `dx`, on a genuine AMR-native slice."""
        j_key_lookup = self._get_vfield_key_lookup(field_name="current_density")
        return {
            _axis:
            self.load_native_slice_sarray(
                field_key=_key,
                axis_to_slice=axis_to_slice,
                slice_coordinate=slice_coordinate,
            )
            for _axis, _key in j_key_lookup.items()
        }


## } MODULE
