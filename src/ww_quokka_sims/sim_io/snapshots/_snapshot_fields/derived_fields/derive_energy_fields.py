## { MODULE

##
## === DEPENDENCIES
##

## third-party
import numpy

## personal
from jormi.ww_arrays.uniform_grid.farrays_3d import farray_operators
from jormi.ww_fields import cartesian_axes
from jormi.ww_fields.uniform_grid.fields_3d import (
    decompose_fields,
    field_models,
    compute_fields,
)
from jormi.ww_validation import validate_types

## local
## direct-name import, not the usual module import: `_snapshot_fields/__init__.py`
## re-exports this file's own contents, so `from .. import fields_protocol` would need
## the package fully resolved while it is still mid-import -- a real circular dependency
from ..fields_protocol import FieldsProtocol
from ..read_fields import HelmholtzKineticEnergy
from ... import ensure_inputs, equation_of_state, field_labels
from ..._snapshot_readers import read_fields
from ..._snapshot_readers.native_resolution import native_slice, native_values

##
## === DERIVE CLASS
##


class _DeriveEnergyFields:
    """Energy fields derived from a snapshot."""

    ##
    ## --- ENERGY FIELDS
    ##

    def compute_kinetic_energy_sfield(
        self: FieldsProtocol,
        *,
        amr_level: int = 0,
        use_chunked_reader: bool = False,
    ) -> field_models.ScalarField_3D:
        """Compute kinetic energy density: `e_kin = 0.5 * rho * |v|^2`. See `_load_3d_sarray` for
        `use_chunked_reader`."""
        rho_sfield_3d = self.load_3d_density_sfield(
            amr_level=amr_level,
            use_chunked_reader=use_chunked_reader,
        )
        rho_sarray_3d = field_models.extract_3d_sarray(
            sfield_3d=rho_sfield_3d,
            param_name="<rho_sfield_3d>",
        )
        mom_vfield_3d = self.load_3d_momentum_vfield(
            amr_level=amr_level,
            use_chunked_reader=use_chunked_reader,
        )
        mom_varray_3d = field_models.extract_3d_varray(
            vfield_3d=mom_vfield_3d,
            param_name="<mom_vfield_3d>",
        )
        ensure_inputs.ensure_physical_inputs(
            farray_lookup={
                "density": rho_sarray_3d,
                "momentum": mom_varray_3d,
            },
            result_name="kinetic_energy",
            definition="0.5 * |momentum|^2 / density",
            region_name="the whole domain",
            snapshot_dir=self.snapshot_dir,
        )
        E_kin_sarray_3d = 0.5 * farray_operators.compute_sum_of_varray_comps_squared(
            mom_varray_3d,
        ) / rho_sarray_3d
        uniform_grid_domain_3d = self.load_3d_uniform_grid_domain(amr_level=amr_level)
        return field_models.ScalarField_3D.from_3d_sarray(
            sarray_3d=E_kin_sarray_3d,
            uniform_grid_domain_3d=uniform_grid_domain_3d,
            field_name="kinetic_energy",
            latex_label=field_labels.KINETIC_ENERGY.content,
            sim_time=self.sim_time,
        )

    def load_3d_kinetic_energy_amr_leaves(
        self: FieldsProtocol,
    ) -> read_fields.AMRLeaves:
        """Load kinetic energy density `e_kin = 0.5 rho |v|^2` at every leaf cell across the full
        AMR hierarchy."""
        momentum_key_lookup = self._get_vfield_key_lookup(field_name="momentum")
        density_key = self._get_sfield_key(field_name="density")
        field_keys = tuple(momentum_key_lookup[axis]
                           for axis in cartesian_axes.DEFAULT_3D_AXES_ORDER) + (density_key, )

        def derive_kinetic_energy_fn(
            raw_box_farray: numpy.ndarray,
        ) -> numpy.ndarray:
            momentum_box_varray = raw_box_farray[:3]
            density_box_farray = raw_box_farray[3]
            momentum_sq_box_farray = farray_operators.compute_sum_of_varray_comps_squared(momentum_box_varray)
            return 0.5 * momentum_sq_box_farray / density_box_farray

        def ensure_inputs_fn(
            raw_farray: numpy.ndarray,
        ) -> None:
            ensure_inputs.ensure_physical_inputs(
                farray_lookup={
                    "density": raw_farray[3],
                    "momentum": raw_farray[:3],
                },
                result_name="kinetic_energy",
                definition="0.5 * |momentum|^2 / density",
                region_name="the leaf cells of one AMR box",
                snapshot_dir=self.snapshot_dir,
            )

        return self._load_amr_leaves_of_derived_field(
            field_keys=field_keys,
            derive_fn=derive_kinetic_energy_fn,
            ensure_inputs_fn=ensure_inputs_fn,
        )

    def load_3d_kinetic_energy_native_slice(
        self: FieldsProtocol,
        *,
        axis_to_slice: cartesian_axes.CartesianAxis_3D,
        slice_coordinate: float,
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Load kinetic energy density `e_kin = 0.5 rho |v|^2`, and its per-pixel native `dx`,
        on a genuine AMR-native slice."""
        momentum_key_lookup = self._get_vfield_key_lookup(field_name="momentum")
        density_key = self._get_sfield_key(field_name="density")
        field_keys = tuple(momentum_key_lookup[axis]
                           for axis in cartesian_axes.DEFAULT_3D_AXES_ORDER) + (density_key, )

        def derive_kinetic_energy_fn(
            raw_sarray_stack: numpy.ndarray,
        ) -> numpy.ndarray:
            momentum_varray_2d = raw_sarray_stack[:3]
            density_sarray_2d = raw_sarray_stack[3]
            ## `farray_operators.compute_sum_of_varray_comps_squared` requires a 3D-domain (4D
            ## total) varray; a native slice only has 2 spatial dims, so this is done directly
            momentum_sq_sarray_2d = numpy.sum(momentum_varray_2d**2, axis=0)
            return 0.5 * momentum_sq_sarray_2d / density_sarray_2d

        def ensure_inputs_fn(
            raw_farray: numpy.ndarray,
        ) -> None:
            ensure_inputs.ensure_physical_inputs(
                farray_lookup={
                    "density": raw_farray[3],
                    "momentum": raw_farray[:3],
                },
                result_name="kinetic_energy",
                definition="0.5 * |momentum|^2 / density",
                region_name="the native slice",
                snapshot_dir=self.snapshot_dir,
            )

        return self._load_native_slice_of_derived_field(
            field_keys=field_keys,
            derive_fn=derive_kinetic_energy_fn,
            ensure_inputs_fn=ensure_inputs_fn,
            axis_to_slice=axis_to_slice,
            slice_coordinate=slice_coordinate,
        )

    def compute_magnetic_energy_sfield(
        self: FieldsProtocol,
        *,
        energy_prefactor: float = 0.5,
        amr_level: int = 0,
        use_chunked_reader: bool = False,
    ) -> field_models.ScalarField_3D:
        """Compute magnetic energy density: `e_mag = alpha * |b|^2` with `alpha=0.5` by default. See
        `_load_3d_sarray` for `use_chunked_reader`."""
        validate_types.ensure_finite_float(
            param=energy_prefactor,
            param_name="energy_prefactor",
            allow_none=False,
        )
        magnetic_vfield_3d = self.load_3d_magnetic_vfield(
            amr_level=amr_level,
            use_chunked_reader=use_chunked_reader,
        )
        return compute_fields.compute_magnetic_energy_density_sfield(
            magnetic_vfield_3d=magnetic_vfield_3d,
            energy_prefactor=energy_prefactor,
            field_name="magnetic_energy",
            latex_label=field_labels.MAGNETIC_ENERGY.content,
        )

    def load_3d_magnetic_energy_amr_leaves(
        self: FieldsProtocol,
        *,
        energy_prefactor: float = 0.5,
    ) -> read_fields.AMRLeaves:
        """Load magnetic energy density `e_mag = alpha |b|^2` at every leaf cell across the full
        AMR hierarchy."""
        validate_types.ensure_finite_float(
            param=energy_prefactor,
            param_name="energy_prefactor",
            allow_none=False,
        )
        b_key_lookup = self._get_vfield_key_lookup(field_name="magnetic")
        field_keys = tuple(b_key_lookup[axis] for axis in cartesian_axes.DEFAULT_3D_AXES_ORDER)

        def derive_magnetic_energy_fn(
            raw_box_farray: numpy.ndarray,
        ) -> numpy.ndarray:
            b_sq_box_farray = farray_operators.compute_sum_of_varray_comps_squared(raw_box_farray)
            return energy_prefactor * b_sq_box_farray

        return self._load_amr_leaves_of_derived_field(
            field_keys=field_keys,
            derive_fn=derive_magnetic_energy_fn,
        )

    def load_3d_magnetic_energy_native_slice(
        self: FieldsProtocol,
        *,
        energy_prefactor: float = 0.5,
        axis_to_slice: cartesian_axes.CartesianAxis_3D,
        slice_coordinate: float,
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Load magnetic energy density `e_mag = alpha |b|^2`, and its per-pixel native `dx`,
        on a genuine AMR-native slice."""
        validate_types.ensure_finite_float(
            param=energy_prefactor,
            param_name="energy_prefactor",
            allow_none=False,
        )
        b_key_lookup = self._get_vfield_key_lookup(field_name="magnetic")
        field_keys = tuple(b_key_lookup[axis] for axis in cartesian_axes.DEFAULT_3D_AXES_ORDER)

        def derive_magnetic_energy_fn(
            raw_sarray_stack: numpy.ndarray,
        ) -> numpy.ndarray:
            ## `farray_operators.compute_sum_of_varray_comps_squared` requires a 3D-domain (4D
            ## total) varray; a native slice only has 2 spatial dims, so this is done directly
            b_sq_sarray_2d = numpy.sum(raw_sarray_stack**2, axis=0)
            return energy_prefactor * b_sq_sarray_2d

        return self._load_native_slice_of_derived_field(
            field_keys=field_keys,
            derive_fn=derive_magnetic_energy_fn,
            axis_to_slice=axis_to_slice,
            slice_coordinate=slice_coordinate,
        )

    def compute_internal_energy_sfield(
        self: FieldsProtocol,
        *,
        magnetic_energy_sfield_3d: field_models.ScalarField_3D | None = None,
        amr_level: int = 0,
        use_chunked_reader: bool = False,
    ) -> field_models.ScalarField_3D:
        """Compute internal energy: `e_int = e_tot - e_kin - e_mag`; `e_mag = 0` if the snapshot did not store `vec(b)`.

        `magnetic_energy_sfield_3d` lets a caller that already computed `e_mag` pass it in,
        instead of paying for `|vec(b)|^2` a second time. See `_load_3d_sarray` for `use_chunked_reader`.
        """
        total_energy_sfield_3d = self.load_3d_total_energy_sfield(
            amr_level=amr_level,
            use_chunked_reader=use_chunked_reader,
        )
        E_tot_sarray = field_models.extract_3d_sarray(
            sfield_3d=total_energy_sfield_3d,
            param_name="<E_tot_sfield_3d>",
        )
        kinetic_energy_sfield_3d = self.compute_kinetic_energy_sfield(
            amr_level=amr_level,
            use_chunked_reader=use_chunked_reader,
        )
        E_kin_sarray_3d = field_models.extract_3d_sarray(
            sfield_3d=kinetic_energy_sfield_3d,
            param_name="<E_kin_sfield_3d>",
        )
        ensure_inputs.ensure_physical_inputs(
            farray_lookup={
                "total_energy": E_tot_sarray,
            },
            result_name="internal_energy",
            definition="total_energy - kinetic_energy - magnetic_energy",
            region_name="the whole domain",
            snapshot_dir=self.snapshot_dir,
        )
        E_int_sarray = E_tot_sarray - E_kin_sarray_3d
        if self._is_vfield_keys_available(field_name="magnetic"):
            if magnetic_energy_sfield_3d is None:
                resolved_magnetic_energy_sfield_3d = self.compute_magnetic_energy_sfield(
                    amr_level=amr_level,
                    use_chunked_reader=use_chunked_reader,
                )
            else:
                resolved_magnetic_energy_sfield_3d = magnetic_energy_sfield_3d
            E_mag_sarray = field_models.extract_3d_sarray(
                sfield_3d=resolved_magnetic_energy_sfield_3d,
                param_name="<E_mag_sfield_3d>",
            )
            ensure_inputs.ensure_physical_inputs(
                farray_lookup={
                    "magnetic_energy": E_mag_sarray,
                },
                result_name="internal_energy",
                definition="total_energy - kinetic_energy - magnetic_energy",
                region_name="the whole domain",
                snapshot_dir=self.snapshot_dir,
            )
            E_int_sarray -= E_mag_sarray
        uniform_grid_domain_3d = self.load_3d_uniform_grid_domain(amr_level=amr_level)
        return field_models.ScalarField_3D.from_3d_sarray(
            sarray_3d=E_int_sarray,
            uniform_grid_domain_3d=uniform_grid_domain_3d,
            field_name="internal_energy",
            latex_label=field_labels.INTERNAL_ENERGY.content,
            sim_time=self.sim_time,
        )

    def load_3d_internal_energy_amr_leaves(
        self: FieldsProtocol,
        *,
        magnetic_energy_leaves: read_fields.AMRLeaves | None = None,
    ) -> read_fields.AMRLeaves:
        """
        Load internal energy `e_int = e_tot - e_kin - e_mag` at every leaf cell across the full
        AMR hierarchy; `e_mag = 0` if the snapshot did not store `vec(b)`.

        `magnetic_energy_leaves` lets a caller that already computed `e_mag` pass it in,
        instead of paying for `|vec(b)|^2` a second time.
        """
        total_energy_leaves = self.load_3d_total_energy_amr_leaves()
        kinetic_energy_leaves = self.load_3d_kinetic_energy_amr_leaves()
        native_values.ensure_consistent_leaf_ordering(
            reference_leaves=total_energy_leaves,
            other_leaves=kinetic_energy_leaves,
        )
        ensure_inputs.ensure_physical_inputs(
            farray_lookup={
                "total_energy": total_energy_leaves.values,
            },
            result_name="internal_energy",
            definition="total_energy - kinetic_energy - magnetic_energy",
            region_name="the leaf cells",
            snapshot_dir=self.snapshot_dir,
        )
        internal_energy_values = total_energy_leaves.values - kinetic_energy_leaves.values
        if self._is_vfield_keys_available(field_name="magnetic"):
            if magnetic_energy_leaves is None:
                resolved_magnetic_energy_leaves = self.load_3d_magnetic_energy_amr_leaves()
            else:
                resolved_magnetic_energy_leaves = magnetic_energy_leaves
            native_values.ensure_consistent_leaf_ordering(
                reference_leaves=total_energy_leaves,
                other_leaves=resolved_magnetic_energy_leaves,
            )
            ensure_inputs.ensure_physical_inputs(
                farray_lookup={
                    "magnetic_energy": resolved_magnetic_energy_leaves.values,
                },
                result_name="internal_energy",
                definition="total_energy - kinetic_energy - magnetic_energy",
                region_name="the leaf cells",
                snapshot_dir=self.snapshot_dir,
            )
            internal_energy_values = internal_energy_values - resolved_magnetic_energy_leaves.values
        return read_fields.AMRLeaves(
            values=internal_energy_values,
            cell_widths=total_energy_leaves.cell_widths,
            positions=total_energy_leaves.positions,
        )

    def load_3d_internal_energy_native_slice(
        self: FieldsProtocol,
        *,
        axis_to_slice: cartesian_axes.CartesianAxis_3D,
        slice_coordinate: float,
        magnetic_energy_native_slice: tuple[numpy.ndarray, numpy.ndarray] | None = None,
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """
        Load internal energy `e_int = e_tot - e_kin - e_mag`, and its per-pixel native `dx`, on
        a genuine AMR-native slice; `e_mag = 0` if the snapshot did not store `vec(b)`.

        `magnetic_energy_native_slice` lets a caller that already computed `e_mag` pass it in,
        instead of paying for `|vec(b)|^2` a second time.
        """
        total_energy_sarray_2d, total_energy_cell_width_2d = self.load_3d_total_energy_native_slice(
            axis_to_slice=axis_to_slice,
            slice_coordinate=slice_coordinate,
        )
        kinetic_energy_sarray_2d, kinetic_energy_cell_width_2d = self.load_3d_kinetic_energy_native_slice(
            axis_to_slice=axis_to_slice,
            slice_coordinate=slice_coordinate,
        )
        native_slice.ensure_consistent_slice_geometry(
            reference_cell_width_2d=total_energy_cell_width_2d,
            other_cell_width_2d=kinetic_energy_cell_width_2d,
        )
        ensure_inputs.ensure_physical_inputs(
            farray_lookup={
                "total_energy": total_energy_sarray_2d,
            },
            result_name="internal_energy",
            definition="total_energy - kinetic_energy - magnetic_energy",
            region_name="the native slice",
            snapshot_dir=self.snapshot_dir,
        )
        internal_energy_sarray_2d = total_energy_sarray_2d - kinetic_energy_sarray_2d
        if self._is_vfield_keys_available(field_name="magnetic"):
            if magnetic_energy_native_slice is None:
                resolved_magnetic_energy_sarray_2d, resolved_magnetic_energy_cell_width_2d = self.load_3d_magnetic_energy_native_slice(
                    axis_to_slice=axis_to_slice,
                    slice_coordinate=slice_coordinate,
                )
            else:
                resolved_magnetic_energy_sarray_2d, resolved_magnetic_energy_cell_width_2d = magnetic_energy_native_slice
            native_slice.ensure_consistent_slice_geometry(
                reference_cell_width_2d=total_energy_cell_width_2d,
                other_cell_width_2d=resolved_magnetic_energy_cell_width_2d,
            )
            ensure_inputs.ensure_physical_inputs(
                farray_lookup={
                    "magnetic_energy": resolved_magnetic_energy_sarray_2d,
                },
                result_name="internal_energy",
                definition="total_energy - kinetic_energy - magnetic_energy",
                region_name="the native slice",
                snapshot_dir=self.snapshot_dir,
            )
            internal_energy_sarray_2d = internal_energy_sarray_2d - resolved_magnetic_energy_sarray_2d
        return internal_energy_sarray_2d, total_energy_cell_width_2d

    def compute_pressure_sfield(
        self: FieldsProtocol,
        *,
        given_eos: equation_of_state.EquationOfState | None = None,
        magnetic_energy_sfield_3d: field_models.ScalarField_3D | None = None,
        amr_level: int = 0,
        use_chunked_reader: bool = False,
    ) -> field_models.ScalarField_3D:
        """
        Compute thermal pressure: `p = (gamma - 1) * e_int`, or `p = rho * cs^2` for an isothermal gas.

        Uses, in order: the pressure that Quokka stored, which requires `derived_vars = "gas_pressure"` in the
        param TOML file; the equation of state that Quokka stored; `given_eos`, for older snapshots that store
        neither. Raises if none of them is there, or if `given_eos` disagrees with the stored one.

        `magnetic_energy_sfield_3d` lets a caller that already computed `e_mag` pass it in,
        instead of paying for `|vec(b)|^2` a second time. See `_load_3d_sarray` for `use_chunked_reader`.
        """
        eos = self._resolve_eos_for_pressure(given_eos=given_eos)
        if eos is None:
            return self.load_3d_sfield(
                field_key=self._get_sfield_key(field_name="gas_pressure"),
                field_name="pressure",
                latex_label=field_labels.PRESSURE.content,
                amr_level=amr_level,
                use_chunked_reader=use_chunked_reader,
            )
        elif eos.cs_isothermal is not None:
            rho_sarray_3d = field_models.extract_3d_sarray(
                sfield_3d=self.load_3d_density_sfield(
                    amr_level=amr_level,
                    use_chunked_reader=use_chunked_reader,
                ),
                param_name="<rho_sfield_3d>",
            )
            ensure_inputs.ensure_physical_inputs(
                farray_lookup={
                    "density": rho_sarray_3d,
                },
                result_name="pressure",
                definition="density * cs_isothermal^2",
                region_name="the whole domain",
                snapshot_dir=self.snapshot_dir,
            )
            p_sarray = rho_sarray_3d * eos.cs_isothermal**2
        else:
            internal_energy_sfield_3d = self.compute_internal_energy_sfield(
                magnetic_energy_sfield_3d=magnetic_energy_sfield_3d,
                amr_level=amr_level,
                use_chunked_reader=use_chunked_reader,
            )
            E_int_sarray = field_models.extract_3d_sarray(
                sfield_3d=internal_energy_sfield_3d,
                param_name="<E_int_sfield_3d>",
            )
            p_sarray = (eos.gamma - 1.0) * E_int_sarray
        uniform_grid_domain_3d = self.load_3d_uniform_grid_domain(amr_level=amr_level)
        return field_models.ScalarField_3D.from_3d_sarray(
            sarray_3d=p_sarray,
            uniform_grid_domain_3d=uniform_grid_domain_3d,
            field_name="pressure",
            latex_label=field_labels.PRESSURE.content,
            sim_time=self.sim_time,
        )

    def load_3d_pressure_amr_leaves(
        self: FieldsProtocol,
        *,
        given_eos: equation_of_state.EquationOfState | None = None,
        magnetic_energy_leaves: read_fields.AMRLeaves | None = None,
    ) -> read_fields.AMRLeaves:
        """
        Load thermal pressure at every leaf cell across the full AMR hierarchy. See `compute_pressure_sfield` for
        where it comes from, and for `given_eos`.

        `magnetic_energy_leaves` lets a caller that already computed `e_mag` pass it in,
        instead of paying for `|vec(b)|^2` a second time.
        """
        eos = self._resolve_eos_for_pressure(given_eos=given_eos)
        if eos is None:
            return self.load_amr_leaves(field_key=self._get_sfield_key(field_name="gas_pressure"))
        elif eos.cs_isothermal is not None:
            density_leaves = self.load_3d_density_amr_leaves()
            ensure_inputs.ensure_physical_inputs(
                farray_lookup={
                    "density": density_leaves.values,
                },
                result_name="pressure",
                definition="density * cs_isothermal^2",
                region_name="the leaf cells",
                snapshot_dir=self.snapshot_dir,
            )
            return read_fields.AMRLeaves(
                values=density_leaves.values * eos.cs_isothermal**2,
                cell_widths=density_leaves.cell_widths,
                positions=density_leaves.positions,
            )
        else:
            internal_energy_leaves = self.load_3d_internal_energy_amr_leaves(
                magnetic_energy_leaves=magnetic_energy_leaves,
            )
            return read_fields.AMRLeaves(
                values=(eos.gamma - 1.0) * internal_energy_leaves.values,
                cell_widths=internal_energy_leaves.cell_widths,
                positions=internal_energy_leaves.positions,
            )

    def load_3d_pressure_native_slice(
        self: FieldsProtocol,
        *,
        given_eos: equation_of_state.EquationOfState | None = None,
        axis_to_slice: cartesian_axes.CartesianAxis_3D,
        slice_coordinate: float,
        magnetic_energy_native_slice: tuple[numpy.ndarray, numpy.ndarray] | None = None,
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """
        Load thermal pressure, and its per-pixel native `dx`, on a genuine AMR-native slice. See
        `compute_pressure_sfield` for where it comes from, and for `given_eos`.

        `magnetic_energy_native_slice` lets a caller that already computed `e_mag` pass it in,
        instead of paying for `|vec(b)|^2` a second time.
        """
        eos = self._resolve_eos_for_pressure(given_eos=given_eos)
        if eos is None:
            return self.load_native_slice_sarray(
                field_key=self._get_sfield_key(field_name="gas_pressure"),
                axis_to_slice=axis_to_slice,
                slice_coordinate=slice_coordinate,
            )
        elif eos.cs_isothermal is not None:
            rho_sarray_2d, rho_cell_width_2d = self.load_3d_density_native_slice(
                axis_to_slice=axis_to_slice,
                slice_coordinate=slice_coordinate,
            )
            ensure_inputs.ensure_physical_inputs(
                farray_lookup={
                    "density": rho_sarray_2d,
                },
                result_name="pressure",
                definition="density * cs_isothermal^2",
                region_name="the native slice",
                snapshot_dir=self.snapshot_dir,
            )
            return rho_sarray_2d * eos.cs_isothermal**2, rho_cell_width_2d
        else:
            internal_energy_sarray_2d, internal_energy_cell_width_2d = self.load_3d_internal_energy_native_slice(
                axis_to_slice=axis_to_slice,
                slice_coordinate=slice_coordinate,
                magnetic_energy_native_slice=magnetic_energy_native_slice,
            )
            return (eos.gamma - 1.0) * internal_energy_sarray_2d, internal_energy_cell_width_2d

    def compute_helmholtz_kinetic_energy(
        self: FieldsProtocol,
        *,
        amr_level: int = 0,
        use_chunked_reader: bool = False,
    ) -> HelmholtzKineticEnergy:
        """
        Compute Helmholtz-decomposed kinetic energies; splits `vec(v)` into `vec(v)_div + vec(v)_sol + vec(v)_bulk`.

        `use_chunked_reader` only affects reading `vec(v)`/`rho` in (see `_load_3d_sarray`); the
        Helmholtz decomposition itself still needs the full domain array, the same as an FFT.
        """
        uniform_grid_domain_3d = self.load_3d_uniform_grid_domain(amr_level=amr_level)
        v_vfield_3d = self.compute_velocity_vfield(
            amr_level=amr_level,
            use_chunked_reader=use_chunked_reader,
        )
        rho_sfield_3d = self.load_3d_density_sfield(
            amr_level=amr_level,
            use_chunked_reader=use_chunked_reader,
        )
        rho_sarray_3d = field_models.extract_3d_sarray(
            sfield_3d=rho_sfield_3d,
            param_name="<rho_sfield_3d>",
        )
        helmholtz_vfields = decompose_fields.compute_helmholtz_decomposed_fields(vfield_3d=v_vfield_3d)
        v_div_varray = field_models.extract_3d_varray(
            vfield_3d=helmholtz_vfields.div_vfield_3d,
            param_name="<div_vfield_3d>",
        )
        v_sol_varray = field_models.extract_3d_varray(
            vfield_3d=helmholtz_vfields.sol_vfield_3d,
            param_name="<sol_vfield_3d>",
        )
        v_bulk_varray = field_models.extract_3d_varray(
            vfield_3d=helmholtz_vfields.bulk_vfield_3d,
            param_name="<bulk_vfield_3d>",
        )
        E_kin_div_sarray = 0.5 * rho_sarray_3d * farray_operators.compute_sum_of_varray_comps_squared(
            v_div_varray,
        )
        E_kin_sol_sarray = 0.5 * rho_sarray_3d * farray_operators.compute_sum_of_varray_comps_squared(
            v_sol_varray,
        )
        E_kin_bulk_sarray = 0.5 * rho_sarray_3d * farray_operators.compute_sum_of_varray_comps_squared(
            v_bulk_varray,
        )
        E_kin_div_sfield_3d = field_models.ScalarField_3D.from_3d_sarray(
            sarray_3d=E_kin_div_sarray,
            uniform_grid_domain_3d=uniform_grid_domain_3d,
            field_name="kinetic_energy_div",
            latex_label=field_labels.KINETIC_ENERGY_COMPRESSIVE.content,
            sim_time=self.sim_time,
        )
        E_kin_sol_sfield_3d = field_models.ScalarField_3D.from_3d_sarray(
            sarray_3d=E_kin_sol_sarray,
            uniform_grid_domain_3d=uniform_grid_domain_3d,
            field_name="kinetic_energy_sol",
            latex_label=field_labels.KINETIC_ENERGY_SOLENOIDAL.content,
            sim_time=self.sim_time,
        )
        E_kin_bulk_sfield_3d = field_models.ScalarField_3D.from_3d_sarray(
            sarray_3d=E_kin_bulk_sarray,
            uniform_grid_domain_3d=uniform_grid_domain_3d,
            field_name="kinetic_energy_bulk",
            latex_label=field_labels.KINETIC_ENERGY_BULK.content,
            sim_time=self.sim_time,
        )
        return HelmholtzKineticEnergy(
            E_kin_div_sfield_3d=E_kin_div_sfield_3d,
            E_kin_sol_sfield_3d=E_kin_sol_sfield_3d,
            E_kin_bulk_sfield_3d=E_kin_bulk_sfield_3d,
        )

    def compute_div_kinetic_energy_sfield(
        self: FieldsProtocol,
        *,
        amr_level: int = 0,
        use_chunked_reader: bool = False,
    ) -> field_models.ScalarField_3D:
        """Compute irrotational kinetic energy density: `e_kin,div = 0.5 rho |v_div|^2`. See
        `compute_helmholtz_kinetic_energy` for `use_chunked_reader`."""
        helmholtz_e_kin = self.compute_helmholtz_kinetic_energy(
            amr_level=amr_level,
            use_chunked_reader=use_chunked_reader,
        )
        return helmholtz_e_kin.E_kin_div_sfield_3d

    def compute_sol_kinetic_energy_sfield(
        self: FieldsProtocol,
        *,
        amr_level: int = 0,
        use_chunked_reader: bool = False,
    ) -> field_models.ScalarField_3D:
        """Compute solenoidal kinetic energy density: `e_kin,sol = 0.5 rho |v_sol|^2`. See
        `compute_helmholtz_kinetic_energy` for `use_chunked_reader`."""
        helmholtz_e_kin = self.compute_helmholtz_kinetic_energy(
            amr_level=amr_level,
            use_chunked_reader=use_chunked_reader,
        )
        return helmholtz_e_kin.E_kin_sol_sfield_3d

    def compute_bulk_kinetic_energy_sfield(
        self: FieldsProtocol,
        *,
        amr_level: int = 0,
        use_chunked_reader: bool = False,
    ) -> field_models.ScalarField_3D:
        """Compute bulk kinetic energy density: `e_kin,bulk = 0.5 rho |v_bulk|^2`. See
        `compute_helmholtz_kinetic_energy` for `use_chunked_reader`."""
        helmholtz_e_kin = self.compute_helmholtz_kinetic_energy(
            amr_level=amr_level,
            use_chunked_reader=use_chunked_reader,
        )
        return helmholtz_e_kin.E_kin_bulk_sfield_3d


## } MODULE
