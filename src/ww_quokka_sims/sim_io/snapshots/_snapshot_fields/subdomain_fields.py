## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import dataclasses

## third-party
import numpy

## personal
from jormi.ww_arrays.uniform_grid.farrays_3d import farray_operators
from jormi.ww_fields import cartesian_axes
from jormi.ww_fields.uniform_grid.fields_3d import (
    domain_models,
    field_models,
)
from jormi.ww_validation import validate_types

## local
from .fields_protocol import FieldsProtocol
from .. import ensure_inputs, equation_of_state, field_labels

##
## === DATA STRUCTURES
##


@dataclasses.dataclass(frozen=True)
class SubdomainFields:
    """
    The flow over one subdomain of a snapshot.

    `magnetic_vfield_3d` is `None` if the snapshot did not store `vec(b)`; `pressure_sfield_3d` is `None` if it was
    not asked for.
    """

    density_sfield_3d: field_models.ScalarField_3D
    velocity_vfield_3d: field_models.VectorField_3D
    magnetic_vfield_3d: field_models.VectorField_3D | None
    pressure_sfield_3d: field_models.ScalarField_3D | None


##
## === HELPER FUNCTIONS
##


def _ensure_subdomain_of_snapshot(
    *,
    subdomain_3d: domain_models.Subdomain_3D,
    snapshot_domain_3d: domain_models.UniformGridDomain_3D,
) -> None:
    """Raise if the subdomain is cut out of another grid; periodicity is ignored, since yt cannot read it reliably."""
    validate_types.ensure_type(
        param=subdomain_3d,
        param_name="subdomain_3d",
        valid_types=domain_models.Subdomain_3D,
    )
    full_domain_3d = subdomain_3d.full_domain
    has_same_resolution = full_domain_3d.resolution == snapshot_domain_3d.resolution
    has_same_bounds = full_domain_3d.domain_bounds == snapshot_domain_3d.domain_bounds
    if not (has_same_resolution and has_same_bounds):
        raise ValueError(
            "`subdomain_3d` must be cut out of the snapshot's own domain, from `load_3d_uniform_grid_domain()`;"
            f" got {full_domain_3d} instead of {snapshot_domain_3d}.",
        )


##
## === LOAD CLASS
##


class _LoadSubdomainFields:
    """The flow over part of the domain, for calculations that split it over processes or need only a region."""

    def load_subdomain_fields(
        self: FieldsProtocol,
        *,
        subdomain_3d: domain_models.Subdomain_3D,
        include_pressure: bool = True,
        given_eos: equation_of_state.EquationOfState | None = None,
        dtype: type[numpy.float64] | type[numpy.float32] = numpy.float64,
    ) -> SubdomainFields:
        """
        Load density, velocity, magnetic field, and pressure over part of the domain.

        Only the boxes that touch the subdomain are read, one at a time, so memory stays close to the size of the
        fields. Reads amr_level=0 only, so a refined snapshot is seen at its base resolution. Call it inside the
        snapshot's `with` block, so that the dataset is opened once.

        Parameters
        ---
        - `subdomain_3d`:
            Which cells to load, cut out of the domain that `load_3d_uniform_grid_domain` returns.

        - `include_pressure`:
            Whether to load the pressure as well.

        - `given_eos`:
            Equation of state for snapshots that do not store one; see `compute_pressure_sfield`.

        - `dtype`:
            Precision that the fields are stored in; every quantity is derived in double precision first.
        """
        validate_types.ensure_bool(
            param=include_pressure,
            param_name="include_pressure",
        )
        _ensure_subdomain_of_snapshot(
            subdomain_3d=subdomain_3d,
            snapshot_domain_3d=self.load_3d_uniform_grid_domain(),
        )
        ## order in which the fields are stacked: density, momentum, magnetic, then what the pressure needs
        axes = cartesian_axes.DEFAULT_3D_AXES_ORDER
        momentum_key_lookup = self._get_vfield_key_lookup(field_name="momentum")
        field_keys = [self._get_sfield_key(field_name="density")]
        field_keys += [momentum_key_lookup[_axis] for _axis in axes]
        sarray_shape = subdomain_3d.resolution
        rho_sarray_3d = numpy.empty(sarray_shape, dtype=dtype)
        v_varray_3d = numpy.empty((3, *sarray_shape), dtype=dtype)
        b_varray_3d = None
        p_sarray_3d = None
        if self._is_vfield_keys_available(field_name="magnetic"):
            b_key_lookup = self._get_vfield_key_lookup(field_name="magnetic")
            field_keys += [b_key_lookup[_axis] for _axis in axes]
            b_varray_3d = numpy.empty((3, *sarray_shape), dtype=dtype)
        eos = None
        if include_pressure:
            eos = self._resolve_eos_for_pressure(given_eos=given_eos)
            if eos is None:
                field_keys.append(self._get_sfield_key(field_name="gas_pressure"))
            elif not eos.is_isothermal:
                field_keys.append(self._get_sfield_key(field_name="total_energy"))
            p_sarray_3d = numpy.empty(sarray_shape, dtype=dtype)
        for piece in self._iterate_subdomain_pieces(
                field_keys=tuple(field_keys),
                subdomain_3d=subdomain_3d,
        ):
            rho_piece_sarray = piece.farray[0]
            ensure_inputs.ensure_physical_inputs(
                farray_lookup={
                    "density": rho_piece_sarray,
                    "momentum": piece.farray[1:4],
                },
                result_name="velocity",
                definition="momentum / density",
                region_name="one piece of the subdomain",
                snapshot_dir=self.snapshot_dir,
            )
            if b_varray_3d is not None:
                ensure_inputs.ensure_physical_inputs(
                    farray_lookup={
                        "density": rho_piece_sarray,
                        "magnetic": piece.farray[4:7],
                    },
                    result_name="magnetic",
                    definition="the stored value",
                    region_name="one piece of the subdomain",
                    snapshot_dir=self.snapshot_dir,
                )
            v_piece_varray = piece.farray[1:4] / rho_piece_sarray
            rho_sarray_3d[piece.cell_range] = rho_piece_sarray
            v_varray_3d[(slice(None), *piece.cell_range)] = v_piece_varray
            if b_varray_3d is not None:
                b_varray_3d[(slice(None), *piece.cell_range)] = piece.farray[4:7]
            if p_sarray_3d is not None:
                if eos is None:
                    p_piece_sarray = piece.farray[-1]
                elif eos.cs_isothermal is not None:
                    p_piece_sarray = rho_piece_sarray * eos.cs_isothermal**2
                else:
                    ensure_inputs.ensure_physical_inputs(
                        farray_lookup={"total_energy": piece.farray[-1]},
                        result_name="pressure",
                        definition="(gamma - 1) * (total_energy - kinetic_energy - magnetic_energy)",
                        region_name="one piece of the subdomain",
                        snapshot_dir=self.snapshot_dir,
                    )
                    ## e_int = e_tot - rho |v|^2 / 2 - |b|^2 / 2
                    v_sq_sarray = farray_operators.compute_sum_of_varray_comps_squared(v_piece_varray)
                    e_int_sarray = piece.farray[-1] - 0.5 * rho_piece_sarray * v_sq_sarray
                    if b_varray_3d is not None:
                        b_sq_sarray = farray_operators.compute_sum_of_varray_comps_squared(piece.farray[4:7])
                        e_int_sarray -= 0.5 * b_sq_sarray
                    p_piece_sarray = (eos.gamma - 1.0) * e_int_sarray
                p_sarray_3d[piece.cell_range] = p_piece_sarray
        magnetic_vfield_3d = None
        pressure_sfield_3d = None
        if b_varray_3d is not None:
            magnetic_vfield_3d = field_models.VectorField_3D.from_3d_varray(
                varray_3d=b_varray_3d,
                uniform_grid_domain_3d=subdomain_3d,
                field_name="magnetic",
                latex_label=field_labels.MAGNETIC.content,
                sim_time=self.sim_time,
            )
        if p_sarray_3d is not None:
            pressure_sfield_3d = field_models.ScalarField_3D.from_3d_sarray(
                sarray_3d=p_sarray_3d,
                uniform_grid_domain_3d=subdomain_3d,
                field_name="pressure",
                latex_label=field_labels.PRESSURE.content,
                sim_time=self.sim_time,
            )
        return SubdomainFields(
            density_sfield_3d=field_models.ScalarField_3D.from_3d_sarray(
                sarray_3d=rho_sarray_3d,
                uniform_grid_domain_3d=subdomain_3d,
                field_name="density",
                latex_label=field_labels.DENSITY.content,
                sim_time=self.sim_time,
            ),
            velocity_vfield_3d=field_models.VectorField_3D.from_3d_varray(
                varray_3d=v_varray_3d,
                uniform_grid_domain_3d=subdomain_3d,
                field_name="velocity",
                latex_label=field_labels.VELOCITY.content,
                sim_time=self.sim_time,
            ),
            magnetic_vfield_3d=magnetic_vfield_3d,
            pressure_sfield_3d=pressure_sfield_3d,
        )


## } MODULE
