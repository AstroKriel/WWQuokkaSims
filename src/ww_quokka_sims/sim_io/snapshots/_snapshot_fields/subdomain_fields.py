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
from jormi.ww_validation import validate_types

## local
from .fields_protocol import FieldsProtocol
from .._snapshot_readers.uniform_resolution import slab_domain

##
## === DATA STRUCTURES
##


@dataclasses.dataclass(frozen=True)
class FlowSlabArrays:
    """
    The flow over some planes of the domain, as plain arrays, since `jormi` fields hold the whole domain.

    Scalars have shape `(num_planes, num_x1_cells, num_x2_cells)`, and vectors have a leading component axis.
    `b_varray_3d` is `None` if the snapshot did not store `vec(b)`; `p_sarray_3d` is `None` if it was not asked for.
    """

    rho_sarray_3d: numpy.ndarray
    v_varray_3d: numpy.ndarray
    b_varray_3d: numpy.ndarray | None
    p_sarray_3d: numpy.ndarray | None


##
## === HELPER FUNCTIONS
##


def _ensure_valid_piece(
    *,
    farray: numpy.ndarray,
    rho_sarray_3d: numpy.ndarray,
) -> None:
    """Raise if any stored value is NaN or infinite, or if the density is not positive."""
    if not numpy.isfinite(farray).all():
        raise ValueError("the slab must hold only finite values; got NaN or infinity in the snapshot.")
    min_density = float(numpy.min(rho_sarray_3d))
    if min_density <= 0.0:
        raise ValueError(f"density must be positive everywhere; got a minimum of {min_density}.")


##
## === LOAD CLASS
##


class _LoadFlowSlabs:
    """The flow over a slab of the domain, for calculations that split the domain over processes."""

    def load_flow_slab(
        self: FieldsProtocol,
        *,
        planes: slice,
        gamma: float | None,
        dtype: type[numpy.float64] | type[numpy.float32] = numpy.float64,
    ) -> FlowSlabArrays:
        """
        Load density, velocity, magnetic field, and pressure over some planes along the first axis.

        Only the boxes that touch the slab are read, one at a time, so memory stays close to the size of the
        slab. Reads amr_level=0 only, so a refined snapshot is seen at its base resolution. Call it inside the
        snapshot's `with` block, so that the dataset is opened once.

        Parameters
        ---
        - `planes`:
            Range of cell indices along the first axis, such as `slice(0, 64)`.

        - `gamma`:
            Adiabatic index for `p = (gamma - 1) * e_int`; `None` leaves out the pressure.

        - `dtype`:
            Precision that the slab is stored in; every quantity is derived in double precision first.
        """
        validate_types.ensure_finite_float(
            param=gamma,
            param_name="gamma",
            allow_none=True,
            require_positive=True,
        )
        num_planes_in_domain, num_rows, num_columns = self.load_3d_uniform_grid_domain().resolution
        slab_domain.ensure_planes_in_domain(
            planes=planes,
            num_planes_in_domain=num_planes_in_domain,
        )
        ## order in which the fields are stacked: density, momentum, magnetic, total energy
        axes = cartesian_axes.DEFAULT_3D_AXES_ORDER
        momentum_key_lookup = self._get_vfield_key_lookup(field_name="momentum")
        field_keys = [self._get_sfield_key(field_name="density")]
        field_keys += [momentum_key_lookup[_axis] for _axis in axes]
        sarray_shape = (planes.stop - planes.start, num_rows, num_columns)
        rho_sarray_3d = numpy.empty(sarray_shape, dtype=dtype)
        v_varray_3d = numpy.empty((3, *sarray_shape), dtype=dtype)
        b_varray_3d = None
        p_sarray_3d = None
        if self._is_vfield_keys_available(field_name="magnetic"):
            b_key_lookup = self._get_vfield_key_lookup(field_name="magnetic")
            field_keys += [b_key_lookup[_axis] for _axis in axes]
            b_varray_3d = numpy.empty((3, *sarray_shape), dtype=dtype)
        if gamma is not None:
            field_keys.append(self._get_sfield_key(field_name="total_energy"))
            p_sarray_3d = numpy.empty(sarray_shape, dtype=dtype)
        for slab_piece in self._iterate_slab_pieces(
                field_keys=tuple(field_keys),
                planes=planes,
        ):
            cell_range = slab_piece.cell_range
            rho_piece_sarray = slab_piece.farray[0]
            _ensure_valid_piece(
                farray=slab_piece.farray,
                rho_sarray_3d=rho_piece_sarray,
            )
            v_piece_varray = slab_piece.farray[1:4] / rho_piece_sarray
            rho_sarray_3d[cell_range] = rho_piece_sarray
            v_varray_3d[(slice(None), *cell_range)] = v_piece_varray
            if b_varray_3d is not None:
                b_varray_3d[(slice(None), *cell_range)] = slab_piece.farray[4:7]
            if (p_sarray_3d is not None) and (gamma is not None):
                ## e_int = e_tot - rho |v|^2 / 2 - |b|^2 / 2
                v_sq_sarray = farray_operators.compute_sum_of_varray_comps_squared(v_piece_varray)
                e_int_sarray = slab_piece.farray[-1] - 0.5 * rho_piece_sarray * v_sq_sarray
                if b_varray_3d is not None:
                    b_sq_sarray = farray_operators.compute_sum_of_varray_comps_squared(slab_piece.farray[4:7])
                    e_int_sarray -= 0.5 * b_sq_sarray
                p_sarray_3d[cell_range] = (gamma - 1.0) * e_int_sarray
        return FlowSlabArrays(
            rho_sarray_3d=rho_sarray_3d,
            v_varray_3d=v_varray_3d,
            b_varray_3d=b_varray_3d,
            p_sarray_3d=p_sarray_3d,
        )


## } MODULE
