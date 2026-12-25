## { MODULE

##
## === DEPENDENCIES
##

## third-party
import numpy

## personal
from jormi.ww_fields.uniform_grid.fields_3d import field_models

##
## === FUNCTIONS
##


def ensure_finite_field(
    *,
    field_3d: field_models.AnyField_3D,
    result_name: str,
) -> None:
    """Raise if any value is NaN or infinite; for results that combine every cell, where one bad cell spoils them all."""
    farray = field_3d.fdata.farray
    num_undefined = int(numpy.count_nonzero(~numpy.isfinite(farray)))
    if num_undefined > 0:
        raise ValueError(
            f"cannot compute the {result_name} of `{field_3d.field_name}`: {num_undefined} of {farray.size} values"
            " are NaN or infinite, so the result would not be meaningful. Find out why they are there, or choose"
            " which cells to leave out in your own script.",
        )


## } MODULE
