## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import pathlib

from collections import abc as collections_abc

## third-party
import numpy

## personal
from heimdall import layer_errors
from huginn import manage_log

##
## === CONSTANTS
##

## a gas always has some mass, but its pressure can vanish
_POSITIVE_QUANTITIES = ("density", )
_NONNEGATIVE_QUANTITIES = ("density", "pressure")

##
## === HELPER FUNCTIONS
##


def _describe_bad_cells(
    *,
    quantity_name: str,
    description: str,
    bad_cell_mask: numpy.ndarray,
) -> list[str]:
    """Return one entry that says how many cells are bad and where the first one is; empty if none are."""
    num_bad_cells = int(numpy.count_nonzero(bad_cell_mask))
    if num_bad_cells == 0:
        return []
    else:
        first_index = tuple(int(_index) for _index in numpy.argwhere(bad_cell_mask)[0])
        return [
            f"`{quantity_name}` is {description} in {num_bad_cells} cell(s), first at index {first_index}",
        ]


def _ensure_possible_values(
    farray_lookup: collections_abc.Mapping[str, numpy.ndarray],
) -> None:
    """Raise if any value is NaN or infinite, or if density or pressure is impossible; the error lists every problem."""
    problems: list[str] = []
    num_cell_axes = min(_farray.ndim for _farray in farray_lookup.values())
    for quantity_name, farray in farray_lookup.items():
        mask_lookup = {
            "NaN": numpy.isnan(farray),
            "infinite": numpy.isinf(farray),
        }
        if quantity_name in _POSITIVE_QUANTITIES:
            mask_lookup["zero"] = farray == 0.0
        if quantity_name in _NONNEGATIVE_QUANTITIES:
            mask_lookup["negative"] = numpy.isfinite(farray) & (farray < 0.0)
        for description, bad_value_mask in mask_lookup.items():
            if bad_value_mask.ndim > num_cell_axes:
                ## a vector quantity: a cell is bad if any of its components is
                bad_cell_mask = numpy.asarray(bad_value_mask.any(axis=0))
            else:
                bad_cell_mask = bad_value_mask
            problems += _describe_bad_cells(
                quantity_name=quantity_name,
                description=description,
                bad_cell_mask=bad_cell_mask,
            )
    if len(problems) > 0:
        raise ValueError("; ".join(problems) + ".")


##
## === PUBLIC FUNCTIONS
##


def ensure_physical_inputs(
    *,
    farray_lookup: collections_abc.Mapping[str, numpy.ndarray],
    result_name: str,
    definition: str,
    region_name: str,
    snapshot_dir: pathlib.Path,
) -> None:
    """
    Raise if `result_name` cannot be computed, because the stored values it is built on are impossible.

    Parameters
    ---
    - `farray_lookup`:
        The values that the result depends on, keyed by quantity, with any components
        first; `density` must also be positive, and `pressure`
        not negative.

    - `definition`:
        How the result follows from those quantities, e.g. `momentum / density`; it explains the error.

    - `region_name`:
        Which part of the snapshot the arrays hold; the index in the error counts from its first cell.
    """
    try:
        _ensure_possible_values(farray_lookup)
    except ValueError as error:
        raise ValueError(
            layer_errors.add_context(
                context=(
                    f"cannot compute `{result_name}` for {snapshot_dir}, in {region_name}; it is `{definition}`,"
                    " so it has no physical value where its inputs are impossible. Check whether the simulation or the"
                    " reading of the snapshot produced these values; earlier snapshots may be unaffected."
                ),
                caused_by=error,
            ),
        ) from error


def compute_ratio(
    *,
    numerator_farray: numpy.ndarray,
    denominator_farray: numpy.ndarray,
    result_name: str,
    denominator_name: str,
    zero_is_expected_if: str,
    region_name: str,
    snapshot_dir: pathlib.Path,
) -> numpy.ndarray:
    """
    Divide by a quantity that can physically be zero: the ratio is infinite there, and a warning says in how many cells.

    Raises where both are zero, since that ratio has no value. `zero_is_expected_if` completes the warning, which
    cannot tell a physical zero from a cell that was never filled.
    """
    denominator_is_zero = denominator_farray == 0.0
    undefined_cells = _describe_bad_cells(
        quantity_name=result_name,
        description="zero divided by zero",
        bad_cell_mask=denominator_is_zero & (numerator_farray == 0.0),
    )
    if len(undefined_cells) > 0:
        raise ValueError(
            f"cannot compute `{result_name}` for {snapshot_dir}: in {region_name}, {undefined_cells[0]}."
            " It has no value there. Exclude those cells, or check whether they were ever filled.",
        )
    num_infinite_cells = int(numpy.count_nonzero(denominator_is_zero))
    if num_infinite_cells > 0:
        manage_log.log_outcome(
            f"{denominator_name} is exactly zero in {num_infinite_cells} cell(s) of {region_name} of {snapshot_dir},"
            f" so `{result_name}` is infinite there. This is expected if {zero_is_expected_if}."
            " Otherwise, check the run.",
            status=manage_log.OutcomeStatus.WARNING,
        )
    with numpy.errstate(divide="ignore"):
        return numerator_farray / denominator_farray


## } MODULE
