## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
import typing

from collections import abc as collections_abc

## third-party
import numpy

## personal
from jormi.ww_fields.uniform_grid.fields_3d import domain_models

## local
from . import level0_boxes
from .. import read_fields

##
## === DATA STRUCTURES
##


@dataclasses.dataclass(frozen=True)
class SubdomainPiece:
    """
    The part of one amr_level=0 box that lies inside a subdomain, alongside where its cells belong in the subdomain.

    `farray` stacks the requested fields along axis 0, in double precision.
    """

    farray: numpy.ndarray
    cell_range: tuple[slice, slice, slice]


##
## === HELPER FUNCTIONS
##


def _find_overlap(
    *,
    box_range: tuple[slice, slice, slice],
    subdomain_range: tuple[slice, slice, slice],
) -> tuple[slice, slice, slice] | None:
    """Find the cells of the full domain that both ranges hold; `None` if there are none."""
    overlap_0, overlap_1, overlap_2 = (
        slice(
            max(_box_slice.start, _subdomain_slice.start),
            min(_box_slice.stop, _subdomain_slice.stop),
        ) for _box_slice, _subdomain_slice in zip(box_range, subdomain_range, strict=True)
    )
    overlap = (overlap_0, overlap_1, overlap_2)
    if any(_slice.start >= _slice.stop for _slice in overlap):
        return None
    return overlap


def _shift_range(
    *,
    cell_range: tuple[slice, slice, slice],
    origin_range: tuple[slice, slice, slice],
) -> tuple[slice, slice, slice]:
    """Count the cells of `cell_range` from the first cell of `origin_range`, instead of that of the full domain."""
    shifted_0, shifted_1, shifted_2 = (
        slice(
            _slice.start - _origin_slice.start,
            _slice.stop - _origin_slice.start,
        ) for _slice, _origin_slice in zip(cell_range, origin_range, strict=True)
    )
    return (shifted_0, shifted_1, shifted_2)


##
## === PUBLIC FUNCTIONS
##


def iterate_subdomain_pieces(
    *,
    yt_dataset: typing.Any,
    field_keys: tuple[read_fields.FieldKey, ...],
    subdomain_3d: domain_models.Subdomain_3D,
) -> collections_abc.Iterator[SubdomainPiece]:
    """
    Yield the part of each amr_level=0 box that lies inside `subdomain_3d`.

    Boxes outside the subdomain are never read. A box that crosses its edge is read whole and then cut, so
    subdomains much thinner than a box read the same data several times. Only one box is held at a time.
    """
    num_cells_covered = 0
    for level0_box in level0_boxes.iterate_amr_level_0_boxes(yt_dataset=yt_dataset):
        overlap = _find_overlap(
            box_range=level0_box.cell_range,
            subdomain_range=subdomain_3d.cell_range,
        )
        if overlap is None:
            continue
        ## one read for all the fields, instead of opening the file once for each
        level0_box.box.get_data(list(field_keys))
        range_in_box = _shift_range(
            cell_range=overlap,
            origin_range=level0_box.cell_range,
        )
        farray = numpy.stack(
            [
                numpy.asarray(level0_box.box[_field_key][range_in_box], dtype=numpy.float64)
                for _field_key in field_keys
            ],
            axis=0,
        )
        ## yt keeps every field that it reads on the box, which would add up to the whole subdomain
        level0_box.box.clear_data()
        num_cells_covered += farray[0].size
        yield SubdomainPiece(
            farray=farray,
            cell_range=_shift_range(
                cell_range=overlap,
                origin_range=subdomain_3d.cell_range,
            ),
        )
    if num_cells_covered != subdomain_3d.num_cells:
        raise ValueError(
            f"the amr_level=0 boxes hold {num_cells_covered} of the {subdomain_3d.num_cells} cells in the subdomain;"
            " they do not fully tile the domain.",
        )


## } MODULE
