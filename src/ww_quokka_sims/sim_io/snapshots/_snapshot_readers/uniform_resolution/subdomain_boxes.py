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

## local
from . import level0_boxes
from .. import read_fields

##
## === DATA STRUCTURES
##


@dataclasses.dataclass(frozen=True)
class SlabPiece:
    """
    The part of one amr_level=0 box that lies inside a slab, alongside where its cells belong in the slab.

    `farray` stacks the requested fields along axis 0, in double precision.
    """

    farray: numpy.ndarray
    cell_range: tuple[slice, slice, slice]


##
## === PUBLIC FUNCTIONS
##


def ensure_planes_in_domain(
    *,
    planes: slice,
    num_planes_in_domain: int,
) -> None:
    """Raise unless `planes` is a non-empty range of cells, without a step, along the first axis of the domain."""
    if (planes.start is None) or (planes.stop is None) or (planes.step not in (None, 1)):
        raise ValueError(f"`planes` must have a start and a stop, and no step; got {planes}.")
    if not (0 <= planes.start < planes.stop <= num_planes_in_domain):
        raise ValueError(
            f"`planes` must be a non-empty range within the {num_planes_in_domain} planes of the domain;"
            f" got {planes}.",
        )


def iterate_slab_pieces(
    *,
    yt_dataset: typing.Any,
    field_keys: tuple[read_fields.FieldKey, ...],
    planes: slice,
) -> collections_abc.Iterator[SlabPiece]:
    """
    Yield the part of each amr_level=0 box that lies inside `planes`, along the first axis of the domain.

    Boxes outside the slab are never read. A box that crosses the edge of the slab is read whole and then cut,
    so slabs much thinner than a box read the same data several times. Only one box is held at a time.
    """
    num_cells_covered = 0
    for level0_box in level0_boxes.iterate_amr_level_0_boxes(yt_dataset=yt_dataset):
        box_planes, box_rows, box_columns = level0_box.cell_range
        first_plane = max(box_planes.start, planes.start)
        last_plane = min(box_planes.stop, planes.stop)
        if first_plane >= last_plane:
            continue
        ## one read for all the fields, instead of opening the file once for each
        level0_box.box.get_data(list(field_keys))
        planes_in_box = slice(first_plane - box_planes.start, last_plane - box_planes.start)
        farray = numpy.stack(
            [
                numpy.asarray(level0_box.box[_field_key][planes_in_box], dtype=numpy.float64)
                for _field_key in field_keys
            ],
            axis=0,
        )
        ## yt keeps every field that it reads on the box, which would add up to the whole slab
        level0_box.box.clear_data()
        num_cells_covered += farray[0].size
        yield SlabPiece(
            farray=farray,
            cell_range=(
                slice(first_plane - planes.start, last_plane - planes.start),
                box_rows,
                box_columns,
            ),
        )
    _, num_rows, num_columns = (int(_num_cells) for _num_cells in yt_dataset.domain_dimensions)
    num_cells_expected = (planes.stop - planes.start) * num_rows * num_columns
    if num_cells_covered != num_cells_expected:
        raise ValueError(
            f"the amr_level=0 boxes hold {num_cells_covered} of the {num_cells_expected} cells in the slab;"
            " they do not fully tile the domain.",
        )


## } MODULE
