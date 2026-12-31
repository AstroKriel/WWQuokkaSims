## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import itertools
import pathlib

## third-party
import numpy

##
## === HELPER FUNCTIONS
##


def _format_box(
    *,
    first_cell: tuple[int, int, int],
    num_cells: int,
) -> str:
    """Format the index range of a cubic box as AMReX writes it."""
    lower = ",".join(str(_index) for _index in first_cell)
    upper = ",".join(str(_index + num_cells - 1) for _index in first_cell)
    return f"(({lower}) ({upper}) (0,0,0))"


##
## === PUBLIC FUNCTIONS
##


def write_plotfile(
    *,
    snapshot_dir: pathlib.Path,
    sarray_lookup: dict[str, numpy.ndarray],
    num_box_cells: int,
    metadata_text: str = "{}",
) -> None:
    """Write a unigrid Quokka plotfile on the unit cube, with the domain cut into cubic boxes."""
    num_cells = next(iter(sarray_lookup.values())).shape[0]
    first_indices = range(0, num_cells, num_box_cells)
    first_cells = list(
        itertools.product(
            first_indices,
            first_indices,
            first_indices,
        ),
    )
    level_dir = snapshot_dir / "Level_0"
    level_dir.mkdir(parents=True)
    real_format = "((8, (64 11 52 0 1 12 0 1023)),(8, (8 7 6 5 4 3 2 1)))"
    boxes = [_format_box(
        first_cell=_first_cell,
        num_cells=num_box_cells,
    ) for _first_cell in first_cells]
    offsets: list[int] = []
    with (level_dir / "Cell_D_00000").open("wb") as data_file:
        for first_cell, box in zip(first_cells, boxes, strict=True):
            offsets.append(data_file.tell())
            data_file.write(f"FAB {real_format}{box} {len(sarray_lookup)}\n".encode())
            cell_range = tuple(slice(_index, _index + num_box_cells) for _index in first_cell)
            for sarray in sarray_lookup.values():
                data_file.write(sarray[cell_range].astype("<f8").tobytes(order="F"))
    cell_width = 1.0 / num_cells
    zeros_line = ",".join(["0.0"] * len(sarray_lookup)) + ","
    cell_header_lines = [
        "1",
        "1",
        str(len(sarray_lookup)),
        "0",
        f"({len(boxes)} 0",
        *boxes,
        ")",
        str(len(boxes)),
        *[f"FabOnDisk: Cell_D_00000 {_offset}" for _offset in offsets],
        "",
        *[f"{len(boxes)},{len(sarray_lookup)}", *[zeros_line] * len(boxes), ""] * 2,
    ]
    (level_dir / "Cell_H").write_text("\n".join(cell_header_lines) + "\n")
    domain_box = _format_box(
        first_cell=(0, 0, 0),
        num_cells=num_cells,
    )
    header_lines = [
        "HyperCLaw-V1.1",
        str(len(sarray_lookup)),
        *sarray_lookup,
        "3",
        "0.5",
        "0",
        "0.0 0.0 0.0",
        "1.0 1.0 1.0",
        "",
        domain_box,
        "0",
        f"{cell_width!r} {cell_width!r} {cell_width!r}",
        "0",
        "0",
        f"0 {len(boxes)} 0.5",
        "0",
    ]
    for first_cell in first_cells:
        for index in first_cell:
            header_lines.append(f"{index * cell_width!r} {(index + num_box_cells) * cell_width!r}")
    header_lines.append("Level_0/Cell")
    (snapshot_dir / "Header").write_text("\n".join(header_lines) + "\n")
    (snapshot_dir / "metadata.yaml").write_text(f"{metadata_text}\n")


## } MODULE
