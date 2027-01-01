## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import math
import pathlib
import re

##
## === CONSTANTS
##

_LEVEL_PATTERN = re.compile(r"^(Level_\d+)/(\w+)$")
_DATA_FILE_PATTERN = re.compile(r"^FabOnDisk: (\S+) (\d+)$")
_NUM_BOXES_PATTERN = re.compile(r"^\((\d+) \d+$")

## eg. `FAB ((8, (64 11 52 0 1 12 0 1023)),(8, (8 7 6 5 4 3 2 1)))((0,0,0) (31,31,31) (0,0,0)) 8`
_BOX_HEADER_PATTERN = re.compile(
    rb"^FAB \(\(\d+, \((\d+) [^)]*\)\),\(\d+, \([^)]*\)\)\)"
    rb"\(\(([-\d,]+)\) \(([-\d,]+)\) \([\d,]+\)\) (\d+)\n$",
)

##
## === HELPERS
##


def _compute_num_box_bytes(
    *,
    box_header: bytes,
    data_path: pathlib.Path,
) -> int:
    """Return how many bytes of values follow the header of a box."""
    header_match = _BOX_HEADER_PATTERN.match(box_header)
    if header_match is None:
        raise ValueError(f"cannot read the header of a box in {data_path}; got {box_header!r}.")
    num_bits, lower_text, upper_text, num_comps = header_match.groups()
    lower_indices = [int(_index) for _index in lower_text.split(b",")]
    upper_indices = [int(_index) for _index in upper_text.split(b",")]
    num_cells = math.prod(
        _upper - _lower + 1 for _lower, _upper in zip(lower_indices, upper_indices, strict=True)
    )
    return num_cells * int(num_comps) * int(num_bits) // 8


def _check_data_file_is_whole(
    *,
    data_path: pathlib.Path,
    last_offset: int,
) -> bool:
    """Return `True` iff the file is long enough to hold its last box, which starts at `last_offset`."""
    num_file_bytes = data_path.stat().st_size
    with data_path.open("rb") as data_file:
        data_file.seek(last_offset)
        box_header = data_file.readline(1000)
        first_value_offset = data_file.tell()
    ## a file that ends before the box, or inside its header, has no complete header line there
    if not box_header.endswith(b"\n"):
        return False
    num_box_bytes = _compute_num_box_bytes(
        box_header=box_header,
        data_path=data_path,
    )
    return num_file_bytes >= first_value_offset + num_box_bytes


def _find_level_problems(
    *,
    level_dir: pathlib.Path,
    data_name: str,
) -> list[str]:
    """Compare the data files of one level with the list of boxes that Quokka wrote beside them."""
    list_path = level_dir / f"{data_name}_H"
    if not list_path.is_file():
        return [f"`{level_dir.name}/{list_path.name}` is missing"]
    list_lines = list_path.read_text().splitlines()
    num_boxes_matches = [_NUM_BOXES_PATTERN.match(_line) for _line in list_lines]
    num_boxes = next((int(_match.group(1)) for _match in num_boxes_matches if _match is not None), None)
    data_matches = [_DATA_FILE_PATTERN.match(_line) for _line in list_lines]
    box_locations = [(_match.group(1), int(_match.group(2))) for _match in data_matches if _match is not None]
    if (num_boxes is None) or (len(box_locations) != num_boxes):
        return [f"`{level_dir.name}/{list_path.name}` is cut off"]
    last_offset_lookup: dict[str, int] = {}
    for file_name, offset in box_locations:
        last_offset_lookup[file_name] = max(offset, last_offset_lookup.get(file_name, 0))
    problems: list[str] = []
    for file_name, last_offset in sorted(last_offset_lookup.items()):
        data_path = level_dir / file_name
        if not data_path.is_file():
            problems.append(f"`{level_dir.name}/{file_name}` is missing")
            continue
        data_file_is_whole = _check_data_file_is_whole(
            data_path=data_path,
            last_offset=last_offset,
        )
        if not data_file_is_whole:
            problems.append(f"`{level_dir.name}/{file_name}` is cut off")
    return problems


def _find_plotfile_problems(
    plotfile_dir: pathlib.Path,
) -> list[str]:
    """Check one set of fields: its `Header`, then the data of each level that the `Header` lists."""
    header_path = plotfile_dir / "Header"
    if not header_path.is_file():
        return ["`Header` is missing"]
    header_lines = header_path.read_text().splitlines()
    level_matches = [_LEVEL_PATTERN.match(_line) for _line in header_lines]
    level_names = [(_match.group(1), _match.group(2)) for _match in level_matches if _match is not None]
    ## the header ends with the last level, so anything else there means that it was not written to its end
    header_is_whole = (len(level_matches) > 0) and (level_matches[-1] is not None)
    if not header_is_whole:
        return ["`Header` is cut off"]
    problems: list[str] = []
    for level_name, data_name in level_names:
        problems.extend(
            _find_level_problems(
                level_dir=plotfile_dir / level_name,
                data_name=data_name,
            ),
        )
    return problems


##
## === FUNCTIONS
##


def find_snapshot_problems(
    snapshot_dir: pathlib.Path,
) -> tuple[str, ...]:
    """
    Return what is missing or cut off in the fields of a snapshot; empty if they were written to the end.

    Only the sizes of the data files are checked, so this is quick, but does not show that the values are right.
    Particles are not checked.
    """
    problems = _find_plotfile_problems(snapshot_dir)
    for face_fields_dir in sorted(snapshot_dir.glob("fc_vars/*/")):
        face_fields_name = face_fields_dir.relative_to(snapshot_dir)
        problems.extend(
            f"{face_fields_name}: {_problem}" for _problem in _find_plotfile_problems(face_fields_dir)
        )
    metadata_path = snapshot_dir / "metadata.yaml"
    if not metadata_path.is_file():
        problems.append("`metadata.yaml` is missing; Quokka writes it once all fields are saved")
    return tuple(problems)


## } MODULE
