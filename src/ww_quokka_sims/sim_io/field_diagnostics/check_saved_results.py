## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import pathlib
import typing

## third-party
import numpy

## personal
from huginn import manage_log
from jormi.ww_io import json_io

##
## === CONSTANTS
##

PRESSURE_SOURCE_KEY = "pressure_source"

##
## === FUNCTIONS
##


def make_pressure_source_entry(
    *,
    pressure_source: str | None,
) -> dict[str, typing.Any]:
    """Return what a saved result records about its pressure; nothing if it does not depend on the pressure."""
    if pressure_source is None:
        return {}
    else:
        return {PRESSURE_SOURCE_KEY: pressure_source}


def _load_pressure_source(
    *,
    file_path: pathlib.Path,
) -> str | None:
    """Return the pressure source that a saved result (`.json` or `.npz`) records, or `None` if it records none."""
    if file_path.suffix == ".npz":
        with numpy.load(file_path) as npz:
            if PRESSURE_SOURCE_KEY in npz:
                return str(npz[PRESSURE_SOURCE_KEY])
            else:
                return None
    else:
        saved_dict = json_io.load_json_file_as_dict(
            file_path=file_path,
            verbose=False,
        )
        return saved_dict.get(PRESSURE_SOURCE_KEY)


def can_reuse_saved_result(
    *,
    file_path: pathlib.Path,
    pressure_source: str | None,
) -> bool:
    """
    Return `True` iff the result was saved, and rests on the same pressure that the snapshot gives now.

    `pressure_source` comes from `RegisteredField.read_pressure_source`. It changes when the equation of state in
    the snapshot's metadata is corrected, and results saved before then must be computed again.
    """
    if not file_path.exists():
        return False
    elif pressure_source is None:
        return True
    else:
        saved_pressure_source = _load_pressure_source(file_path=file_path)
        if saved_pressure_source == pressure_source:
            return True
        else:
            if saved_pressure_source is None:
                saved_text = "does not say what its pressure was computed from"
            else:
                saved_text = f"used `{saved_pressure_source}`"
            manage_log.log_outcome(
                f"computing `{file_path.name}` again: the snapshot gives the pressure from `{pressure_source}`, but"
                f" the saved copy {saved_text}.",
                status=manage_log.OutcomeStatus.WARNING,
            )
            return False


## } MODULE
