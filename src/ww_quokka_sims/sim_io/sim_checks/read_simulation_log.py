## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
import pathlib
import re

##
## === CONSTANTS
##

_NUMBER = r"[-+]?(?:\d+\.?\d*(?:e[-+]?\d+)?|nan|inf)"

_START_PREFIX = "Initializing AMReX ("
_IGNORED_SETTINGS_HEADING = "Unused ParmParse Variables:"

_FINALIZED_PATTERN = re.compile(r"^AMReX \(.*\) finalized$")
_STEP_PATTERN = re.compile(rf"^Coarse STEP (\d+) at t = ({_NUMBER}) ")
_END_PATTERN = re.compile(rf"^Simulation ended at t = ({_NUMBER})(?: \(({_NUMBER})%\))?$")
_ERROR_PATTERN = re.compile(r"::\d+::(.+) !!!$")
_IGNORED_SETTING_PATTERN = re.compile(r"^\s*\[TOP\]::(.+?)\(nvals = \d+\)")

##
## === DATA TYPES
##


@dataclasses.dataclass(frozen=True)
class SimulationLog:
    """
    What Quokka printed the last time that it was started.

    Fields
    ---
    - `last_step_index`, `last_step_time`:
        The last step that was started, and the simulation time it started from; `None` if there was none.

    - `end_time`:
        The simulation time at which the time loop ended; `None` if the log does not say that it did.

    - `end_percent`:
        `end_time` as a percentage of `stop_time`, as Quokka printed it.

    - `error_messages`:
        Each distinct message that Quokka stopped with, once, however many processes printed it.

    - `ignored_settings`:
        The settings that were given, but never read; `None` if unknown, since they are only printed on a clean exit.
    """

    last_step_index: int | None
    last_step_time: float | None
    end_time: float | None
    end_percent: float | None
    error_messages: tuple[str, ...]
    ignored_settings: tuple[str, ...] | None

    @property
    def reached_stop_time(
        self,
    ) -> bool:
        return (self.end_percent is not None) and (self.end_percent >= 100.0)


##
## === HELPERS
##


def _read_last_start(
    log_path: pathlib.Path,
) -> list[str]:
    """Return the lines since Quokka was last started; a log can hold several starts, if each was appended to it."""
    log_lines: list[str] | None = None
    with log_path.open(
        encoding="utf-8",
        errors="replace",
    ) as log_file:
        for line in log_file:
            if line.startswith(_START_PREFIX):
                log_lines = []
            if log_lines is not None:
                log_lines.append(line.rstrip())
    if log_lines is None:
        raise ValueError(
            f"no Quokka output found in {log_path}: no line starts with `{_START_PREFIX}`."
            " Either this is not the log of a simulation, or the job ended before Quokka started.",
        )
    return log_lines


def _extract_error_messages(
    log_lines: list[str],
) -> tuple[str, ...]:
    error_matches = [_ERROR_PATTERN.search(_line) for _line in log_lines]
    ## a dictionary keeps the first of each message, in order
    return tuple(dict.fromkeys(_match.group(1) for _match in error_matches if _match is not None))


def _extract_ignored_settings(
    log_lines: list[str],
) -> tuple[str, ...] | None:
    exited_cleanly = any(_FINALIZED_PATTERN.match(_line) is not None for _line in log_lines)
    if _IGNORED_SETTINGS_HEADING in log_lines:
        first_index = log_lines.index(_IGNORED_SETTINGS_HEADING) + 1
        setting_matches = [_IGNORED_SETTING_PATTERN.match(_line) for _line in log_lines[first_index:]]
        ## a setting that was given twice is listed twice
        return tuple(dict.fromkeys(_match.group(1) for _match in setting_matches if _match is not None))
    elif exited_cleanly:
        return ()
    else:
        return None


##
## === FUNCTIONS
##


def read_simulation_log(
    log_path: pathlib.Path,
) -> SimulationLog:
    """Read how the last start in a Quokka log went; raises if the log holds no output of Quokka."""
    log_lines = _read_last_start(log_path)
    last_step_index = None
    last_step_time = None
    end_time = None
    end_percent = None
    for line in log_lines:
        step_match = _STEP_PATTERN.match(line)
        end_match = _END_PATTERN.match(line)
        if step_match is not None:
            last_step_index = int(step_match.group(1))
            last_step_time = float(step_match.group(2))
        elif end_match is not None:
            end_time = float(end_match.group(1))
            if end_match.group(2) is not None:
                end_percent = float(end_match.group(2))
    return SimulationLog(
        last_step_index=last_step_index,
        last_step_time=last_step_time,
        end_time=end_time,
        end_percent=end_percent,
        error_messages=_extract_error_messages(log_lines),
        ignored_settings=_extract_ignored_settings(log_lines),
    )


## } MODULE
