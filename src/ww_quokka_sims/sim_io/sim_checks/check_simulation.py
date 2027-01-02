## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
import pathlib
import types

from collections.abc import Mapping

## local
from ww_quokka_sims.sim_io.sim_checks import check_snapshot_files, read_simulation_log
from ww_quokka_sims.sim_io.snapshots import find_snapshots

##
## === DATA TYPES
##


@dataclasses.dataclass(frozen=True)
class SimulationCheck:
    """
    How a simulation went, from its log and its snapshots.

    Fields
    ---
    - `problem_lookup`:
        For each incomplete snapshot, by folder name, what is missing or cut off.
    """

    simulation_log: read_simulation_log.SimulationLog
    num_snapshots: int
    problem_lookup: Mapping[str, tuple[str, ...]]

    def __post_init__(
        self,
    ) -> None:
        object.__setattr__(self, "problem_lookup", types.MappingProxyType(dict(self.problem_lookup)))

    @property
    def passed(
        self,
    ) -> bool:
        """`True` iff the simulation reached its stop time, every snapshot is complete, and no setting was ignored."""
        return (
            self.simulation_log.reached_stop_time and (self.simulation_log.error_messages == ())
            and (self.simulation_log.ignored_settings == ()) and (len(self.problem_lookup) == 0)
        )


##
## === FUNCTIONS
##


def check_simulation(
    *,
    input_dir: pathlib.Path,
    log_path: pathlib.Path,
    snapshot_tag: str = "plt",
) -> SimulationCheck:
    """
    Check how far a simulation got, which of its snapshots are incomplete, and which settings Quokka ignored.

    `input_dir` holds the snapshots. A snapshot that Quokka is still writing counts as incomplete.
    """
    simulation_log = read_simulation_log.read_simulation_log(log_path)
    snapshot_dirs = find_snapshots.resolve_snapshot_dirs(
        input_dir=input_dir,
        snapshot_tag=snapshot_tag,
    )
    problem_lookup: dict[str, tuple[str, ...]] = {}
    for snapshot_dir in snapshot_dirs:
        problems = check_snapshot_files.find_snapshot_problems(snapshot_dir)
        if problems != ():
            problem_lookup[snapshot_dir.name] = problems
    return SimulationCheck(
        simulation_log=simulation_log,
        num_snapshots=len(snapshot_dirs),
        problem_lookup=problem_lookup,
    )


## } MODULE
