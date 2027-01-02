## { SCRIPT

##
## === DEPENDENCIES
##

## stdlib
import argparse
import pathlib
import sys

## personal
from huginn import manage_log

## local
from ww_quokka_sims.sim_io.sim_checks import check_simulation, read_simulation_log

##
## === REPORT
##


def report_progress(
    simulation_log: read_simulation_log.SimulationLog,
) -> None:
    """Say how far the simulation got, and what stopped it."""
    if simulation_log.end_time is not None:
        if simulation_log.end_percent is None:
            progress = f"t = {simulation_log.end_time:g}"
        else:
            progress = f"t = {simulation_log.end_time:g}, {simulation_log.end_percent:g}% of the stop time"
    elif simulation_log.last_step_index is not None:
        progress = f"step {simulation_log.last_step_index}, t = {simulation_log.last_step_time:g}"
    else:
        progress = "before the first step"
    if simulation_log.error_messages != ():
        manage_log.log_outcome(f"stopped with an error: {progress}", status=manage_log.OutcomeStatus.FAILURE)
        for error_message in simulation_log.error_messages:
            manage_log.log_note(f"{error_message}")
    elif simulation_log.reached_stop_time:
        manage_log.log_outcome(
            f"reached the stop time: t = {simulation_log.end_time:g}",
            status=manage_log.OutcomeStatus.SUCCESS,
        )
    elif simulation_log.end_time is not None:
        manage_log.log_outcome(
            f"ended before the stop time: {progress}",
            status=manage_log.OutcomeStatus.WARNING,
        )
    else:
        manage_log.log_outcome(
            f"no end in the log, so still running or killed: {progress}",
            status=manage_log.OutcomeStatus.WARNING,
        )


def report_snapshots(
    simulation_check: check_simulation.SimulationCheck,
) -> None:
    num_incomplete = len(simulation_check.problem_lookup)
    if simulation_check.num_snapshots == 0:
        manage_log.log_note("no snapshots")
    elif num_incomplete == 0:
        manage_log.log_outcome(
            f"complete snapshots: all {simulation_check.num_snapshots}",
            status=manage_log.OutcomeStatus.SUCCESS,
        )
    else:
        manage_log.log_outcome(
            f"incomplete snapshots: {num_incomplete} of {simulation_check.num_snapshots}",
            status=manage_log.OutcomeStatus.FAILURE,
        )
        for snapshot_name, problems in simulation_check.problem_lookup.items():
            for problem in problems:
                manage_log.log_note(f"{snapshot_name}: {problem}")


def report_ignored_settings(
    simulation_log: read_simulation_log.SimulationLog,
) -> None:
    if simulation_log.ignored_settings is None:
        manage_log.log_outcome(
            "ignored settings: unknown; Quokka only lists them when a simulation ends cleanly",
            status=manage_log.OutcomeStatus.WARNING,
        )
    elif simulation_log.ignored_settings == ():
        manage_log.log_outcome("ignored settings: none", status=manage_log.OutcomeStatus.SUCCESS)
    else:
        manage_log.log_outcome(
            f"ignored settings: {len(simulation_log.ignored_settings)}",
            status=manage_log.OutcomeStatus.FAILURE,
        )
        for setting_name in simulation_log.ignored_settings:
            manage_log.log_note(f"{setting_name}")


##
## === PROGRAM MAIN
##


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Check how far a simulation got, which snapshots are incomplete, and which settings Quokka ignored."
            " Exits with 1 unless the simulation reached its stop time with nothing incomplete or ignored."
        ),
    )
    parser.add_argument(
        "--input-dir",
        type=pathlib.Path,
        required=True,
        help="Folder that holds the snapshots.",
    )
    parser.add_argument(
        "--log-path",
        type=pathlib.Path,
        required=True,
        help="File with what Quokka printed. If it holds several starts, the last one is read.",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default="plt",
        help="Snapshot prefix tag; default: `plt`.",
    )
    user_args = parser.parse_args()
    simulation_check = check_simulation.check_simulation(
        input_dir=user_args.input_dir,
        log_path=user_args.log_path,
        snapshot_tag=user_args.tag,
    )
    report_progress(simulation_check.simulation_log)
    report_snapshots(simulation_check)
    report_ignored_settings(simulation_check.simulation_log)
    if not simulation_check.passed:
        sys.exit(1)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
