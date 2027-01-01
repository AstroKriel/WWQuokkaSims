## { SCRIPT

##
## === DEPENDENCIES
##

## stdlib
import argparse
import dataclasses
import enum
import inspect
import pathlib
import types
import typing

from collections import abc as collections_abc

## local
from ww_quokka_sims.sim_setup import problem_setups
from ww_quokka_sims.sim_setup._sim_params import scheme_lookup

##
## === CONSTANTS
##

NUM_AXES = 3
SCHEME_KEY_SUFFIX = "_key"
SCHEME_LOOKUP: dict[str, type[enum.Enum]] = {
    "compute_scheme_key": scheme_lookup.EMFComputeScheme,
    "averaging_scheme_key": scheme_lookup.EMFAveragingScheme,
    "reconstruction_order_key": scheme_lookup.ReconstructionScheme,
}

##
## === DATA TYPES
##


@dataclasses.dataclass(
    frozen=True,
    kw_only=True,
)
class ValueFormat:
    """How the value of one `build_sim_params` parameter is typed on the command line."""

    elem_type: type
    allow_scalar: bool
    allow_axis_triple: bool
    allow_any_length: bool


##
## === READ PARAMETER TYPES
##


def resolve_value_format(
    *,
    param_name: str,
    annotation: object,
) -> ValueFormat:
    """Resolve a type annotation, such as `int | tuple[int, int, int]`, to a `ValueFormat`."""
    if isinstance(annotation, types.UnionType):
        valid_types = [_type for _type in typing.get_args(annotation) if _type is not types.NoneType]
    else:
        valid_types = [annotation]
    elem_types: set[type] = set()
    allow_scalar = False
    allow_axis_triple = False
    allow_any_length = False
    for valid_type in valid_types:
        type_args = typing.get_args(valid_type)
        if isinstance(valid_type, type) and valid_type in (int, float, str):
            allow_scalar = True
            elem_types.add(valid_type)
        elif typing.get_origin(valid_type) is tuple and Ellipsis in type_args:
            allow_any_length = True
            elem_types.add(type_args[0])
        elif typing.get_origin(valid_type) is tuple and len(type_args) == NUM_AXES:
            allow_axis_triple = True
            elem_types.update(type_args)
        else:
            raise TypeError(f"`{param_name}` has a type that cannot be typed as an option: {valid_type}.")
    if len(elem_types) != 1:
        raise TypeError(f"`{param_name}` must hold values of one type; got {annotation}.")
    return ValueFormat(
        elem_type=elem_types.pop(),
        allow_scalar=allow_scalar,
        allow_axis_triple=allow_axis_triple,
        allow_any_length=allow_any_length,
    )


##
## === PARSE VALUES
##


class StoreScalarOrAxisTriple(argparse.Action):
    """Store one value as a scalar, and three values as an `(x, y, z)` tuple."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: str | collections_abc.Sequence[typing.Any] | None,
        option_string: str | None = None,
    ) -> None:
        assert isinstance(values, list)
        if len(values) == 1:
            setattr(namespace, self.dest, values[0])
        elif len(values) == NUM_AXES:
            setattr(namespace, self.dest, tuple(values))
        else:
            parser.error(f"argument {option_string}: expected 1 value, or {NUM_AXES} (x y z); got {len(values)}")


class StoreTuple(argparse.Action):
    """Store the values as a tuple."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: str | collections_abc.Sequence[typing.Any] | None,
        option_string: str | None = None,
    ) -> None:
        assert isinstance(values, list)
        setattr(namespace, self.dest, tuple(values))


##
## === BUILD THE PARSER
##


def format_default(
    *,
    default: object,
) -> str:
    """Format a default the way it would be typed."""
    if default is None:
        return "default: not set"
    elif isinstance(default, tuple):
        return "default: " + " ".join(str(_value) for _value in default)
    else:
        return f"default: {default}"


def add_sim_param(
    *,
    required_group: argparse._ArgumentGroup,
    default_group: argparse._ArgumentGroup,
    param: inspect.Parameter,
) -> None:
    """Add the option that sets one parameter of `build_sim_params`."""
    option_name = "--" + param.name.removesuffix(SCHEME_KEY_SUFFIX).replace("_", "-")
    value_format = resolve_value_format(
        param_name=param.name,
        annotation=param.annotation,
    )
    elem_metavar = f"<{value_format.elem_type.__name__}>"
    help_texts: list[str] = []
    option_kwargs: dict[str, typing.Any] = {
        "dest": param.name,
        "type": value_format.elem_type,
    }
    if param.name in SCHEME_LOOKUP:
        option_kwargs["choices"] = [_member.name.lower() for _member in SCHEME_LOOKUP[param.name]]
    elif value_format.allow_any_length:
        option_kwargs["nargs"] = "+"
        option_kwargs["action"] = StoreTuple
        option_kwargs["metavar"] = elem_metavar
    elif value_format.allow_axis_triple and value_format.allow_scalar:
        option_kwargs["nargs"] = "+"
        option_kwargs["action"] = StoreScalarOrAxisTriple
        option_kwargs["metavar"] = elem_metavar
        help_texts.append("one value for every axis, or one each for x, y and z")
    elif value_format.allow_axis_triple:
        option_kwargs["nargs"] = NUM_AXES
        option_kwargs["action"] = StoreTuple
        option_kwargs["metavar"] = ("<x>", "<y>", "<z>")
    else:
        option_kwargs["metavar"] = elem_metavar
    if param.default is inspect.Parameter.empty:
        required_group.add_argument(
            option_name,
            required=True,
            help="; ".join(help_texts),
            **option_kwargs,
        )
    else:
        help_texts.append(format_default(default=param.default))
        default_group.add_argument(
            option_name,
            default=param.default,
            help="; ".join(help_texts),
            **option_kwargs,
        )


def create_parser(
    *,
    problem_name: str | None,
) -> argparse.ArgumentParser:
    """Create the parser for one problem; without one, its help lists the problems."""
    problem_names = [_problem_setup.name.lower() for _problem_setup in problem_setups.ProblemSetup]
    if problem_name is None:
        epilog = "\n".join(
            [
                "problems:",
                *[f"  {_problem_name}" for _problem_name in problem_names],
                "",
                "To see the options of a problem: quokka-setup-sim --problem <problem> -h",
            ],
        )
    else:
        epilog = None
    parser = argparse.ArgumentParser(
        prog="quokka-setup-sim",
        usage="%(prog)s --problem <problem> --sim-dir <directory> [options]",
        description="Set up a Quokka simulation: save the `sim_params.toml` of a problem in its own directory.",
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    required_group = parser.add_argument_group("required")
    default_group = parser.add_argument_group("optional")
    required_group.add_argument(
        "--problem",
        choices=problem_names,
        metavar="<problem>",
        required=True,
        help="Problem to simulate.",
    )
    required_group.add_argument(
        "--sim-dir",
        type=lambda path: pathlib.Path(path).expanduser().resolve(),
        metavar="<directory>",
        required=True,
        help="Directory of the simulation; created if needed.",
    )
    default_group.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Replace the `sim_params.toml` that is already there; default: False.",
    )
    if problem_name is not None:
        problem_setup = problem_setups.ProblemSetup[problem_name.upper()]
        for param in inspect.signature(problem_setup.build_sim_params).parameters.values():
            add_sim_param(
                required_group=required_group,
                default_group=default_group,
                param=param,
            )
    return parser


def find_problem_name(
    *,
    cmd_args: list[str] | None,
) -> str | None:
    """Find the value of `--problem`, which decides the other options; `None` if it is missing or unknown."""
    parser = argparse.ArgumentParser(
        add_help=False,
        allow_abbrev=False,
    )
    parser.add_argument("--problem", nargs="?")
    known_args, _ = parser.parse_known_args(cmd_args)
    problem_is_known = str(known_args.problem).upper() in problem_setups.ProblemSetup.__members__
    if problem_is_known:
        return known_args.problem
    else:
        return None


##
## === PROGRAM MAIN
##


def main(
    cmd_args: list[str] | None = None,
) -> None:
    parser = create_parser(problem_name=find_problem_name(cmd_args=cmd_args))
    sim_param_values = vars(parser.parse_args(cmd_args))
    problem_setup = problem_setups.ProblemSetup[sim_param_values.pop("problem").upper()]
    output_path = sim_param_values.pop("sim_dir") / "sim_params.toml"
    overwrite = sim_param_values.pop("overwrite")
    if output_path.is_file() and not overwrite:
        parser.exit(
            status=1,
            message=f"error: {output_path} already exists; pass `--overwrite` to replace it.\n",
        )
    try:
        sim_params = problem_setup.build_sim_params(**sim_param_values)
    except (TypeError, ValueError) as error:
        parser.exit(status=1, message=f"error: cannot set up `{problem_setup.name.lower()}`: {error}\n")
    sim_params.save_to_file(
        output_path=output_path,
        overwrite=overwrite,
    )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
