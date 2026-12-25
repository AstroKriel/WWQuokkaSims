## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import argparse
import dataclasses
import fractions
import pathlib

## personal
from jormi import ww_lists
from jormi.ww_fields import cartesian_axes
from jormi.ww_io import manage_io
from jormi.ww_validation import validate_types

## local
from ww_quokka_sims.sim_io.snapshots import equation_of_state, field_registry, find_snapshots

##
## === CONSTANTS
##

AXIS_LABELS_TEXT = ww_lists.format_list_as_string(elems=list(cartesian_axes.VALID_3D_AXIS_LABELS))

##
## === EQUATION OF STATE
##


def _parse_adiabatic_index(
    text: str,
) -> float:
    """Parse a number or a fraction, eg. `1.4` or `5/3`."""
    try:
        return float(fractions.Fraction(text))
    except (ValueError, ZeroDivisionError) as error:
        raise argparse.ArgumentTypeError(f"expected a number or a fraction such as 5/3, got {text!r}.") from error


def parse_given_eos(
    *,
    user_args: argparse.Namespace,
) -> equation_of_state.EquationOfState | None:
    """Return the equation of state given by `--adiabatic-index`/`--isothermal-sound-speed`; `None` if neither was."""
    if user_args.isothermal_sound_speed is not None:
        return equation_of_state.EquationOfState(
            gamma=1.0,
            cs_isothermal=user_args.isothermal_sound_speed,
        )
    elif user_args.adiabatic_index == 1.0:
        raise ValueError(
            "an adiabatic index of 1 means that the gas is isothermal; pass `--isothermal-sound-speed` instead.",
        )
    elif user_args.adiabatic_index is not None:
        return equation_of_state.EquationOfState(gamma=user_args.adiabatic_index)
    else:
        return None


##
## === ARG GROUPS
##


@dataclasses.dataclass(
    frozen=True,
    kw_only=True,
)
class SnapshotArgs:
    """Bound from `--input-dir`/`--tag`; present on every script that scans a directory of snapshots."""

    input_dir: pathlib.Path
    snapshot_tag: str

    def __post_init__(
        self,
    ) -> None:
        validate_types.ensure_nonempty_string(
            param=self.snapshot_tag,
            param_name="snapshot_tag",
        )

    @classmethod
    def from_user_args(
        cls,
        *,
        user_args: argparse.Namespace,
    ) -> "SnapshotArgs":
        return cls(
            input_dir=user_args.input_dir,
            snapshot_tag=user_args.tag,
        )


@dataclasses.dataclass(
    frozen=True,
    kw_only=True,
)
class DataOutputArgs:
    """Bound from `--data-dir`/`--overwrite`; added by `base_parser(allow_write=True)`."""

    overwrite: bool = False
    data_dir: pathlib.Path | None = None

    @classmethod
    def from_user_args(
        cls,
        *,
        user_args: argparse.Namespace,
    ) -> "DataOutputArgs":
        return cls(
            overwrite=user_args.overwrite,
            data_dir=user_args.data_dir,
        )


@dataclasses.dataclass(
    frozen=True,
    kw_only=True,
)
class DiagnosticOutputArgs(DataOutputArgs):
    """`DataOutputArgs` plus a save-figure/save-data choice; added by `base_parser(allow_figures=True)`."""

    save_data: bool
    save_figure: bool
    figures_dir: pathlib.Path | None = None

    def __post_init__(
        self,
    ) -> None:
        _ensure_save_flag_selected(
            save_figure=self.save_figure,
            save_data=self.save_data,
        )

    @classmethod
    def from_user_args(
        cls,
        *,
        user_args: argparse.Namespace,
    ) -> "DiagnosticOutputArgs":
        return cls(
            overwrite=user_args.overwrite,
            data_dir=user_args.data_dir,
            save_data=user_args.save_data,
            save_figure=user_args.save_figure,
            figures_dir=user_args.figures_dir,
        )


@dataclasses.dataclass(
    frozen=True,
    kw_only=True,
)
class FieldArgs:
    """Bound from `--fields`/`--amr-level` and the equation of state options; the raw, pre-lookup field request.

    Each field name is resolved separately, downstream, into its own script-local
    `ResolvedFieldArgs` (via `field_registry.REGISTERED_FIELD_LOOKUP`).
    """

    fields: tuple[str, ...] | list[str] | None
    amr_level: int = 0
    use_chunked_reader: bool = False
    use_amr_leaves: bool = False
    use_native_slice: bool = False
    given_eos: equation_of_state.EquationOfState | None = None

    @classmethod
    def from_user_args(
        cls,
        *,
        user_args: argparse.Namespace,
    ) -> "FieldArgs":
        return cls(
            fields=user_args.fields,
            amr_level=user_args.amr_level,
            use_chunked_reader=getattr(user_args, "use_chunked_reader", False),
            use_amr_leaves=getattr(user_args, "use_amr_leaves", False),
            use_native_slice=getattr(user_args, "use_native_slice", False),
            given_eos=parse_given_eos(user_args=user_args),
        )


@dataclasses.dataclass(
    frozen=True,
    kw_only=True,
)
class FieldCompArgs(FieldArgs):
    """`FieldArgs` plus `--comps`; the field itself may still be scalar or vector,
    `comps` only applies when it turns out to be a vector field.
    """

    comps: tuple[str, ...] | list[str] | None = None

    def __post_init__(
        self,
    ) -> None:
        if (self.comps
                is not None) and not set(self.comps).issubset(set(cartesian_axes.VALID_3D_AXIS_LABELS)):
            raise ValueError(f"Provide one or more components (via -c) from: {AXIS_LABELS_TEXT}")

    @classmethod
    def from_user_args(
        cls,
        *,
        user_args: argparse.Namespace,
    ) -> "FieldCompArgs":
        return cls(
            fields=user_args.fields,
            amr_level=user_args.amr_level,
            use_chunked_reader=getattr(user_args, "use_chunked_reader", False),
            use_amr_leaves=getattr(user_args, "use_amr_leaves", False),
            use_native_slice=getattr(user_args, "use_native_slice", False),
            given_eos=parse_given_eos(user_args=user_args),
            comps=user_args.comps,
        )


@dataclasses.dataclass(
    frozen=True,
    kw_only=True,
)
class FieldCompAxesArgs(FieldCompArgs):
    """`FieldCompArgs` plus `--axes`, for scripts that slice along specific axes."""

    axes: tuple[str, ...] | list[str] | None = None

    def __post_init__(
        self,
    ) -> None:
        super().__post_init__()
        if (self.axes is not None) and not set(self.axes).issubset(set(cartesian_axes.VALID_3D_AXIS_LABELS)):
            raise ValueError(f"Provide one or more axes (via -a) from: {AXIS_LABELS_TEXT}")

    @classmethod
    def from_user_args(
        cls,
        *,
        user_args: argparse.Namespace,
    ) -> "FieldCompAxesArgs":
        return cls(
            fields=user_args.fields,
            amr_level=user_args.amr_level,
            use_native_slice=getattr(user_args, "use_native_slice", False),
            given_eos=parse_given_eos(user_args=user_args),
            comps=user_args.comps,
            axes=user_args.axes,
        )


##
## === PARSER
##


def base_parser(
    *,
    num_dirs: int = 1,
    allow_fields: bool = True,
    allow_vfields: bool = False,
    allow_slicing: bool = False,
    allow_write: bool = False,
    allow_figures: bool = False,
    allow_parallel: bool = False,
    allow_chunked_reader: bool = False,
    allow_amr_leaves: bool = False,
    allow_native_slice: bool = False,
) -> argparse.ArgumentParser:
    """
    Shared argument parser for diagnostic scripts.

    Returns a base parser intended to be used as a parent via `parents=[base_parser()]`.
    The child parser inherits all arguments defined here, which can then be accessed
    as usual on the parsed namespace (e.g. `args.fields`, `args.tag`, `args.dir`).

    Parameters
    ---
    - `num_dirs`:
        Number of input directory arguments to add.
        Default: `num_dirs = 1` adds a single optional `--input-dir`.
        `num_dirs = N > 1` adds `--input-dir-1`, `--input-dir-2`, ... `--input-dir-N` (all required).

    - `allow_fields`:
        `True` adds `--fields` argument; default: `True`.
        Set to `False` for scripts that operate on all fields.

    - `allow_vfields`:
        `True` adds `--comps` argument for selecting vector field components; default: `False`.

    - `allow_slicing`:
        `True` adds `--axes` argument for selecting slice axes; default: `False`.

    - `allow_write`:
        `True` adds `--data-dir` and `--overwrite`; default: `False`. Set to `False` for scripts that
        write nothing to disk. Scripts resume by default (skip snapshots whose output already exists);
        `--overwrite` disables that.

    - `allow_figures`:
        `True` adds `--save-figure`/`--figures-dir` and `--save-data`, on top of what `allow_write` adds;
        requires `allow_write=True`. Default: `False`. `DiagnosticOutputArgs.__post_init__` enforces at
        least one of `--save-figure`/`--save-data` being selected.

    - `allow_parallel`:
        `True` adds `--num-workers` for scripts that dispatch work across snapshots via
        `jormi.ww_fns.parallel_dispatch`; default: `False`. `None` (the flag's default) means all
        available cores; `1` runs serially.

    - `allow_chunked_reader`:
        `True` adds `--use-chunked-reader`; default: `False`. Only meaningful for scripts whose
        fields read a whole-domain array; only supports `--amr-level 0`.

    - `allow_amr_leaves`:
        `True` adds `--use-amr-leaves`; default: `False`. Only meaningful for scripts that pool
        per-cell statistics (e.g. a PDF) rather than needing a spatial map; only supported for
        fields registered with a leaf loader (see `field_registry.validate_fields_support_amr_leaves`).

    - `allow_native_slice`:
        `True` adds `--use-native-slice`; default: `False`. Only meaningful for scripts that slice
        a spatial map; only supported for fields registered with a native-slice loader (see
        `field_registry.validate_fields_support_native_slice`).

    Example
    ---
    parser = argparse.ArgumentParser(parents=[cli.base_parser(...)], description="...")

    args = parser.parse_args()
    """
    if allow_figures and not allow_write:
        raise ValueError("`allow_figures=True` requires `allow_write=True`.")
    field_list = ww_lists.format_list_as_string(
        elems=sorted(
            field_registry.REGISTERED_FIELD_LOOKUP.keys(),
        ),
    )
    parser = argparse.ArgumentParser(add_help=False)
    ## directory arguments (shape depends on num_dirs)
    if num_dirs == 1:
        parser.add_argument(
            "--input-dir",
            type=lambda path: pathlib.Path(path).expanduser().resolve(),
            default=None,
            help=(
                "pathlib.Path to a directory containing snapshot dirs (matched by --tag), or to a single snapshot dir."
            ),
        )
        if allow_write:
            parser.add_argument(
                "--data-dir",
                type=lambda path: pathlib.Path(path).expanduser().resolve(),
                default=None,
                help=
                "Output directory for data written to disk; defaults to the parent directory of the snapshot.",
            )
        if allow_figures:
            parser.add_argument(
                "--figures-dir",
                type=lambda path: pathlib.Path(path).expanduser().resolve(),
                default=None,
                help="Output directory for figures (used with --save-figure); defaults to --data-dir.",
            )
    else:
        for dir_index in range(1, num_dirs + 1):
            parser.add_argument(
                f"--input-dir-{dir_index}",
                type=lambda path: pathlib.Path(path).expanduser().resolve(),
                required=True,
                help=f"Input directory {dir_index} of {num_dirs}.",
            )
        if allow_write:
            parser.add_argument(
                "--data-dir",
                type=lambda path: pathlib.Path(path).expanduser().resolve(),
                required=True,
                help="Output directory for data written to disk.",
            )
        if allow_figures:
            parser.add_argument(
                "--figures-dir",
                type=lambda path: pathlib.Path(path).expanduser().resolve(),
                default=None,
                help="Output directory for figures (used with --save-figure); defaults to --data-dir.",
            )
    ## always-present arguments
    parser.add_argument(
        "--tag",
        default="plt",
        help="Snapshot prefix tag; default: `plt`.",
    )
    parser.add_argument(
        "--amr-level",
        type=int,
        default=0,
        help=(
            "AMR level to read (composite of the finest data available up to and including this level); "
            "default: 0 (base level). Errors if the snapshot does not have this many levels."
        ),
    )
    if allow_chunked_reader:
        chunked_reader_field_list = ww_lists.format_list_as_string(
            elems=sorted(
                field_name for field_name in field_registry.REGISTERED_FIELD_LOOKUP
                if field_registry.field_supports_chunked_reader(field_name=field_name)
            ),
        )
        parser.add_argument(
            "--use-chunked-reader",
            action="store_true",
            default=False,
            help=(
                "Read box-by-box instead of via yt's whole-domain covering grid, to avoid yt's "
                "~6x memory overhead during the read; only supports --amr-level 0. Produces the "
                f"same array either way. Supported fields: {chunked_reader_field_list}. Default: False."
            ),
        )
    if allow_amr_leaves:
        amr_leaf_field_list = ww_lists.format_list_as_string(
            elems=sorted(
                field_name for field_name, registered_field in field_registry.REGISTERED_FIELD_LOOKUP.items()
                if registered_field.amr_leaf_loader_fn is not None
            ),
        )
        parser.add_argument(
            "--use-amr-leaves",
            action="store_true",
            default=False,
            help=(
                "Pool every leaf cell's value across the full AMR hierarchy at its own native "
                "resolution, instead of reading a single-resolution whole-domain array; ignores "
                f"--amr-level (every level is read natively). Supported fields: {amr_leaf_field_list}. "
                "Default: False."
            ),
        )
    if allow_native_slice:
        native_slice_field_list = ww_lists.format_list_as_string(
            elems=sorted(
                field_name for field_name, registered_field in field_registry.REGISTERED_FIELD_LOOKUP.items()
                if registered_field.native_slice_loader_fn is not None
            ),
        )
        parser.add_argument(
            "--use-native-slice",
            action="store_true",
            default=False,
            help=(
                "Read each pixel from whichever box actually covers it, at the finest level "
                "present, instead of reading a single-resolution whole-domain array; always "
                "slices at the domain's own midpoint and ignores --amr-level (every level is "
                f"read natively). Supported fields: {native_slice_field_list}. Default: False."
            ),
        )
    if allow_fields:
        parser.add_argument(
            "--fields",
            nargs="+",
            default=None,
            help=f"Fields to plot; options: {field_list}",
        )
        eos_group = parser.add_mutually_exclusive_group()
        eos_group.add_argument(
            "--adiabatic-index",
            type=_parse_adiabatic_index,
            default=None,
            help=(
                "Adiabatic index that the simulation was run with, eg. 1.4 or 5/3. Only needed for `pressure` and"
                " `plasma_beta` of older snapshots, which do not store it; stops if it disagrees with a stored one."
            ),
        )
        eos_group.add_argument(
            "--isothermal-sound-speed",
            type=float,
            default=None,
            help="Like --adiabatic-index, but for an isothermal simulation; in code units.",
        )
    ## optional vector field component argument
    if allow_vfields:
        parser.add_argument(
            "--comps",
            nargs="+",
            default=None,
            help=f"Vector field components to show; options: {AXIS_LABELS_TEXT}",
        )
    ## optional slice axis argument
    if allow_slicing:
        parser.add_argument(
            "--axes",
            nargs="+",
            default=None,
            help=f"Axes to slice along; options: {AXIS_LABELS_TEXT}",
        )
    ## optional save-figure/save-data flags
    if allow_figures:
        parser.add_argument(
            "--save-figure",
            action="store_true",
            default=False,
            help="Save the figure to disk; default: False.",
        )
        parser.add_argument(
            "--save-data",
            action="store_true",
            default=False,
            help="Save the extracted data to disk; default: False.",
        )
    if allow_write:
        parser.add_argument(
            "--overwrite",
            action="store_true",
            default=False,
            help=(
                "Redo snapshots whose output already exists, instead of skipping them; "
                "default: False (resume where a prior run left off)."
            ),
        )
    ## optional worker-count flag
    if allow_parallel:
        parser.add_argument(
            "--num-workers",
            type=int,
            default=None,
            help="Number of worker processes; default: all available cores. Set to 1 to run serially.",
        )
    return parser


##
## === OUTPUT DIRECTORIES
##


def resolve_output_dir(
    *,
    output_dir: pathlib.Path | None,
    default_dir: pathlib.Path,
) -> pathlib.Path:
    """Resolve `output_dir` to `default_dir` if unset, creating it if needed."""
    if output_dir is not None:
        resolved_dir = output_dir
    else:
        resolved_dir = default_dir
    manage_io.create_directory(
        directory=resolved_dir,
        verbose=False,
    )
    return resolved_dir


def _ensure_save_flag_selected(
    *,
    save_figure: bool,
    save_data: bool,
) -> None:
    """Ensure at least one of `--save-figure`/`--save-data` was passed."""
    if not (save_figure or save_data):
        raise ValueError("must pass `--save-figure` and/or `--save-data`; neither was given.")


##
## === SNAPSHOT INPUTS
##


@dataclasses.dataclass(frozen=True)
class ResolvedInputs:
    """`figures_dir`/`index_width` are `None` unless the caller opted into resolving them."""

    snapshot_dirs: list[pathlib.Path]
    data_dir: pathlib.Path
    figures_dir: pathlib.Path | None = None
    index_width: int | None = None


def resolve_inputs(
    *,
    snapshot_args: SnapshotArgs,
    output_args: DataOutputArgs,
    allow_index_width: bool = True,
    max_elems: int | None = None,
) -> ResolvedInputs | None:
    """Resolve snapshot dirs and output locations shared by every diagnostic pipeline.

    `figures_dir` is resolved only when `output_args` is a `DiagnosticOutputArgs` (it has no
    meaning for a plain `DataOutputArgs`, which never produces figures).
    """
    snapshot_dirs = find_snapshots.resolve_snapshot_dirs(
        input_dir=snapshot_args.input_dir,
        snapshot_tag=snapshot_args.snapshot_tag,
        max_elems=max_elems,
    )
    if not snapshot_dirs:
        return None
    else:
        data_dir = resolve_output_dir(
            output_dir=output_args.data_dir,
            default_dir=snapshot_dirs[0].parent,
        )
        figures_dir = None
        if isinstance(output_args, DiagnosticOutputArgs):
            figures_dir = resolve_output_dir(
                output_dir=output_args.figures_dir,
                default_dir=data_dir,
            )
        index_width = None
        if allow_index_width:
            index_width = find_snapshots.get_max_index_width(
                snapshot_dirs=snapshot_dirs,
                snapshot_tag=snapshot_args.snapshot_tag,
            )
        return ResolvedInputs(
            snapshot_dirs=snapshot_dirs,
            data_dir=data_dir,
            figures_dir=figures_dir,
            index_width=index_width,
        )


##
## === AXES
##


def parse_axes(
    *,
    axes: tuple[str, ...] | list[str] | None,
) -> tuple[cartesian_axes.CartesianAxis_3D, ...]:
    """Resolve `comps`/`axes` to a canonical tuple; `None` defaults to all three axes."""
    if axes is None:
        return tuple(cartesian_axes.DEFAULT_3D_AXES_ORDER)
    else:
        parsed_axes: list[cartesian_axes.CartesianAxis_3D] = []
        for axis_name in axes:
            try:
                parsed_axes.append(
                    cartesian_axes.as_axis(
                        axis=axis_name,
                    ),
                )
            except (TypeError, ValueError):
                raise ValueError(f"Provide one or more axes from: {AXIS_LABELS_TEXT}")
        return tuple(parsed_axes)


## } MODULE
