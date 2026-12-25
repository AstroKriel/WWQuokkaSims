## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
import math
import pathlib
import typing

## third-party
import yaml

##
## === CONSTANTS
##

METADATA_FILE_NAME = "metadata.yaml"

## a value typed on the command line is rounded, eg. 1.667 for 5/3
_AGREEMENT_TOLERANCE = 1e-3

_HOW_TO_GIVE_EOS = (
    "Give the adiabatic index (`--adiabatic-index`) or, for an isothermal run, the sound speed"
    " (`--isothermal-sound-speed`) that the simulation was run with; in Python, pass"
    " `given_eos=EquationOfState(...)`."
)

##
## === DATA STRUCTURES
##


@dataclasses.dataclass(frozen=True, kw_only=True)
class EquationOfState:
    """
    How the pressure follows from the stored fields: `p = (gamma - 1) * e_int`, or `p = rho * cs_isothermal^2`.

    An isothermal gas has `gamma = 1`, where the first form would give zero, so it needs `cs_isothermal`.
    """

    gamma: float
    cs_isothermal: float | None = None

    def __post_init__(
        self,
    ) -> None:
        if not (math.isfinite(self.gamma) and (self.gamma >= 1.0)):
            raise ValueError(f"the adiabatic index must be finite and at least 1, got {self.gamma}.")
        if self.is_isothermal:
            if self.cs_isothermal is None:
                raise ValueError(
                    "an adiabatic index of 1 means that the gas is isothermal, so its pressure is"
                    " `density * cs_isothermal^2`, but no isothermal sound speed is known.",
                )
            if not (math.isfinite(self.cs_isothermal) and (self.cs_isothermal > 0.0)):
                raise ValueError(
                    f"the isothermal sound speed must be finite and positive, got {self.cs_isothermal}.",
                )
        elif self.cs_isothermal is not None:
            raise ValueError(f"only a gas with `gamma = 1` has an isothermal sound speed, got gamma = {self.gamma}.")

    @property
    def is_isothermal(
        self,
    ) -> bool:
        return self.gamma == 1.0

    @property
    def description(
        self,
    ) -> str:
        """The setting that defines the gas, eg. `gamma=1.4`; used in messages and output file names."""
        if self.is_isothermal:
            return f"cs_isothermal={self.cs_isothermal}"
        else:
            return f"gamma={self.gamma}"

    def agrees_with(
        self,
        *,
        other_eos: "EquationOfState",
    ) -> bool:
        """Return `True` iff both describe the same gas, up to the rounding of a typed value."""
        if self.is_isothermal != other_eos.is_isothermal:
            return False
        elif (self.cs_isothermal is not None) and (other_eos.cs_isothermal is not None):
            return math.isclose(
                self.cs_isothermal,
                other_eos.cs_isothermal,
                rel_tol=_AGREEMENT_TOLERANCE,
            )
        else:
            return math.isclose(
                self.gamma,
                other_eos.gamma,
                rel_tol=_AGREEMENT_TOLERANCE,
            )


##
## === READ
##


def _read_number(
    *,
    eos_block: dict[str, typing.Any],
    key: str,
) -> float | None:
    """Return a stored number, or `None` if it was not stored."""
    value = eos_block.get(key)
    if value is None:
        return None
    else:
        ## `float` also takes the numbers that yaml reads as text, eg. `1e-05`, which has no decimal point
        return float(value)


def _parse_eos_block(
    eos_block: typing.Any,
) -> EquationOfState:
    """Raise if the block does not give the pressure as a function of the stored fields."""
    if not isinstance(eos_block, dict):
        raise ValueError(f"expected named values, got {eos_block!r}.")
    backend = eos_block.get("backend")
    if backend == "multigamma":
        raise ValueError(
            "the run used the `multigamma` equation of state, where the adiabatic index changes from cell to cell,"
            " so the pressure cannot be computed from the stored fields. Rerun with `gas_pressure` in `derived_vars`,"
            " so that Quokka stores the pressure itself.",
        )
    if backend not in ("ideal", "tabulated"):
        raise ValueError(f"unknown equation of state `{backend}`; expected `ideal`, `tabulated` or `multigamma`.")
    gamma = _read_number(
        eos_block=eos_block,
        key="gamma",
    )
    if gamma is None:
        raise ValueError("it does not hold `gamma`.")
    return EquationOfState(
        gamma=gamma,
        cs_isothermal=_read_number(
            eos_block=eos_block,
            key="cs_isothermal",
        ),
    )


def read_stored_eos(
    *,
    snapshot_dir: pathlib.Path,
) -> EquationOfState | None:
    """
    Return the equation of state that Quokka stored with the snapshot, or `None` if it stored none.

    Quokka writes it since https://github.com/quokka-astro/quokka/pull/2443 (December 2026). Raises if it is stored,
    but does not say how to compute the pressure.
    """
    metadata_path = snapshot_dir / METADATA_FILE_NAME
    if not metadata_path.exists():
        return None
    try:
        metadata = yaml.safe_load(metadata_path.read_text())
    except yaml.YAMLError as error:
        raise ValueError(f"cannot read {metadata_path}: {' '.join(str(error).split())}") from error
    if (not isinstance(metadata, dict)) or ("eos" not in metadata):
        return None
    try:
        return _parse_eos_block(metadata["eos"])
    except (TypeError, ValueError) as error:
        raise ValueError(f"cannot use the equation of state stored in {metadata_path}: {error}") from error


##
## === RESOLVE
##


def ensure_eos_agree(
    *,
    stored_eos: EquationOfState | None,
    given_eos: EquationOfState | None,
    snapshot_dir: pathlib.Path,
) -> None:
    """Raise if the user gave another equation of state than the one stored; one of the two must be wrong."""
    if (stored_eos is None) or (given_eos is None):
        return
    if not stored_eos.agrees_with(other_eos=given_eos):
        raise ValueError(
            f"the equation of state stored in {snapshot_dir / METADATA_FILE_NAME} is {stored_eos.description}, but"
            f" {given_eos.description} was given. Drop yours to use the stored one. If the stored one is wrong,"
            " eg. because the run was restarted with another equation of state, correct that file.",
        )


def resolve_eos(
    *,
    stored_eos: EquationOfState | None,
    given_eos: EquationOfState | None,
    snapshot_dir: pathlib.Path,
) -> EquationOfState:
    """Return the stored equation of state, or the given one if none was stored; raise if there is neither."""
    ensure_eos_agree(
        stored_eos=stored_eos,
        given_eos=given_eos,
        snapshot_dir=snapshot_dir,
    )
    if stored_eos is not None:
        return stored_eos
    elif given_eos is not None:
        return given_eos
    else:
        raise ValueError(
            f"cannot compute the pressure for {snapshot_dir}: it stores neither `gas_pressure` nor the equation of"
            f" state, so any pressure would rest on a guess. {_HOW_TO_GIVE_EOS}",
        )


## } MODULE
