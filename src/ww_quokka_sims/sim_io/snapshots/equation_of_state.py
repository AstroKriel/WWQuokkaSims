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

## personal
from heimdall import layer_errors

##
## === CONSTANTS
##

METADATA_FILE_NAME = "metadata.yaml"

_WHAT_TO_ADD = (
    "add this line to the end of that file, with the values that the simulation was run with:"
    " `eos: {backend: ideal, gamma: <adiabatic index>}`; or, for an isothermal gas:"
    " `eos: {backend: ideal, gamma: 1, cs_isothermal: <sound speed>}`."
)

##
## === DATA STRUCTURES
##


@dataclasses.dataclass(
    frozen=True,
    kw_only=True,
)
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
            raise ValueError(
                f"only a gas with `gamma = 1` has an isothermal sound speed, got gamma = {self.gamma}.",
            )

    @property
    def is_isothermal(
        self,
    ) -> bool:
        return self.gamma == 1.0

    @property
    def description(
        self,
    ) -> str:
        """The value that defines the gas, eg. `gamma=1.4`; saved with every result that depends on it."""
        if self.is_isothermal:
            return f"cs_isothermal={self.cs_isothermal}"
        else:
            return f"gamma={self.gamma}"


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
        raise ValueError(
            f"unknown equation of state `{backend}`; expected `ideal`, `tabulated` or `multigamma`.",
        )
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
) -> EquationOfState:
    """
    Return the equation of state that Quokka stored with the snapshot.

    Quokka writes it since https://github.com/quokka-astro/quokka/pull/2443 (December 2026). Raises if it is not
    stored, or does not say how to compute the pressure.
    """
    metadata_path = snapshot_dir / METADATA_FILE_NAME
    if metadata_path.exists():
        metadata_text = metadata_path.read_text()
    else:
        metadata_text = ""
    try:
        metadata = yaml.safe_load(metadata_text)
    except yaml.YAMLError as error:
        raise ValueError(
            layer_errors.add_context(
                context=f"cannot read {metadata_path}.",
                caused_by=error,
            ),
        ) from error
    if (not isinstance(metadata, dict)) or ("eos" not in metadata):
        raise ValueError(
            f"cannot compute the pressure for {snapshot_dir}: it stores neither `gas_pressure` nor, in {metadata_path},"
            f" the equation of state, so any pressure would rest on a guess. To store it, {_WHAT_TO_ADD}",
        )
    try:
        return _parse_eos_block(metadata["eos"])
    except (TypeError, ValueError) as error:
        raise ValueError(
            layer_errors.add_context(
                context=f"cannot use the equation of state stored in {metadata_path}.",
                caused_by=error,
            ),
        ) from error


## } MODULE
