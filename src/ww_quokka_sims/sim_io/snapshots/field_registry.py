## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
import inspect
import typing

from collections import abc as collections_abc

## third-party
import numpy

## personal
from huginn import manage_log
from jormi.ww_fields import cartesian_axes
from jormi.ww_fields.uniform_grid.fields_3d import field_models
from jormi.ww_plots import latex_labels

## local
from ww_quokka_sims.sim_io.snapshots import equation_of_state, field_labels, load_snapshot

##
## === FIELD REGISTRY
##


@dataclasses.dataclass(frozen=True)
class ExpectedProperties:
    """Declared facts about a field's values, used to derive presentation choices instead of
    guessing them (e.g., a cmap centred at `pivot_value`, or whether `log10` is safe to apply
    directly). Leaves room for more properties as new needs come up."""

    pivot_value: float | None
    is_strictly_positive: bool


@dataclasses.dataclass(frozen=True)
class RegisteredField:
    name: str
    expected_properties: ExpectedProperties
    latex_label: latex_labels.LatexLabel
    field_loader_fn: collections_abc.Callable | None = None
    amr_leaf_loader_fn: collections_abc.Callable | None = None
    native_slice_loader_fn: collections_abc.Callable | None = None
    needs_eos: bool = False
    given_eos: equation_of_state.EquationOfState | None = None  # for snapshots that do not store their own

    @property
    def eos_tag(
        self,
    ) -> str:
        """Part of an output file name that says which equation of state the result rests on; empty if on none."""
        if not self.needs_eos:
            return ""
        elif self.given_eos is None:
            return "-eos=snapshot"
        else:
            return f"-{self.given_eos.description}"

    def _get_eos_kwargs(
        self,
    ) -> dict[str, typing.Any]:
        if self.needs_eos:
            return {"given_eos": self.given_eos}
        else:
            return {}

    def _warn_about_bad_values(
        self,
        *grouped_values: numpy.ndarray,
    ) -> None:
        """Warn about NaNs, and about negatives in a field declared positive; the values are left as they are."""
        num_nans = sum(int(numpy.count_nonzero(numpy.isnan(_values))) for _values in grouped_values)
        problems: list[str] = []
        if num_nans > 0:
            problems.append(f"{num_nans} NaN value(s)")
        if self.expected_properties.is_strictly_positive:
            num_negatives = sum(int(numpy.count_nonzero(_values < 0)) for _values in grouped_values)
            if num_negatives > 0:
                problems.append(f"{num_negatives} negative value(s), though it cannot be negative")
        if len(problems) > 0:
            manage_log.log_outcome(
                f"`{self.name}` holds {' and '.join(problems)}; check the simulation, and anything computed from it.",
                status=manage_log.OutcomeStatus.WARNING,
            )

    def load(
        self,
        *,
        quokka_snapshot: load_snapshot.QuokkaSnapshot,
        amr_level: int = 0,
        use_chunked_reader: bool = False,
    ) -> field_models.AnyField_3D:
        """
        Load this field from `quokka_snapshot`, warning if it breaks its own declared properties.

        `use_chunked_reader` is only forwarded when `True`: not every registered field's loader
        accepts it yet, and most callers never request it, so leaving it off by default keeps
        every currently-working field loading exactly as it did before this parameter existed.

        Only supported for fields registered with a `field_loader_fn`; some fields have no
        meaningful whole-domain representation (e.g. a value whose correct scaling depends on
        each cell's own native resolution, discarded once resampled onto one shared grid).
        """
        if self.field_loader_fn is None:
            raise ValueError(f"`{self.name}` does not support whole-domain loading.")
        loader_kwargs: dict[str, typing.Any] = {"amr_level": amr_level, **self._get_eos_kwargs()}
        if use_chunked_reader:
            loader_kwargs["use_chunked_reader"] = use_chunked_reader
        field = self.field_loader_fn(quokka_snapshot, **loader_kwargs)
        self._warn_about_bad_values(field.fdata.farray)
        return field

    def load_amr_leaves(
        self,
        *,
        quokka_snapshot: load_snapshot.QuokkaSnapshot,
    ) -> load_snapshot.AMRLeaves | dict[cartesian_axes.CartesianAxis_3D, load_snapshot.AMRLeaves]:
        """
        Load this field at every leaf cell across the full AMR hierarchy, each at its own
        native resolution (never resampled onto one uniform grid).

        Only supported for fields registered with an `amr_leaf_loader_fn`; see
        `validate_fields_support_amr_leaves` to check a batch of field names upfront.
        """
        if self.amr_leaf_loader_fn is None:
            raise ValueError(f"`{self.name}` does not support AMR-leaf loading.")
        amr_leaves = self.amr_leaf_loader_fn(quokka_snapshot, **self._get_eos_kwargs())
        if isinstance(amr_leaves, dict):
            grouped_values = [_comp_leaves.values for _comp_leaves in amr_leaves.values()]
        else:
            grouped_values = [amr_leaves.values]
        self._warn_about_bad_values(*grouped_values)
        return amr_leaves

    def load_native_slice(
        self,
        *,
        quokka_snapshot: load_snapshot.QuokkaSnapshot,
        axis_to_slice: cartesian_axes.CartesianAxis_3D,
        slice_coordinate: float,
    ) -> tuple[numpy.ndarray, numpy.ndarray] | dict[
            cartesian_axes.CartesianAxis_3D,
            tuple[
                numpy.ndarray,
                numpy.ndarray,
            ],
    ]:
        """
        Load this field, and its per-pixel native `dx`, on a genuine AMR-native slice (each
        pixel read from whichever box actually covers it, at the finest level present).

        Only supported for fields registered with a `native_slice_loader_fn`; see
        `validate_fields_support_native_slice` to check a batch of field names upfront.
        """
        if self.native_slice_loader_fn is None:
            raise ValueError(f"`{self.name}` does not support native-slice loading.")
        native_slice = self.native_slice_loader_fn(
            quokka_snapshot,
            axis_to_slice=axis_to_slice,
            slice_coordinate=slice_coordinate,
            **self._get_eos_kwargs(),
        )
        if isinstance(native_slice, dict):
            grouped_values = [_comp_values for _comp_values, _ in native_slice.values()]
        else:
            grouped_values = [native_slice[0]]
        self._warn_about_bad_values(*grouped_values)
        return native_slice


REGISTERED_FIELD_LOOKUP = {
    registered_field.name: registered_field
    for registered_field in (
        RegisteredField(
            name="density",
            latex_label=field_labels.DENSITY,
            field_loader_fn=load_snapshot.QuokkaSnapshot.load_3d_density_sfield,
            expected_properties=ExpectedProperties(
                pivot_value=None,
                is_strictly_positive=True,
            ),
            amr_leaf_loader_fn=load_snapshot.QuokkaSnapshot.load_3d_density_amr_leaves,
            native_slice_loader_fn=load_snapshot.QuokkaSnapshot.load_3d_density_native_slice,
        ),
        RegisteredField(
            name="velocity",
            latex_label=field_labels.VELOCITY,
            field_loader_fn=load_snapshot.QuokkaSnapshot.compute_velocity_vfield,
            expected_properties=ExpectedProperties(
                pivot_value=0.0,
                is_strictly_positive=False,
            ),
            amr_leaf_loader_fn=load_snapshot.QuokkaSnapshot.load_3d_velocity_amr_leaves_by_axis,
            native_slice_loader_fn=load_snapshot.QuokkaSnapshot.load_3d_velocity_native_slice_by_axis,
        ),
        RegisteredField(
            name="velocity_magnitude",
            latex_label=field_labels.VELOCITY_MAGNITUDE,
            field_loader_fn=load_snapshot.QuokkaSnapshot.compute_velocity_magnitude_sfield,
            expected_properties=ExpectedProperties(
                pivot_value=None,
                is_strictly_positive=True,
            ),
            amr_leaf_loader_fn=load_snapshot.QuokkaSnapshot.load_3d_velocity_magnitude_amr_leaves,
            native_slice_loader_fn=load_snapshot.QuokkaSnapshot.load_3d_velocity_magnitude_native_slice,
        ),
        RegisteredField(
            name="magnetic",
            latex_label=field_labels.MAGNETIC,
            field_loader_fn=load_snapshot.QuokkaSnapshot.load_3d_magnetic_vfield,
            expected_properties=ExpectedProperties(
                pivot_value=0.0,
                is_strictly_positive=False,
            ),
            amr_leaf_loader_fn=load_snapshot.QuokkaSnapshot.load_3d_magnetic_amr_leaves_by_axis,
            native_slice_loader_fn=load_snapshot.QuokkaSnapshot.load_3d_magnetic_native_slice_by_axis,
        ),
        RegisteredField(
            name="total_energy",
            latex_label=field_labels.TOTAL_ENERGY,
            field_loader_fn=load_snapshot.QuokkaSnapshot.load_3d_total_energy_sfield,
            expected_properties=ExpectedProperties(
                pivot_value=None,
                is_strictly_positive=True,
            ),
            amr_leaf_loader_fn=load_snapshot.QuokkaSnapshot.load_3d_total_energy_amr_leaves,
            native_slice_loader_fn=load_snapshot.QuokkaSnapshot.load_3d_total_energy_native_slice,
        ),
        RegisteredField(
            name="internal_energy",
            latex_label=field_labels.INTERNAL_ENERGY,
            field_loader_fn=load_snapshot.QuokkaSnapshot.compute_internal_energy_sfield,
            expected_properties=ExpectedProperties(
                pivot_value=None,
                is_strictly_positive=True,
            ),
            amr_leaf_loader_fn=load_snapshot.QuokkaSnapshot.load_3d_internal_energy_amr_leaves,
            native_slice_loader_fn=load_snapshot.QuokkaSnapshot.load_3d_internal_energy_native_slice,
        ),
        RegisteredField(
            name="kinetic_energy",
            latex_label=field_labels.KINETIC_ENERGY,
            field_loader_fn=load_snapshot.QuokkaSnapshot.compute_kinetic_energy_sfield,
            expected_properties=ExpectedProperties(
                pivot_value=None,
                is_strictly_positive=True,
            ),
            amr_leaf_loader_fn=load_snapshot.QuokkaSnapshot.load_3d_kinetic_energy_amr_leaves,
            native_slice_loader_fn=load_snapshot.QuokkaSnapshot.load_3d_kinetic_energy_native_slice,
        ),
        RegisteredField(
            name="kinetic_energy_compressive",
            latex_label=field_labels.KINETIC_ENERGY_COMPRESSIVE,
            field_loader_fn=load_snapshot.QuokkaSnapshot.compute_div_kinetic_energy_sfield,
            expected_properties=ExpectedProperties(
                pivot_value=None,
                is_strictly_positive=True,
            ),
        ),
        RegisteredField(
            name="kinetic_energy_solenoidal",
            latex_label=field_labels.KINETIC_ENERGY_SOLENOIDAL,
            field_loader_fn=load_snapshot.QuokkaSnapshot.compute_sol_kinetic_energy_sfield,
            expected_properties=ExpectedProperties(
                pivot_value=None,
                is_strictly_positive=True,
            ),
        ),
        RegisteredField(
            name="kinetic_energy_bulk",
            latex_label=field_labels.KINETIC_ENERGY_BULK,
            field_loader_fn=load_snapshot.QuokkaSnapshot.compute_bulk_kinetic_energy_sfield,
            expected_properties=ExpectedProperties(
                pivot_value=None,
                is_strictly_positive=True,
            ),
        ),
        RegisteredField(
            name="magnetic_energy",
            latex_label=field_labels.MAGNETIC_ENERGY,
            field_loader_fn=load_snapshot.QuokkaSnapshot.compute_magnetic_energy_sfield,
            expected_properties=ExpectedProperties(
                pivot_value=None,
                is_strictly_positive=True,
            ),
            amr_leaf_loader_fn=load_snapshot.QuokkaSnapshot.load_3d_magnetic_energy_amr_leaves,
            native_slice_loader_fn=load_snapshot.QuokkaSnapshot.load_3d_magnetic_energy_native_slice,
        ),
        RegisteredField(
            name="energy_ratio",
            latex_label=field_labels.ENERGY_RATIO,
            field_loader_fn=load_snapshot.QuokkaSnapshot.compute_energy_ratio_sfield,
            expected_properties=ExpectedProperties(
                pivot_value=1.0,
                is_strictly_positive=True,
            ),
            amr_leaf_loader_fn=load_snapshot.QuokkaSnapshot.load_3d_energy_ratio_amr_leaves,
            native_slice_loader_fn=load_snapshot.QuokkaSnapshot.load_3d_energy_ratio_native_slice,
        ),
        RegisteredField(
            name="plasma_beta",
            latex_label=field_labels.PLASMA_BETA,
            field_loader_fn=load_snapshot.QuokkaSnapshot.compute_plasma_beta_sfield,
            expected_properties=ExpectedProperties(
                pivot_value=1.0,
                is_strictly_positive=True,
            ),
            amr_leaf_loader_fn=load_snapshot.QuokkaSnapshot.load_3d_plasma_beta_amr_leaves,
            native_slice_loader_fn=load_snapshot.QuokkaSnapshot.load_3d_plasma_beta_native_slice,
            needs_eos=True,
        ),
        RegisteredField(
            name="pressure",
            latex_label=field_labels.PRESSURE,
            field_loader_fn=load_snapshot.QuokkaSnapshot.compute_pressure_sfield,
            expected_properties=ExpectedProperties(
                pivot_value=None,
                is_strictly_positive=True,
            ),
            amr_leaf_loader_fn=load_snapshot.QuokkaSnapshot.load_3d_pressure_amr_leaves,
            native_slice_loader_fn=load_snapshot.QuokkaSnapshot.load_3d_pressure_native_slice,
            needs_eos=True,
        ),
        RegisteredField(
            name="velocity_divergence",
            latex_label=field_labels.VELOCITY_DIVERGENCE,
            field_loader_fn=load_snapshot.QuokkaSnapshot.compute_div_v_sfield,
            expected_properties=ExpectedProperties(
                pivot_value=0.0,
                is_strictly_positive=False,
            ),
        ),
        RegisteredField(
            name="velocity_gradient",
            latex_label=field_labels.VELOCITY_GRADIENT,
            field_loader_fn=load_snapshot.QuokkaSnapshot.compute_velocity_gradient_r2tfield,
            expected_properties=ExpectedProperties(
                pivot_value=0.0,
                is_strictly_positive=False,
            ),
        ),
        RegisteredField(
            name="vorticity",
            latex_label=field_labels.VORTICITY,
            field_loader_fn=load_snapshot.QuokkaSnapshot.compute_vorticity_vfield,
            expected_properties=ExpectedProperties(
                pivot_value=0.0,
                is_strictly_positive=False,
            ),
        ),
        RegisteredField(
            name="vorticity_magnitude",
            latex_label=field_labels.VORTICITY_MAGNITUDE,
            field_loader_fn=load_snapshot.QuokkaSnapshot.compute_vorticity_sfield,
            expected_properties=ExpectedProperties(
                pivot_value=None,
                is_strictly_positive=True,
            ),
        ),
        RegisteredField(
            name="magnetic_divergence",
            latex_label=field_labels.MAGNETIC_DIVERGENCE,
            field_loader_fn=load_snapshot.QuokkaSnapshot.load_3d_magnetic_divergence_sfield,
            expected_properties=ExpectedProperties(
                pivot_value=0.0,
                is_strictly_positive=False,
            ),
            amr_leaf_loader_fn=load_snapshot.QuokkaSnapshot.load_3d_magnetic_divergence_amr_leaves,
            native_slice_loader_fn=load_snapshot.QuokkaSnapshot.load_3d_magnetic_divergence_native_slice,
        ),
        RegisteredField(
            name="magnetic_divergence_dimensionless",
            latex_label=field_labels.MAGNETIC_DIVERGENCE_DIMENSIONLESS,
            expected_properties=ExpectedProperties(
                pivot_value=None,
                is_strictly_positive=True,
            ),
            amr_leaf_loader_fn=(
                load_snapshot.QuokkaSnapshot.load_3d_magnetic_divergence_dimensionless_amr_leaves
            ),
            native_slice_loader_fn=(
                load_snapshot.QuokkaSnapshot.load_3d_magnetic_divergence_dimensionless_native_slice
            ),
        ),
        RegisteredField(
            name="current_density_magnitude",
            latex_label=field_labels.CURRENT_DENSITY_MAGNITUDE,
            field_loader_fn=load_snapshot.QuokkaSnapshot.load_3d_current_density_magnitude_sfield,
            expected_properties=ExpectedProperties(
                pivot_value=None,
                is_strictly_positive=True,
            ),
            amr_leaf_loader_fn=load_snapshot.QuokkaSnapshot.load_3d_current_density_magnitude_amr_leaves,
            native_slice_loader_fn=load_snapshot.QuokkaSnapshot.load_3d_current_density_magnitude_native_slice,
        ),
        RegisteredField(
            name="current_density",
            latex_label=field_labels.CURRENT_DENSITY,
            field_loader_fn=load_snapshot.QuokkaSnapshot.load_3d_current_density_vfield,
            expected_properties=ExpectedProperties(
                pivot_value=0.0,
                is_strictly_positive=False,
            ),
            amr_leaf_loader_fn=load_snapshot.QuokkaSnapshot.load_3d_current_density_amr_leaves_by_axis,
            native_slice_loader_fn=load_snapshot.QuokkaSnapshot.load_3d_current_density_native_slice_by_axis,
        ),
    )
}

##
## === LOOKUP
##


def get_registered_field(
    *,
    field_name: str,
    given_eos: equation_of_state.EquationOfState | None,
) -> RegisteredField:
    """Return the registered field; `given_eos` is for snapshots that do not store their equation of state."""
    registered_field = REGISTERED_FIELD_LOOKUP[field_name]
    if registered_field.needs_eos:
        return dataclasses.replace(
            registered_field,
            given_eos=given_eos,
        )
    else:
        return registered_field


##
## === VALIDATION
##


def validate_given_eos_is_needed(
    *,
    field_names: list[str] | tuple[str, ...],
    given_eos: equation_of_state.EquationOfState | None,
) -> None:
    """Raise if an equation of state was given, but none of the fields depends on it. Assumes `field_names` are
    already known-registered (see `validate_fields`)."""
    if (given_eos is not None) and not any(REGISTERED_FIELD_LOOKUP[_name].needs_eos for _name in field_names):
        field_names_with_eos = sorted(
            registered_field.name for registered_field in REGISTERED_FIELD_LOOKUP.values()
            if registered_field.needs_eos
        )
        raise ValueError(
            f"{given_eos.description} was given, but {sorted(field_names)} do not depend on the equation of state;"
            f" only these fields do: {field_names_with_eos}.",
        )


def get_field_type(
    *,
    field_name: str,
) -> type[field_models.AnyField_3D]:
    """Return the concrete field type `field_name` resolves to, read off its loader's return-type
    annotation. Doesn't load any data or call the loader."""
    field_loader_fn = REGISTERED_FIELD_LOOKUP[field_name].field_loader_fn
    if field_loader_fn is None:
        raise TypeError(f"`{field_name}` has no whole-domain loader; it has no whole-domain type.")
    return_type = inspect.signature(field_loader_fn).return_annotation
    if not isinstance(return_type, type):
        raise TypeError(f"loader for `{field_name}` has no return-type annotation.")
    return return_type


def validate_fields(
    *,
    field_names: list[str] | tuple[str, ...] | None,
    allowed_types: tuple[type, ...] | None = None,
) -> None:
    """Ensure every name in `field_names` is registered, and (if `allowed_types` is given) resolves
    to one of those types."""
    valid_field_names = set(
        REGISTERED_FIELD_LOOKUP.keys(),
    )
    if not field_names or not set(field_names).issubset(valid_field_names):
        raise ValueError(f"`field_names` must be a non-empty subset of: {sorted(valid_field_names)}.")
    if allowed_types is not None:
        for field_name in field_names:
            field_type = get_field_type(field_name=field_name)
            if not issubclass(field_type, allowed_types):
                allowed_names = sorted(allowed_type.__name__ for allowed_type in allowed_types)
                raise ValueError(
                    f"`{field_name}` resolves to {field_type.__name__}, which is not supported here;"
                    f" supported types: {allowed_names}.",
                )


def validate_fields_support_amr_leaves(
    *,
    field_names: list[str] | tuple[str, ...],
) -> None:
    """Ensure every name in `field_names` has a registered `amr_leaf_loader_fn`; lists every
    unsupported field at once (not just the first one hit), so a multi-field request fails
    upfront and completely instead of partway through processing. Assumes `field_names` are
    already known-registered (see `validate_fields`)."""
    unsupported_field_names = sorted(
        field_name for field_name in field_names
        if REGISTERED_FIELD_LOOKUP[field_name].amr_leaf_loader_fn is None
    )
    if unsupported_field_names:
        raise ValueError(f"the following fields do not support AMR-leaf loading: {unsupported_field_names}.")


def validate_fields_support_native_slice(
    *,
    field_names: list[str] | tuple[str, ...],
) -> None:
    """Ensure every name in `field_names` has a registered `native_slice_loader_fn`; lists
    every unsupported field at once (not just the first one hit), so a multi-field request
    fails upfront and completely instead of partway through processing. Assumes `field_names`
    are already known-registered (see `validate_fields`)."""
    unsupported_field_names = sorted(
        field_name for field_name in field_names
        if REGISTERED_FIELD_LOOKUP[field_name].native_slice_loader_fn is None
    )
    if unsupported_field_names:
        raise ValueError(
            f"the following fields do not support native-slice loading: {unsupported_field_names}.",
        )


def field_supports_chunked_reader(
    *,
    field_name: str,
) -> bool:
    """Return `True` iff `field_name`'s loader accepts `use_chunked_reader`. Doesn't load any
    data or call the loader.

    `False` for a field with no whole-domain loader at all: `use_chunked_reader` is a
    whole-domain-reading concern, so it cannot be supported by a field that has no
    whole-domain representation in the first place.
    """
    field_loader_fn = REGISTERED_FIELD_LOOKUP[field_name].field_loader_fn
    if field_loader_fn is None:
        return False
    return "use_chunked_reader" in inspect.signature(field_loader_fn).parameters


def validate_fields_support_chunked_reader(
    *,
    field_names: list[str] | tuple[str, ...],
) -> None:
    """Ensure every name in `field_names` resolves to a loader accepting `use_chunked_reader`;
    lists every unsupported field at once (not just the first one hit), so a multi-field
    request fails upfront and completely instead of partway through processing with a raw
    `TypeError`. Assumes `field_names` are already known-registered (see `validate_fields`)."""
    unsupported_field_names = sorted(
        field_name for field_name in field_names if not field_supports_chunked_reader(field_name=field_name)
    )
    if unsupported_field_names:
        raise ValueError(
            f"the following fields do not support use_chunked_reader: {unsupported_field_names}.",
        )


## } MODULE
