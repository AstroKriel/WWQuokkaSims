## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## personal
from jormi.ww_fields.uniform_grid.fields_3d import domain_models, field_models
from jormi.ww_types import bounds_types

## local
from ww_quokka_sims.sim_io.field_diagnostics import ensure_finite_fields

##
## === HELPERS
##


def _create_scalar_field(
    *,
    sarray_3d: numpy.ndarray,
) -> field_models.ScalarField_3D:
    unit_bounds = bounds_types.StrictlyIncreasingBounds(
        lower=0.0,
        upper=1.0,
    )
    return field_models.ScalarField_3D.from_3d_sarray(
        sarray_3d=sarray_3d,
        uniform_grid_domain_3d=domain_models.UniformGridDomain_3D(
            periodicity=(True, True, True),
            domain_bounds=(unit_bounds, unit_bounds, unit_bounds),
            resolution=(2, 2, 2),
        ),
        field_name="plasma_beta",
        latex_label=r"\beta",
        sim_time=0.5,
    )


##
## === TEST SUITE
##


class TestEnsureFiniteField(unittest.TestCase):

    def test_accepts_finite_values(
        self,
    ):
        ensure_finite_fields.ensure_finite_field(
            field_3d=_create_scalar_field(sarray_3d=numpy.zeros((2, 2, 2))),
            result_name="power spectrum",
        )

    def test_rejects_a_single_undefined_value(
        self,
    ):
        for bad_value in (numpy.nan, numpy.inf, -numpy.inf):
            with self.subTest(bad_value=bad_value):
                sarray_3d = numpy.ones((2, 2, 2))
                sarray_3d[0, 1, 0] = bad_value
                with self.assertRaisesRegex(ValueError, "power spectrum of `plasma_beta`: 1 of 8 values"):
                    ensure_finite_fields.ensure_finite_field(
                        field_3d=_create_scalar_field(sarray_3d=sarray_3d),
                        result_name="power spectrum",
                    )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
