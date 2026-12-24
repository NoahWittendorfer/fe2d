"""Notched rubber sheet against the curves of Hocine et al. (2002), read from Arunachala et al. (2023)."""
import numpy as np
import pytest

import notched_plate as plate
import rubber_sheet as rubber

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def material():
    a = rubber.CALIBRATION
    return rubber.calibrate({b: rubber.elastic_sheet(b) for b in (a - 1.0, a, a + 1.0)})


def test_calibration_with_the_elastic_sheet(material):
    """The elastic curve with the fitted mu follows the loading branch; Gc is the G at the measured rupture."""
    mu, Gc = material
    assert np.isclose(1e3 * mu, 0.2325, atol=1e-4) and np.isclose(1e3 * Gc, 2.159, atol=2e-3)     # as in README.md


def test_prediction_for_the_longest_notch(material):
    """a = 28 mm is not used in the calibration. The energy release rate at the five measured rupture
    displacements scatters by 11 % about its mean; no prediction with one Gc can be held to less."""
    out = rubber.simulate(28, *material, stop=plate.broken)
    u, F = rubber.experiment(28)
    peak = np.argmax(out["force"])
    assert np.isclose(rubber.rupture(out["t"], out["force"]), rubber.rupture(u, F), rtol=0.11)
    assert np.isclose(out["force"][peak], F.max(), rtol=0.11)
    assert out["force"][-1] < 0.01 * out["force"][peak]                            # broken through
    assert np.abs(out["gap"][:peak + 1]).max() < 2e-3 * out["work"][peak]          # energy balance before the jump
    assert np.diff(out["gap"]).min() > -2e-3 * out["work"][peak]                   # and never energy from nothing
