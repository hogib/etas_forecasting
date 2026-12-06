import numpy as np
import pytest

from etas_forecasting import labels, model, prospective
from test_seqmodel import window  # noqa: F401  (fixture)


def test_n_test_quantiles():
    E = np.full((4, 5), 0.5)                       # forecast of 10 events
    lo = prospective.n_test(np.zeros((4, 5)), E)
    assert lo["delta1"] == 1.0 and lo["delta2"] == pytest.approx(np.exp(-10))
    hi = prospective.n_test(np.full((4, 5), 2), E)  # 40 observed
    assert hi["delta1"] < 1e-6


def test_l_and_s_tests_pass_on_catalogs_drawn_from_the_forecast():
    rng = np.random.default_rng(3)
    E = rng.gamma(0.5, 0.02, size=(50, 60))
    gam = [prospective.l_test(rng.poisson(E), E, rng, 200)["gamma"] for _ in range(40)]
    zet = [prospective.s_test(rng.poisson(E), E, rng, 200)["zeta"] for _ in range(40)]
    # Under the forecast the quantiles are roughly uniform.
    assert 0.3 < np.mean(gam) < 0.7 and 0.3 < np.mean(zet) < 0.7
    # A forecast with the wrong spatial pattern fails the S test.
    E2 = rng.gamma(0.5, 0.2, size=(50, 60))
    assert prospective.s_test(rng.poisson(E2), E2[::-1], rng, 200)["zeta"] < 0.05


def test_t_test_favours_the_forecast_that_generated_the_data():
    rng = np.random.default_rng(5)
    EA = rng.gamma(0.5, 0.05, size=(40, 100))
    EB = np.full_like(EA, EA.mean())
    O = rng.poisson(EA)
    t = prospective.t_test(O, EA, EB)
    assert t["info_gain_per_event"] > 0 and t["t"] > 3
    assert prospective.t_test(O, EA, EA)["info_gain_per_event"] == pytest.approx(0.0)


def test_day_ahead_forecast_leaves_out_triggers_of_the_same_day(window):
    _, _, w, bg = window
    P = dict(mu=0.6, A=0.4, alpha=1.2, c=0.02, p=1.2, D=30, q=1.5, gamma=0.6)
    # Cells around the projection centre, where the synthetic events lie (km from it).
    cells = labels.cells_in_box((33.5, 37.5, 37.0, 41.0))
    edges = np.arange(400.0, 411.0)
    full = sum(labels.expected_counts(P, w, bg, cells, edges,
                                      n_theta=36))
    ahead = sum(labels.expected_counts(P, w, bg, cells, edges,
                                       n_theta=36, day_ahead=True))
    assert np.all(ahead <= full + 1e-12)
    same_day = np.array([np.any((w.ev.t >= a) & (w.ev.t < b)) for a, b in zip(edges[:-1], edges[1:])])
    # Days without any event: nothing of the same day to leave out.
    assert np.allclose(ahead.sum(0)[~same_day], full.sum(0)[~same_day])
    assert np.all(ahead.sum(0)[same_day] < full.sum(0)[same_day])
