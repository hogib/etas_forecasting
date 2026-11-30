import numpy as np
import pytest

from etas_forecasting import geo, model, protocol
from etas_forecasting.simulate import simulate

TRUE = dict(mu=1.0, A=0.3, alpha=1.0, c=0.01, p=1.15, D=20.0, q=1.7, gamma=0.8)


class SquareRegion(geo.Region):
    """A polygon given directly in km, for synthetic tests."""

    def __init__(self, x0, x1, y0, y1):
        from matplotlib.path import Path as MplPath
        xs = np.r_[np.linspace(x0, x1, 21), np.full(20, x1), np.linspace(x1, x0, 21)[1:],
                   np.full(20, x0)]
        ys = np.r_[np.full(21, y0), np.linspace(y0, y1, 21)[1:], np.full(20, y1),
                   np.linspace(y1, y0, 21)[1:]]
        self.xy = np.c_[xs, ys]
        self.path = MplPath(self.xy)
        self.area = (x1 - x0) * (y1 - y0)


def test_projection_centre_and_distance():
    x, y = geo.project(protocol.PROJ_CENTER[1], protocol.PROJ_CENTER[0])
    assert abs(x) < 1e-9 and abs(y) < 1e-9
    x, y = geo.project(protocol.PROJ_CENTER[1], protocol.PROJ_CENTER[0] + 1)
    assert abs(np.hypot(x, y) - 111.19) < 0.1


@pytest.mark.parametrize("px,py", [(0.0, 0.0), (180.0, 10.0), (260.0, 0.0), (-40.0, 150.0)])
def test_kernel_mass_matches_monte_carlo(px, py):
    reg = SquareRegion(-200, 200, -100, 100)
    rng = np.random.default_rng(0)
    s, q = 900.0, 1.6
    start, end = reg.ray_segments(np.array([px]), np.array([py]), n_theta=360)
    F, _, _ = model.kernel_mass(start, end, np.array([s]), q)
    u = rng.random(400_000)
    r = np.sqrt(s * ((1 - u) ** (1 / (1 - q)) - 1))
    a = rng.uniform(0, 2 * np.pi, len(u))
    inside = reg.contains(px + r * np.cos(a), py + r * np.sin(a))
    assert abs(F[0] - inside.mean()) < 0.01


def test_gaussian_mass_far_inside_is_one():
    reg = SquareRegion(-200, 200, -100, 100)
    start, end = reg.ray_segments(np.array([0.0]), np.array([0.0]))
    assert abs(geo.gaussian_mass(start, end, np.array([5.0]))[0] - 1) < 1e-9


@pytest.fixture(scope="module")
def synthetic():
    rng = np.random.default_rng(7)
    box = (-300, 300, -200, 200)
    ev = simulate(TRUE, 3.5, 1.0, 1500.0, (-400, 400, -300, 300), 1.5, rng)
    reg = SquareRegion(*box)
    ev.target = reg.contains(ev.x, ev.y)
    return ev, reg


def test_gradient_matches_finite_differences(synthetic):
    ev, reg = synthetic
    ev = ev.subset(ev.t < 400)
    w = model.Window(ev, 3.5, 100.0, 400.0, reg, n_theta=36)
    bg = model.Background(w.x_t, w.y_t, 300.0, reg, n_theta=36)
    u_t = bg.kernel_matrix(w.x_t, w.y_t) @ bg.phi / bg.T
    bgc = bg.expected(300.0)
    th = model.to_theta(dict(mu=0.6, A=0.4, alpha=1.2, c=0.02, p=1.2, D=30, q=1.5, gamma=0.6))
    _, g0 = model.nll(th, w, u_t, bgc)
    for i in range(len(th)):
        e = np.zeros_like(th)
        e[i] = 1e-6
        fd = (model.nll(th + e, w, u_t, bgc)[0] - model.nll(th - e, w, u_t, bgc)[0]) / 2e-6
        assert abs(fd - g0[i]) < 1e-4 * max(1, abs(fd)), (model.NAMES[i], fd, g0[i])


def test_fit_recovers_synthetic_parameters(synthetic):
    ev, reg = synthetic
    w = model.Window(ev, 3.5, 300.0, 1500.0, reg, n_theta=36)
    bg = model.Background(w.x_t, w.y_t, 1200.0, reg, n_theta=36)
    res = model.fit(w, bg, log=lambda s: None, outer_max=15)
    P = res["params"]
    assert res["converged"]
    # One synthetic catalog of about 1,700 target events. With the known
    # background the fit gives p = 1.20; the smoothed background adds about 0.05.
    for k, tol in (("A", 0.3), ("alpha", 0.2), ("p", 0.1), ("q", 0.2), ("mu", 0.2)):
        assert abs(P[k] - TRUE[k]) / TRUE[k] < tol, (k, P[k], TRUE[k])
    assert 0.3 < bg.phi.mean() < 0.9, bg.phi.mean()


def test_heldout_guard():
    with pytest.raises(ValueError):
        protocol.check_end(np.datetime64("2014-06-01"))
    protocol.check_end(np.datetime64("2014-01-01"))
