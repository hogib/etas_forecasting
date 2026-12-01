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


def test_tapered_kernel_is_normalized_and_matches_omori_for_long_taper():
    P = dict(c=0.02, p=1.2, tau=3000.0)
    tab = model._taper_table(P["c"], P["p"], P["tau"])
    lags = np.r_[0.0, np.logspace(-3, 4.9, 4000)]
    g = np.exp(model.log_g(P, lags, tab))
    integral = np.sum(0.5 * (g[1:] + g[:-1]) * np.diff(lags))
    assert abs(integral + (1 - model.time_cdf(P, lags[-1:], tab)[0]) - 1) < 2e-3
    # Below the taper the shape is pure Omori; only the normalization differs,
    # because pure Omori with p = 1.2 keeps mass beyond the taper.
    pure = dict(c=0.02, p=1.2)
    ref_t, ref_p = model.time_cdf(P, 30.0, tab), model.time_cdf(pure, 30.0)
    for lag in (0.1, 1.0, 10.0):
        assert abs(model.time_cdf(P, lag, tab) / ref_t - model.time_cdf(pure, lag) / ref_p) < 0.01


def test_tapered_gradient_matches_finite_differences(synthetic):
    ev, reg = synthetic
    ev = ev.subset(ev.t < 400)
    w = model.Window(ev, 3.5, 100.0, 400.0, reg, n_theta=36)
    bg = model.Background(w.x_t, w.y_t, 300.0, reg, n_theta=36)
    u_t = bg.kernel_matrix(w.x_t, w.y_t) @ bg.phi / bg.T
    bgc = bg.expected(300.0)
    th = model.to_theta(dict(mu=0.6, A=0.4, alpha=1.2, c=0.02, p=0.9, D=30, q=1.5,
                             gamma=0.6, tau=200.0))
    _, g0 = model.nll_tapered(th, w, u_t, bgc)
    for i in range(len(th)):
        e = np.zeros_like(th)
        e[i] = 1e-5
        fd = (model.nll_tapered(th + e, w, u_t, bgc)[0]
              - model.nll_tapered(th - e, w, u_t, bgc)[0]) / 2e-5
        assert abs(fd - g0[i]) < 1e-3 * max(1, abs(fd)), (i, fd, g0[i])


def test_tapered_fit_runs_on_synthetic(synthetic):
    ev, reg = synthetic
    w = model.Window(ev, 3.5, 300.0, 1500.0, reg, n_theta=36)
    bg = model.Background(w.x_t, w.y_t, 1200.0, reg, n_theta=36)
    res = model.fit(w, bg, init=model.INIT_TAPERED, log=lambda s: None, outer_max=15)
    assert res["converged"] and "tau" in res["params"]
    assert abs(res["params"]["alpha"] - TRUE["alpha"]) < 0.25


@pytest.mark.parametrize("tapered", [False, True])
def test_period_factors_gradient_and_reduction(synthetic, tapered):
    ev, reg = synthetic
    ev = ev.subset(ev.t < 400)
    w = model.Window(ev, 3.5, 100.0, 400.0, reg, n_theta=36)
    bg = model.Background(w.x_t, w.y_t, 300.0, reg, n_theta=36)
    u_t = bg.kernel_matrix(w.x_t, w.y_t) @ bg.phi / bg.T
    per = model.Periods([100.0, 200.0, 300.0, 400.0], w)
    par = dict(mu=0.6, A=0.4, alpha=1.2, c=0.02, p=1.2, D=30, q=1.5, gamma=0.6)
    if tapered:
        par["tau"] = 200.0
    base = model.to_theta(par)
    nb = len(base)
    # All factors one: the same objective as without periods.
    f1, _ = model.objective_periods(np.r_[base, 0.0, 0.0], w, u_t, bg.expected(1.0), per, nb)
    f0, _ = model.objective(base, w, u_t, bg.expected(300.0))
    assert abs(f1 - f0) < 1e-8 * abs(f0)
    th = np.r_[base, np.log(0.5), np.log(1.7)]
    _, g = model.objective_periods(th, w, u_t, bg.expected(1.0), per, nb)
    for i in [0, 1, nb, nb + 1]:
        e = np.zeros_like(th)
        e[i] = 1e-6
        fd = (model.objective_periods(th + e, w, u_t, bg.expected(1.0), per, nb)[0]
              - model.objective_periods(th - e, w, u_t, bg.expected(1.0), per, nb)[0]) / 2e-6
        assert abs(fd - g[i]) < 1e-4 * max(1, abs(fd)), (i, fd, g[i])
    # Transformed times stay nondecreasing with the factors.
    Lam = model.transformed_times(th, w, bg.expected(1.0), per)
    assert np.all(np.diff(Lam) >= 0)


def test_whole_intensity_factors_gradient_and_reduction(synthetic):
    ev, reg = synthetic
    ev = ev.subset(ev.t < 400)
    w = model.Window(ev, 3.5, 100.0, 400.0, reg, n_theta=36)
    bg = model.Background(w.x_t, w.y_t, 300.0, reg, n_theta=36)
    u_t = bg.kernel_matrix(w.x_t, w.y_t) @ bg.phi / bg.T
    per = model.Periods([0.0, 150.0, 300.0, 500.0], w, mode="all")
    base = model.to_theta(dict(mu=0.6, A=0.4, alpha=1.2, c=0.02, p=1.2, D=30, q=1.5, gamma=0.6))
    nb = len(base)
    f1, _ = model.objective_periods(np.r_[base, 0.0, 0.0], w, u_t, bg.expected(1.0), per, nb)
    f0, _ = model.objective(base, w, u_t, bg.expected(300.0))
    assert abs(f1 - f0) < 1e-8 * abs(f0)
    th = np.r_[base, np.log(0.5), np.log(1.7)]
    f, g = model.objective_periods(th, w, u_t, bg.expected(1.0), per, nb)
    for i in range(len(th)):
        e = np.zeros_like(th)
        e[i] = 1e-6
        fd = (model.objective_periods(th + e, w, u_t, bg.expected(1.0), per, nb)[0]
              - model.objective_periods(th - e, w, u_t, bg.expected(1.0), per, nb)[0]) / 2e-6
        assert abs(fd - g[i]) < 1e-4 * max(1, abs(fd)), (i, fd, g[i])
    # The compensator at the window end equals the likelihood's integral term.
    bpart, tpart = model.intensity_parts(th, w, u_t, per)
    total = np.sum(np.log(bpart + tpart)) + f
    Lam = model.transformed_times(th, w, bg.expected(1.0), per)
    assert np.all(np.diff(Lam) >= 0) and Lam[-1] <= total + 1e-9


def test_cells_tile_the_target_box_and_masses_add_up():
    from etas_forecasting import labels
    cells = labels.cells_in_box()
    assert len(cells) == 12 * 38 and cells[0]["cell"] == "r01c01"
    region = geo.Region.box(protocol.TARGET_BOX)
    lon = np.array([35.0, 26.1, 44.9, 40.0, 30.0])
    lat = np.array([39.0, 36.1, 41.9, 42.3, 38.26])
    x, y = geo.project(lon, lat)
    sig, q = np.array([5.0, 50.0, 400.0, 30.0, 2.0]), 2.0
    reach = np.sqrt(sig * (labels.TAIL_MASS ** (-1 / (q - 1)) - 1))
    M = labels.cell_masses(cells, x, y, reach,
                           lambda s, e, sel: model.kernel_mass(s, e, sig[sel], q)[0], n_theta=72)
    start, end = region.ray_segments(x, y, 72)
    F = model.kernel_mass(start, end, sig, q)[0]
    assert np.all(np.abs(M.sum(1) - F) < 2 * labels.TAIL_MASS + 1e-3), (M.sum(1), F)


def test_mask_after_large_event_starts_on_its_day():
    from etas_forecasting import catalog, labels
    cells = labels.cells_in_box()
    lon, lat = np.array([35.1, 30.0]), np.array([39.1, 38.0])
    x, y = geo.project(lon, lat)
    ev = catalog.Events(t=np.array([10.4, 12.0]), x=x, y=y, m=np.array([5.0, 4.9]), lon=lon, lat=lat,
                        target=np.array([True, True]), event_id=np.array(["a", "b"]),
                        mag_type=np.array(["Ml", "Ml"]))
    keep = labels.mask_after_large(ev, cells, np.arange(0.0, 31.0), km=50.0, days=5.0)
    hit = ~keep
    assert hit[:, :10].sum() == 0 and hit[:, 15:].sum() == 0
    k = [c["cell"] for c in cells].index("r07c19")             # 35.0-35.5 E, 39.0-39.5 N
    assert hit[k, 10:15].all()
    assert hit.any(1).sum() < 10                                # only cells within 50 km


def test_validation_allowance_stops_at_the_test_years():
    protocol.check_end(np.datetime64("2016-01-01"), allow_validation=True)
    with pytest.raises(ValueError):
        protocol.check_end(np.datetime64("2016-01-02"), allow_validation=True)
    with pytest.raises(ValueError):
        protocol.check_end(np.datetime64("2015-01-01"))


def test_kappa_recovers_a_planted_triggering_scale():
    from etas_forecasting import valcheck
    rng = np.random.default_rng(3)
    Eb = rng.gamma(2.0, 1.0, (40, 60))
    Et = rng.gamma(0.3, 3.0, (40, 60))
    share = Eb + 2.0 * Et
    O = np.stack([rng.multinomial(200, share[:, j] / share[:, j].sum()) for j in range(60)], axis=1)
    k, gain = valcheck.kappa(O.astype(float), Eb, Et)
    assert abs(np.log(k / 2.0)) < 0.1 and gain > 0, (k, gain)
    k1, _ = valcheck.kappa(np.round(50 * (Eb + Et)), Eb, Et)
    assert abs(np.log(k1)) < 0.05, k1


def test_dispersion_is_zero_under_a_common_factor():
    from etas_forecasting import valcheck
    E = np.array([10.0, 40.0, 5.0, 0.0])
    R, d = valcheck.dispersion(0.7 * E, E)
    assert abs(R - 0.7) < 1e-12 and d < 1e-12
    assert valcheck.dispersion(np.array([20.0, 28.0, 3.5, 0.0]), E)[1] > 10


def test_fixed_parameter_stays_fixed(synthetic):
    ev, reg = synthetic
    w = model.Window(ev, 3.5, 300.0, 1500.0, reg)
    bg = model.Background(w.x_t, w.y_t, 1200.0, reg)
    res = model.fit(w, bg, outer_max=1, maxiter=8, log=lambda s: None, fixed={"alpha": 1.3})
    assert abs(res["params"]["alpha"] - 1.3) < 1e-9
    assert abs(res["params"]["A"] - model.INIT["A"]) > 1e-6


def test_kappa_at_events_recovers_a_planted_scale_under_any_common_factor():
    from etas_forecasting import valcheck
    rng = np.random.default_rng(5)
    b, t = rng.gamma(2.0, 1.0, 3000), rng.gamma(0.3, 3.0, 3000)
    pr = b + 2.0 * t
    i = rng.choice(3000, size=4000, p=pr / pr.sum())
    k, gain = valcheck.kappa_events(b[i], t[i], b.sum(), t.sum())
    k2, _ = valcheck.kappa_events(7.0 * b[i], 7.0 * t[i], b.sum(), t.sum())
    assert abs(np.log(k / 2.0)) < 0.15 and gain > 0 and abs(k - k2) < 1e-4, (k, k2, gain)
