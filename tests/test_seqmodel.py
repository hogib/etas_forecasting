import numpy as np
import pytest

from etas_forecasting import model, seqmodel
from etas_forecasting.simulate import simulate
from test_model import TRUE, SquareRegion


@pytest.fixture(scope="module")
def window():
    rng = np.random.default_rng(11)
    ev = simulate(TRUE, 3.5, 1.0, 500.0, (-400, 400, -300, 300), 1.5, rng)
    reg = SquareRegion(-300, 300, -200, 200)
    ev.target = reg.contains(ev.x, ev.y)
    ev.lon, ev.lat = ev.x / 100, ev.y / 100
    w = model.Window(ev, 3.5, 100.0, 500.0, reg, n_theta=36)
    bg = model.Background(w.x_t, w.y_t, 400.0, reg, n_theta=36)
    return ev, reg, w, bg


def test_aniso_mass_with_axis_one_is_the_isotropic_mass(window):
    _, _, w, _ = window
    sig = np.full(len(w.ev), 30.0)
    g = seqmodel.gdir(np.ones(len(w.ev)), np.zeros(len(w.ev)), w.start.shape[1])
    for a, b in zip(seqmodel.kernel_mass_aniso(w.start, w.end, sig, 1.7, g),
                    model.kernel_mass(w.start, w.end, sig, 1.7)):
        assert np.allclose(a, b)


@pytest.mark.parametrize("px,py,axis,theta", [(0.0, 0.0, 4.0, 0.3), (180.0, 60.0, 6.0, 1.2),
                                              (290.0, 0.0, 3.0, 0.0), (-40.0, 190.0, 5.0, 2.0)])
def test_aniso_mass_matches_monte_carlo(px, py, axis, theta):
    reg = SquareRegion(-200, 300, -100, 200)
    rng = np.random.default_rng(1)
    s, q = 900.0, 1.6
    start, end = reg.ray_segments(np.array([px]), np.array([py]), n_theta=72)
    g = seqmodel.gdir([axis], [theta], 72)
    F = seqmodel.kernel_mass_aniso(start, end, np.array([s]), q, g)[0]
    u = rng.random(400_000)
    r = np.sqrt(s * ((1 - u) ** (1 / (1 - q)) - 1))
    ang = rng.uniform(0, 2 * np.pi, len(u))
    a, b = r * np.cos(ang) * np.sqrt(axis), r * np.sin(ang) / np.sqrt(axis)
    x = px + a * np.cos(theta) - b * np.sin(theta)
    y = py + a * np.sin(theta) + b * np.cos(theta)
    assert abs(F[0] - reg.contains(x, y).mean()) < 0.01


def test_no_sequences_reproduces_the_plain_likelihood(window):
    _, _, w, bg = window
    ext = seqmodel.Extension(w, [])
    u_t = bg.kernel_matrix(w.x_t, w.y_t) @ bg.phi / bg.T
    th = model.to_theta(dict(mu=0.6, A=0.4, alpha=1.2, c=0.02, p=1.2, D=30, q=1.5, gamma=0.6))
    f0, g0 = model.nll(th, w, u_t, bg.expected(400.0))
    f1, g1 = ext.objective(th, w, u_t, bg.expected(400.0))
    assert f0 == pytest.approx(f1) and np.allclose(g0, g1)


def test_extended_gradient_matches_finite_differences(window):
    ev, _, w, bg = window
    heads = seqmodel.define(w.ev, w.t1, w.t2, head_mag=4.8)
    assert sum(h["free"] for h in heads) >= 2 and any(h["axis"] > 1 for h in heads)
    ext = seqmodel.Extension(w, heads)
    u_t = bg.kernel_matrix(w.x_t, w.y_t) @ bg.phi / bg.T
    th = np.r_[model.to_theta(dict(mu=0.6, A=0.4, alpha=1.2, c=0.02, p=1.2, D=30, q=1.5, gamma=0.6)),
               np.linspace(-0.5, 0.7, ext.K)]
    bgc = bg.expected(400.0)
    _, g0 = ext.objective(th, w, u_t, bgc)
    for i in range(len(th)):
        e = np.zeros_like(th)
        e[i] = 1e-6
        fd = (ext.objective(th + e, w, u_t, bgc)[0] - ext.objective(th - e, w, u_t, bgc)[0]) / 2e-6
        assert abs(fd - g0[i]) < 1e-4 * max(1, abs(fd)), (i, fd, g0[i])


def test_stored_heads_hold_psi_fixed(window):
    _, _, w, bg = window
    heads = seqmodel.define(w.ev, w.t1, w.t2, head_mag=4.8)
    ext = seqmodel.Extension(w, heads)
    extra = np.linspace(-0.5, 0.7, ext.K)
    rows = seqmodel.heads_to_json(heads, extra, ext.names)
    ext2 = seqmodel.Extension(w, seqmodel.heads_from_json(rows))
    assert ext2.K == 0
    u_t = bg.kernel_matrix(w.x_t, w.y_t) @ bg.phi / bg.T
    th = model.to_theta(dict(mu=0.6, A=0.4, alpha=1.2, c=0.02, p=1.2, D=30, q=1.5, gamma=0.6))
    f1 = ext.objective(np.r_[th, extra], w, u_t, 3.0)[0]
    f2 = ext2.objective(th, w, u_t, 3.0)[0]
    assert f1 == pytest.approx(f2)
