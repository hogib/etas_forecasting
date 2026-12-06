import numpy as np
import pytest

from etas_forecasting import coulomb, geo, model
from test_seqmodel import window  # noqa: F401  (fixture)

SS = dict(strike=0.0, dip=90.0, rake=0.0, length_km=20.0, width_km=10.0, slip_m=1.0, depth_km=7.0)


def test_okada_sense_of_slip_for_left_lateral_rake_zero():
    # Strike north, vertical, rake 0: the east block (the hanging wall side) moves north.
    u, _ = coulomb.okada(SS, np.array([2.0, -2.0]), np.array([0.0, 0.0]), 0.0)
    assert u[0, 0] > 0 and u[1, 0] < 0


def test_coulomb_lobes_of_a_strike_slip_fault():
    # Same-mechanism receivers: increase beyond the tips, shadow beside the fault.
    tips = coulomb.dcfs(SS, np.array([0.0, 0.0]), np.array([20.0, -20.0]), 7.0)
    side = coulomb.dcfs(SS, np.array([10.0, -10.0]), np.array([0.0, 0.0]), 7.0)
    assert np.all(tips > 0) and np.all(side < 0)


def test_plane_choice_follows_the_aftershock_axis():
    planes = [(10.0, 80.0, 0.0), (100.0, 85.0, 180.0)]
    # Axis along east-west: theta 0 rad from east is strike 90.
    assert coulomb.choose_plane(planes, {"axis": 3.0, "theta": 0.0})[0] == planes[1]
    assert coulomb.choose_plane(planes, {"axis": 3.0, "theta": np.pi / 2})[0] == planes[0]
    tie = [(98.0, 44.0, -96.0), (286.0, 46.0, -85.0)]
    assert "first" in coulomb.choose_plane(tie, {"axis": 2.0, "theta": 0.0})[1]


def _setup(window, eps=None):
    ev, reg, w, bg = window
    j = int(np.argmax(w.m))
    src = {"x": float(w.ev.x[j]), "y": float(w.ev.y[j]), "head": {"t": float(w.ev.t[j])},
           "gcmt": {"name": "synthetic"}}
    grid = coulomb.Grid(src, reg, neg_fn=lambda dx, dy: (dx > 3) & (np.abs(dy) < 60))
    return w, bg, coulomb.CoulombExtension(w, [src], [grid], eps=eps)


def test_grid_mass_of_the_whole_plane_is_one():
    g = coulomb.Grid({"x": 0.0, "y": 0.0}, geo.Region.box((26, 45, 36, 42)),
                     neg_fn=lambda dx, dy: np.ones_like(dx, bool))
    assert g.masses(40.0, 2.0)[0] == pytest.approx(1.0, abs=2e-3)


def test_eps_one_is_the_isotropic_likelihood(window):
    w, bg, ext = _setup(window, eps=1.0)
    u_t = bg.kernel_matrix(w.x_t, w.y_t) @ bg.phi / bg.T
    th = model.to_theta(dict(mu=0.6, A=0.4, alpha=1.2, c=0.02, p=1.2, D=30, q=1.5, gamma=0.6))
    f0, g0 = model.nll(th, w, u_t, 3.0)
    f1, g1 = ext.objective(th, w, u_t, 3.0)
    assert f0 == pytest.approx(f1) and np.allclose(g0, g1)


def test_coulomb_gradient_matches_finite_differences(window):
    w, bg, ext = _setup(window)
    assert ext.pair_neg.any()
    u_t = bg.kernel_matrix(w.x_t, w.y_t) @ bg.phi / bg.T
    th = np.r_[model.to_theta(dict(mu=0.6, A=0.4, alpha=1.2, c=0.02, p=1.2, D=30, q=1.5, gamma=0.6)),
               np.log(0.3)]
    _, g0 = ext.objective(th, w, u_t, 3.0)
    for i in range(len(th)):
        e = np.zeros_like(th)
        e[i] = 1e-6
        fd = (ext.objective(th + e, w, u_t, 3.0)[0] - ext.objective(th - e, w, u_t, 3.0)[0]) / 2e-6
        assert abs(fd - g0[i]) < 1e-4 * max(1, abs(fd)), (i, fd, g0[i])


def test_read_ndk(tmp_path):
    rec = """PDEW 2011/05/19 20:15:22.9  39.15   29.10   7.0 5.8 5.9 TURKEY                  
C201105192015A   B:134  267  40 S:136  301  50 M: 93  137 125 CMT: 1 TRIHD:  2.2
CENTROID:      2.5 0.1  39.08 0.00   29.11 0.01  12.1  0.2 FREE S-20110916021436
25 -0.807 0.007  0.892 0.006 -0.085 0.006  0.028 0.015 -0.053 0.016 -0.217 0.005
V10   0.939  1  12  -0.128  4 102  -0.811 86 264   0.875  98 44  -96 286 46  -85
PDEW 2013/12/24 09:57:60.0  39.15   29.10   7.0 5.8 5.9 TURKEY                  
C201105192015A   B:134  267  40 S:136  301  50 M: 93  137 125 CMT: 1 TRIHD:  2.2
CENTROID:      2.5 0.1  39.08 0.00   29.11 0.01  12.1  0.2 FREE S-20110916021436
25 -0.807 0.007  0.892 0.006 -0.085 0.006  0.028 0.015 -0.053 0.016 -0.217 0.005
V10   0.939  1  12  -0.128  4 102  -0.811 86 264   0.875  98 44  -96 286 46  -85
"""
    f = tmp_path / "x.ndk"
    f.write_text(rec)
    g = coulomb.read_ndk(f)
    assert len(g) == 2 and g.loc[0, "mw"] == pytest.approx(5.89, abs=0.01)
    assert g.loc[0, "planes"][1] == (286.0, 46.0, -85.0) and g.loc[0, "c_depth_km"] == 12.1
    assert str(g.loc[1, "time"]) == "2013-12-24 09:58:00"
