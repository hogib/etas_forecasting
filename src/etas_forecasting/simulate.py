"""Synthetic ETAS catalogs, for checking that the fit recovers known parameters."""
import numpy as np

from etas_forecasting.catalog import Events


def simulate(par, mag0, b, t_end, box_xy, bg_per_day, rng, m_max=7.5):
    """Branching simulation of the model in `model`, uniform background in a box.

    Args:
        par: dict of A, alpha, c, p, D, q, gamma (mu is not used).
        mag0: Magnitude cutoff.
        b: Gutenberg-Richter b of all events, truncated at m_max.
        t_end: Days simulated, from 0.
        box_xy: (x0, x1, y0, y1) km, where background events fall.
        bg_per_day: Background events per day.
        rng: numpy Generator.

    Returns:
        Events, sorted by time, target = inside box_xy. Callers fitting a smaller
        target polygon must reset `target` to that polygon.
    """
    beta = b * np.log(10)

    def mags(n):
        u = rng.random(n)
        return mag0 - np.log(1 - u * (1 - np.exp(-beta * (m_max - mag0)))) / beta

    n0 = rng.poisson(bg_per_day * t_end)
    t = rng.uniform(0, t_end, n0)
    x = rng.uniform(box_xy[0], box_xy[1], n0)
    y = rng.uniform(box_xy[2], box_xy[3], n0)
    m = mags(n0)
    all_t, all_x, all_y, all_m = [t], [x], [y], [m]
    while len(t):
        n_kids = rng.poisson(par["A"] * np.exp(par["alpha"] * (m - mag0)))
        par_idx = np.repeat(np.arange(len(t)), n_kids)
        if not len(par_idx):
            break
        u = rng.random(len(par_idx))
        tau = par["c"] * ((1 - u) ** (1 / (1 - par["p"])) - 1)
        s = par["D"] * np.exp(par["gamma"] * (m[par_idx] - mag0))
        u = rng.random(len(par_idx))
        r = np.sqrt(s * ((1 - u) ** (1 / (1 - par["q"])) - 1))
        ang = rng.uniform(0, 2 * np.pi, len(par_idx))
        t = t[par_idx] + tau
        x = x[par_idx] + r * np.cos(ang)
        y = y[par_idx] + r * np.sin(ang)
        m = mags(len(t))
        keep = t < t_end
        t, x, y, m = t[keep], x[keep], y[keep], m[keep]
        for acc, v in ((all_t, t), (all_x, x), (all_y, y), (all_m, m)):
            acc.append(v)
    t, x, y, m = (np.concatenate(a) for a in (all_t, all_x, all_y, all_m))
    o = np.argsort(t)
    t, x, y, m = t[o], x[o], y[o], m[o]
    inside = (x >= box_xy[0]) & (x <= box_xy[1]) & (y >= box_xy[2]) & (y <= box_xy[3])
    n = len(t)
    return Events(t=t, x=x, y=y, m=m, lon=np.full(n, np.nan), lat=np.full(n, np.nan),
                  target=inside, event_id=np.arange(n), mag_type=np.full(n, "sim"))
