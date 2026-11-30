"""Projection, the target polygon, and the kernel mass that falls inside it."""
import numpy as np
from matplotlib.path import Path as MplPath

from etas_forecasting import protocol

R_EARTH = 6371.0


def project(lon, lat, center=protocol.PROJ_CENTER):
    """Azimuthal equidistant projection to km around `center` (lat, lon).

    Distances from the centre are exact; elsewhere the error over the study
    area (about 1,000 km from the centre at most) is under 2%.
    """
    lat0, lon0 = np.radians(center[0]), np.radians(center[1])
    lam, phi = np.radians(np.asarray(lon, float)), np.radians(np.asarray(lat, float))
    cosc = np.sin(lat0) * np.sin(phi) + np.cos(lat0) * np.cos(phi) * np.cos(lam - lon0)
    c = np.arccos(np.clip(cosc, -1, 1))
    k = np.where(c > 1e-12, c / np.sin(np.maximum(c, 1e-12)), 1.0)
    x = R_EARTH * k * np.cos(phi) * np.sin(lam - lon0)
    y = R_EARTH * k * (np.cos(lat0) * np.sin(phi) - np.sin(lat0) * np.cos(phi) * np.cos(lam - lon0))
    return x, y


def box_ring(box, step=0.1):
    """Closed lon/lat ring of a box, densified so it stays a box after projection."""
    lo0, lo1, la0, la1 = box
    n_lo = int(round((lo1 - lo0) / step)) + 1
    n_la = int(round((la1 - la0) / step)) + 1
    lons = np.linspace(lo0, lo1, n_lo)
    lats = np.linspace(la0, la1, n_la)
    ring = np.concatenate([
        np.c_[lons, np.full(n_lo, la0)],
        np.c_[np.full(n_la, lo1), lats][1:],
        np.c_[lons[::-1], np.full(n_lo, la1)][1:],
        np.c_[np.full(n_la, lo0), lats[::-1]][1:],
    ])
    return ring


class Region:
    """A polygon in projected km, with ray geometry for kernel-mass integrals."""

    def __init__(self, ring_lonlat):
        ring = np.asarray(ring_lonlat, float)
        if not np.allclose(ring[0], ring[-1]):
            ring = np.vstack([ring, ring[:1]])
        self.ring_lonlat = ring
        x, y = project(ring[:, 0], ring[:, 1])
        self.xy = np.c_[x, y]
        self.path = MplPath(self.xy)
        self.area = 0.5 * abs(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]))

    @classmethod
    def box(cls, box):
        return cls(box_ring(box))

    def contains(self, x, y):
        return self.path.contains_points(np.c_[x, y])

    def ray_segments(self, x, y, n_theta=72, k_max=7, chunk=200):
        """Radial segments of each ray from each point that lie inside the polygon.

        For a radially symmetric kernel centred at a point, the mass inside the
        polygon is the mean over directions of the radial mass over these
        segments.

        Args:
            x, y: Points (km).
            n_theta: Directions, evenly spaced.
            k_max: Boundary crossings kept per ray (odd). A ray crossing a box
                crosses at most once from inside and twice from outside.
            chunk: Points per vectorised block.

        Returns:
            (start, end), arrays of shape (n_points, n_theta, (k_max + 1) // 2)
            of radii (km). Unused segments are (inf, inf).
        """
        x, y = np.asarray(x, float), np.asarray(y, float)
        th = (np.arange(n_theta) + 0.5) * 2 * np.pi / n_theta
        dx, dy = np.cos(th), np.sin(th)
        a, b = self.xy[:-1], self.xy[1:]
        ex, ey = b[:, 0] - a[:, 0], b[:, 1] - a[:, 1]
        inside = self.contains(x, y)
        n_seg = (k_max + 1) // 2
        start = np.full((len(x), n_theta, n_seg), np.inf)
        end = np.full((len(x), n_theta, n_seg), np.inf)
        for s0 in range(0, len(x), chunk):
            px, py = x[s0:s0 + chunk, None, None], y[s0:s0 + chunk, None, None]
            ddx, ddy = dx[None, :, None], dy[None, :, None]
            den = ddx * ey[None, None, :] - ddy * ex[None, None, :]
            apx, apy = a[None, None, :, 0] - px, a[None, None, :, 1] - py
            with np.errstate(divide="ignore", invalid="ignore"):
                s = (apx * ey[None, None, :] - apy * ex[None, None, :]) / den
                u = (apx * ddy - apy * ddx) / den
            ok = (np.abs(den) > 1e-12) & (s > 0) & (u >= 0) & (u < 1)
            s = np.where(ok, s, np.inf)
            s = np.sort(s, axis=-1)[..., :k_max]
            ins = inside[s0:s0 + chunk, None, None]
            zeros = np.zeros(s.shape[:-1] + (1,))
            infs = np.full(s.shape[:-1] + (1,), np.inf)
            bnd = np.where(ins, np.concatenate([zeros, s], -1), np.concatenate([s, infs], -1))
            start[s0:s0 + chunk] = bnd[..., 0::2]
            end[s0:s0 + chunk] = bnd[..., 1::2]
        return start, end


def gaussian_mass(start, end, d):
    """Mass of an isotropic 2-D Gaussian (sd `d` per point) inside the polygon."""
    d2 = (2 * d ** 2)[:, None, None]
    tail = lambda r: np.where(np.isinf(r), 0.0, np.exp(-np.where(np.isinf(r), 0, r) ** 2 / d2))
    return (tail(start) - tail(end)).sum(-1).mean(-1)
