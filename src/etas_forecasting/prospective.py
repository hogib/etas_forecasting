r"""Pseudo-prospective count, likelihood and space tests inside the training years.

In the spirit of the CSEP consistency tests of gridded forecasts. The citations for the tests are
placeholders in the lab report until the papers are read in full; the methods are written out here.

Forecasts. A model fitted on [fit_start, fit_end) issues, for every day d of the scoring window
[fit_end, end), the expected number of events E_cd in each 0.5 degree cell c of labels.cells_in_box,
from the history strictly before the start of day d (a one-day forecast, updated daily; aftershocks of
events of the same day are not in it). Nothing is refitted in the scoring window. The comparison
model is the smoothed Poisson model of the template score (cli.score_cmd): every fitted event
smoothed with its background kernel and weight one, scaled to the number of fitted events, constant
in time.

Bins are cell-days. With O_cd the observed counts, N = sum O and the forecast counts taken as
independent Poisson variables (the CSEP assumption):

  N test   delta1 = P(X >= N), delta2 = P(X <= N), X ~ Poisson(sum E). A small delta1 means the
           forecast is too low, a small delta2 that it is too high.
  L test   L = sum_cd [-E_cd + O_cd log E_cd - log O_cd!]; gamma = share of simulated catalogs
           (O*_cd ~ Poisson(E_cd)) with L* <= L. A small gamma means the observed catalog is less
           likely than catalogs drawn from the forecast.
  S test   The space forecast is the sum over days per cell, scaled to the observed N:
           S_c = (sum_d E_cd) N / sum E. S = sum_c [-S_c + O_c log S_c - log O_c!]; zeta = share of
           simulated catalogs (multinomial(N, S_c / N) over cells) with S* <= S.
  T test   Paired comparison of forecasts A and B on the observed events:
           I = (1/N) sum_i log(E^A_i / E^B_i) - (sum E^A - sum E^B) / N, with E_i the forecast of
           the cell-day of event i; T = I / (s / sqrt N), s the standard deviation of the log ratios.
           I > 0 favours A, in nats per event.

Continuous score (the template). The point-process log-likelihood of the scoring window with the
actual history (as cli.score_cmd), and its gain per event over the smoothed Poisson model.
"""
import numpy as np
from scipy.special import gammaln
from scipy.stats import poisson

N_SIM = 1000


def n_test(O, E):
    n, nf = int(O.sum()), float(E.sum())
    return {"observed": n, "forecast": nf, "delta1": float(poisson.sf(n - 1, nf)),
            "delta2": float(poisson.cdf(n, nf))}


def _loglik(O, E):
    pos = E > 0
    return float(np.sum(np.where(pos, -E + O * np.log(np.where(pos, E, 1.0)), 0.0)
                        - gammaln(O + 1.0)))


def l_test(O, E, rng, n_sim=N_SIM):
    L = _loglik(O, E)
    sims = np.array([_loglik(rng.poisson(E), E) for _ in range(n_sim)])
    return {"loglik": L, "gamma": float(np.mean(sims <= L)), "sim_median": float(np.median(sims)),
            "sim_q025": float(np.quantile(sims, 0.025))}


def s_test(O, E, rng, n_sim=N_SIM):
    n = int(O.sum())
    Oc, Ec = O.sum(1), E.sum(1)
    S = Ec * n / Ec.sum()
    obs = _loglik(Oc, S)
    p = S / S.sum()
    sims = np.array([_loglik(rng.multinomial(n, p), S) for _ in range(n_sim)])
    return {"loglik": obs, "zeta": float(np.mean(sims <= obs)), "sim_median": float(np.median(sims))}


def t_test(O, EA, EB):
    """Paired information gain of A over B per event on the cell-days of the observed events."""
    idx = np.nonzero(O)
    reps = O[idx].astype(int)
    lr = np.repeat(np.log(EA[idx]) - np.log(EB[idx]), reps)
    n = len(lr)
    ig = lr.mean() - (EA.sum() - EB.sum()) / n
    s = lr.std(ddof=1)
    se = s / np.sqrt(n)
    return {"n": n, "info_gain_per_event": float(ig), "sd_log_ratio": float(s),
            "t": float(ig / se) if se > 0 else float("nan"),
            "ci95": [float(ig - 1.96 * se), float(ig + 1.96 * se)]}


def all_tests(O, E, rng, n_sim=N_SIM):
    return {"N": n_test(O, E), "L": l_test(O, E, rng, n_sim), "S": s_test(O, E, rng, n_sim)}
