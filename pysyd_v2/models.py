"""
Model functions for the background (Harvey-law) fit and the Gaussian fits
used to pin down numax and dnu, plus a couple of small numerical helpers.

This is a cleaned-up version of pySYD's ``models.py`` + a couple of helpers
pulled in from ``utils.py``. The physics/numerics are unchanged from upstream
pySYD *except* where noted -- search this file for "FIXED" to see the one
place the numerics actually changed (the log-binning routine).
"""
import numpy as np
from scipy.signal import find_peaks
from astropy.timeseries import LombScargle


# ----------------------------------------------------------------------
# Background (Harvey-law) model
# ----------------------------------------------------------------------

def harvey_background(frequency, params, white_noise=None):
    """Sum of Harvey-like (granulation) components plus white noise.

    ``params`` is a flat list ``[tau_1, sigma_1, tau_2, sigma_2, ..., (white_noise)]``.
    If the list has an odd length, the last entry is the white noise term;
    otherwise ``white_noise`` must be supplied (the "fixed white noise" case).

    Same functional form as upstream pySYD's ``models.background(..., mode='regular')``:

        P(nu) = sum_i [ 4 sigma_i^2 tau_i / (1 + (2 pi tau_i nu)^2 + (2 pi tau_i nu)^4) ] + W
    """
    n_laws = len(params) // 2
    model = np.zeros_like(frequency)
    for i in range(n_laws):
        tau, sigma = params[2 * i], params[2 * i + 1]
        model += (4.0 * sigma ** 2 * tau) / (
            1.0 + (2.0 * np.pi * tau * frequency) ** 2 + (2.0 * np.pi * tau * frequency) ** 4
        )
    if len(params) % 2:
        model += params[-1]
    else:
        if white_noise is None:
            raise ValueError("white_noise must be supplied when params has an even length")
        model += white_noise
    return model


def make_harvey_function(n_laws, fixed_white_noise=None):
    """Build a ``curve_fit``-ready callable for exactly ``n_laws`` Harvey components.

    If ``fixed_white_noise`` is given, the returned function does NOT take a
    white-noise parameter (it is held fixed at that value). Otherwise white
    noise is the last free parameter.
    """
    if fixed_white_noise is not None:
        def f(frequency, *params):
            return harvey_background(frequency, list(params), white_noise=fixed_white_noise)
    else:
        def f(frequency, *params):
            return harvey_background(frequency, list(params))
    f.n_laws = n_laws
    f.n_params = n_laws * 2 + (0 if fixed_white_noise is not None else 1)
    return f


# ----------------------------------------------------------------------
# Gaussian model (used for both the numax fit and the dnu/ACF-peak fit)
# ----------------------------------------------------------------------

def gaussian(x, offset, amplitude, center, sigma):
    """Gaussian model, parametrized by SIGMA (standard deviation), not FWHM.

    .. important::
        Upstream pySYD calls this fourth parameter "FWHM" in its results
        dictionary/output CSV, but it is used here exactly as sigma is used
        in a normal Gaussian (``exp(-(x-center)^2 / (2 sigma^2))``). That is
        a real bug in upstream pySYD -- see the bug list in the accompanying
        write-up. This module names the parameter honestly; convert with
        ``fwhm_from_sigma`` below if/when you actually want the FWHM.
    """
    return offset + amplitude * np.exp(-(center - x) ** 2 / (2.0 * sigma ** 2))


SIGMA_TO_FWHM = 2.0 * np.sqrt(2.0 * np.log(2.0))  # ~2.35482


def fwhm_from_sigma(sigma):
    return SIGMA_TO_FWHM * sigma


def sigma_from_fwhm(fwhm):
    return fwhm / SIGMA_TO_FWHM


# ----------------------------------------------------------------------
# Model comparison
# ----------------------------------------------------------------------

class Likelihood:
    """AIC/BIC bookkeeping for comparing candidate background models.

    Two modes:

    - ``mode="gaussian"`` (upstream pySYD's behavior): ``log_likelihood`` is
      ``-0.5 * sum((obs - model)**2)`` -- a constant-variance, unweighted
      proxy (no ``sigma``, no per-bin point-count weighting). This matches
      upstream exactly, including upstream's own docstring admission that
      it's a placeholder ("until we figure out a better method"). Kept here
      *specifically* so you can switch back to it for apples-to-apples
      benchmarking against original pySYD -- see ``Config.likelihood``.
    - ``mode="chi2"`` (default here): proper negative log-likelihood for
      power-spectrum bins under chi-square(2 dof)/exponential noise, using
      ``n_points_per_bin`` to correctly weight bins that average over
      different numbers of raw points. This is what you'd want if you
      believe (correctly) that power-spectrum noise is not Gaussian.
    """

    def __init__(self, observed, model, n_params, mode="chi2", n_points_per_bin=None):
        self.observed = np.asarray(observed)
        self.model = np.asarray(model)
        self.n_params = n_params
        self.mode = mode
        self.n_points_per_bin = np.ones_like(self.observed) if n_points_per_bin is None else np.asarray(n_points_per_bin)

    def log_likelihood(self):
        if self.mode == "gaussian":
            return -0.5 * np.sum((self.observed - self.model) ** 2)
        elif self.mode == "chi2":
            return -chi2_2dof_nll(self.observed, self.model, self.n_points_per_bin)
        raise ValueError("mode must be 'gaussian' or 'chi2'")

    def aic(self):
        ll = self.log_likelihood()
        n = len(self.observed)
        return (-2.0 * ll) / n + (2.0 * self.n_params) / n

    def bic(self):
        ll = self.log_likelihood()
        n = len(self.observed)
        return -2.0 * ll + self.n_params * np.log(n)


def chi2_2dof_nll(observed, model, n_points_per_bin=None):
    """Negative log-likelihood of power-spectrum bin values under chi-square
    (2 dof) / exponential noise -- i.e. each raw (unbinned) periodogram point
    is ``~ Exponential(mean=model)``.

    If ``observed`` are raw, unbinned points, leave ``n_points_per_bin=None``
    (equivalent to 1 everywhere):
        NLL = sum(log(model) + observed/model)

    If each ``observed`` value is itself the *mean* of ``n_i`` raw points
    averaged into a bin (as pySYD's binned "green points" are), the mean of
    n iid Exponential(mean=S) draws is Gamma(shape=n, scale=S/n). Dropping
    the additive terms that don't depend on the model (log(Gamma(n)) etc.),
    the NLL reduces to the same form weighted by n_i:
        NLL = sum(n_i * (log(model) + observed/model))
    """
    model = np.clip(np.asarray(model, dtype=float), 1e-12, None)
    n = np.ones_like(model) if n_points_per_bin is None else np.asarray(n_points_per_bin, dtype=float)
    return np.sum(n * (np.log(model) + np.asarray(observed) / model))


# ----------------------------------------------------------------------
# Small numerical helpers
# ----------------------------------------------------------------------

def delta_nu(numax):
    """Scaling-relation estimate of dnu from numax (same relation as upstream)."""
    ## COURT NOTE: add a citation for this
    return 0.22 * (numax ** 0.797)


def bin_data(x, y, width, log=False, mode="mean"):
    """Bin (x, y) into windows of ``width`` (linear or log-spaced).
    Returns (bin_x, bin_y, bin_err, bin_n) -- bin_n is the raw point count
    per bin, needed to correctly weight the chi-square(2 dof) likelihood.

    FIXED vs. upstream: the log-spaced branch in pySYD's ``utils._bin_data``
    computed ``np.logspace(mi, mi + (n+1)*width, n)`` -- an off-by-one that
    stretches the bin edges past ``max(x)`` and makes the realized log-bin
    width systematically larger than the ``width`` you asked for (worse for
    small numbers of bins, i.e. exactly the narrow-frequency-range case for
    red giants). This version spaces bins evenly from ``log10(min(x))`` to
    ``log10(max(x))`` using the requested step size.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    if log:
        lo, hi = np.log10(x.min()), np.log10(x.max())
        n_bins = max(int(np.ceil((hi - lo) / width)), 1)
        edges = np.logspace(lo, hi, n_bins + 1)
    else:
        edges = np.arange(x.min(), x.max() + width, width)
    idx = np.digitize(x, edges)
    bin_x, bin_y, bin_err, bin_n = [], [], [], []
    for i in range(1, len(edges)):
        sel = idx == i
        if not np.any(sel):
            continue
        if mode == "mean":
            bin_x.append(x[sel].mean())
            bin_y.append(y[sel].mean())
        elif mode == "median":
            bin_x.append(np.median(x[sel]))
            bin_y.append(np.median(y[sel]))
        else:
            raise ValueError("mode must be 'mean' or 'median'")
        n = sel.sum()
        bin_err.append(y[sel].std() / np.sqrt(n) if n > 1 else y[sel].std())
        bin_n.append(n)
    return np.array(bin_x), np.array(bin_y), np.array(bin_err), np.array(bin_n)


def top_n_peaks(x, y, n_peaks, min_separation=None, weight_center=None, weight_frac=0.35):
    """Return the x, y of the ``n_peaks`` highest local maxima in y, plus the weighted curve.

    If ``weight_center`` is given, peaks are ranked after multiplying y by a
    Gaussian centered on ``weight_center`` (used to bias the ACF peak search
    toward the expected dnu instead of picking a harmonic).

    Returns ``(peak_x, peak_y, weighted)``: the local maxima are found on ``weighted``
    (so their x positions are maxima of the weighted curve), but ``peak_y`` is the
    unweighted value of y at those positions. ``weighted`` is returned for plotting.
    """
    x, y = np.asarray(x), np.asarray(y)
    weighted = np.copy(y)
    if weight_center is not None:
        sigma = weight_frac * weight_center / SIGMA_TO_FWHM
        weighted = y * np.exp(-(x - weight_center) ** 2 / (2 * sigma ** 2))
    kwargs = {"distance": min_separation} if min_separation and min_separation >= 1.0 else {}
    peak_idx, _ = find_peaks(weighted, **kwargs)
    if len(peak_idx) == 0: 
        return np.array([]), np.array([]), weighted
    order = np.argsort(y[peak_idx])[::-1][:n_peaks]
    return x[peak_idx][order], y[peak_idx][order], weighted


# ----------------------------------------------------------------------
# PSD calculation (psd_method="tobs"): amplitude spectrum -> PSD via the
# effective observing time Tobs from the spectral window.
# The old Parseval-normalized version is kept, unchanged, in Star.load()
# under psd_method="parseval" (v1 behavior, for legacy/benchmark runs).
# ----------------------------------------------------------------------
CD_TO_UHZ = 1e6 / 86400.0   # cycles/day -> muHz


def calc_lomb_scargle(t, y, fmin=None, fmax=None, oversample=10):
    """
    Compute the Lomb-Scargle amplitude spectrum.

    Parameters
    ----------
    t : array_like
        Time array (in days)
    y : array_like
        Flux (normalized)
    fmin : float or None
        Minimum frequency [in c/d]; if None, defaults to 1 / baseline
    fmax : float or None
        Maximum frequency [in c/d]; if None, defaults to Nyquist frequency
    oversample : int
        Frequency oversampling factor

    Returns
    -------
    freq : ndarray
        Frequencies (muHz or c/d)
    amp : ndarray
        Amplitude spectrum (same units as input y)
    """
    t = np.asarray(t)
    y = y - np.mean(y)

    baseline = t.max() - t.min()
    df = 1.0 / baseline
    res = np.median(np.diff(t))
    nyquist = 0.5 / res

    if fmin is None:
        fmin = df
    if fmax is None:
        fmax = nyquist

    freq_cd = np.arange(fmin, fmax, df / oversample)

    ls = LombScargle(t, y)
    power = ls.power(freq_cd, normalization='psd', method='fast')

    # Drop invalid (negative) powers
    valid_mask = power >= 0
    freq_cd = freq_cd[valid_mask]
    power = power[valid_mask]

    amp = np.sqrt(power) * np.sqrt(4.0 / len(t))

    return freq_cd * CD_TO_UHZ, amp


def spectral_window(t, fmax=None, oversample=1):
    """
    Compute the spectral window and effective observation time Tobs.

    Parameters
    ----------
    t : array
        Time array (in days)
    fmax : float or None
        Maximum frequency [in c/d]; if None, defaults to the median-cadence Nyquist.
        Use the same value as in calc_lomb_scargle so the two grids match.
    oversample : int
        Oversampling factor for frequency grid

    Returns
    -------
    freq : array
        Frequency array (muHz or c/d)
    window : array
        Spectral window power (dimensionless)
        the true spectral window should be normalized by Tobs
    Tobs : float
        Effective observing time (in days)
    """
    df = 1.0 / (t.max() - t.min())
    res = np.median(np.diff(t))
    nyquist = fmax if fmax is not None else 0.5 / res
    freq_cd = np.arange(df, nyquist, df / oversample)

    nu = 0.5 * (df + nyquist)
    model = LombScargle(t, np.sin(2 * np.pi * nu * t))
    power = model.power(freq_cd, normalization="psd")
    power /= len(t)
    power *= 4.0

    delta_freq = np.median(np.diff(freq_cd))
    Tobs = 1.0 / np.sum(delta_freq * power)

    return freq_cd * CD_TO_UHZ, power, Tobs


# ----------------------------------------------------------------------
# Masks, limits and ACF helpers (each is used in several places in pipeline.py)
# ----------------------------------------------------------------------

def in_range(x, lo, hi):
    """Boolean mask for lo <= x <= hi."""
    return (x >= lo) & (x <= hi)


def limits(lo, hi, x):
    """(lo, hi) with None replaced by the minimum / maximum of x."""
    return (lo if lo is not None else x.min()), (hi if hi is not None else x.max())


def normalize(y):
    """Scale y to the range 0-1."""
    return (y - y.min()) / (y.max() - y.min())


def autocorrelate(chunk, fft=True):
    """Autocorrelation of chunk (FFT-based by default)."""
    if fft:
        return np.real(np.fft.fft(np.fft.ifft(chunk) * np.conj(np.fft.ifft(chunk))))
    c = np.correlate(chunk - chunk.mean(), chunk - chunk.mean(), "full")
    return c[len(c) // 2 :]
