"""
A simplified rewrite of pySYD's core pipeline.
"""
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, minimize
from scipy.interpolate import InterpolatedUnivariateSpline
from astropy.timeseries import LombScargle
from astropy.convolution import Box1DKernel, Gaussian1DKernel, convolve

from . import models

# ----------------------------------------------------------------------
# Solar reference values
# ----------------------------------------------------------------------
NUMAX_SUN = 3090.0        # muHz
WIDTH_SUN = 1300.0        # muHz, width of the oscillation excess envelope
TAU_SUN_SINGLE = np.array([3.8e6, 2.5e5, 1.5e5, 1.0e5, 230.0, 70.0])  # seconds
EDGE_FRAC = 0.1   # a numax estimate within this fraction of the excess window's width from an edge counts as 'at the edge'


@dataclass
class Config:
    star: str
    inpdir: str = "data"
    outdir: str = "results"

    # LC and PSD management (module 0)
    nyquist_frequency: float = None # overrides cadence calculation
    oversampling_factor: int = 1
    cache_PSD: bool = False

    # numax initial estimate (module 1)
    numax: float = None            # provide to skip module 1 entirely
    lower_ex: float = None         # --lx  
    upper_ex: float = None         # --ux
    # binning: float = 0.005         # --bin (log-space bin width for the numax-estimate module ONLY)
    bin_mode: str = "mean"         # --bm
    smooth_width: float = 20.0     # --sw  (only used in module 1; see write-up -- NOT the background-panel smoothing)
    n_trials: int = 3              # --trials
    step: float = 0.25             # --step

    # background fit (module 2)
    lower_bg: float = None         # --lb 
    upper_bg: float = None         # --ub
    ## Courtney: check below
    ind_width: float = 0.03#1.0    # --iw  (changed since its now log instead of linear)
    n_rms: int = 20                # --rms
    n_laws: int = None             # --laws/--nlaws
    fix_wn: bool = False           # --wn
    metric: str = "bic"            # --metric
    likelihood: str = "chi2"       # --likelihood {chi2,gaussian}; "gaussian" reproduces upstream pySYD's
                                    # (weighted-least-squares fit + unweighted-SSE model selection) for benchmarking
    # box_filter: float = 1.0        # --bf  (smoothing for the RED line in the background panel)
    max_laws_auto: int = 3         # cap on auto-selected (not user-forced) number of Harvey laws

    # global fit (module 3)
    dnu: float = None
    lower_ps: float = None         # --lp
    upper_ps: float = None         # --up
    ex_width: float = 1.0          # --ew
    sm_par: float = None           # --sm
    smooth_ps: float = 0.05 #2.5         # --sp 
    fft: bool = True
    threshold: float = 1.0         # --thresh, fraction of ACF-peak FWHM used for the dnu cutout window
    n_peaks: int = 5               # --peak
    weight_dnu: bool = False

    # echelle
    smooth_ech: float = 0.03
    # nox: int = None
    norders: int = 7
    # npb: int = 10
    clip_value: float = 3.0

    # uncertainties
    mc_iter: int = 1               # --mc; 1 = no uncertainties
    seed: int = None

    # housekeeping
    save: bool = True
    overwrite: bool = False
    verbose: bool = True
    show: bool = False
    debug: bool = False # implies verbose

    numax_method: str = "nusyd"
    # nusyd_pmin: float = 5 #muhz # made to lower_ex
    # nusyd_iters: int = 3 # same as n_trials
    # nusyd_calibrate: bool = True # dropped
    refine_iters: int = 1

    # how the PSD is computed from a light curve (not used if a PS file is given)
    #   "tobs"     : amplitude spectrum -> PSD = amp^2 * Tobs (spectral-window effective obs. time)
    #   "parseval" : v1 behavior (Parseval-normalized periodogram; keeps the v1 max-frequency unit bug)
    psd_method: str = "tobs"

    def __post_init__(self):
        if self.psd_method not in ("tobs", "parseval"):
            raise ValueError(f"psd_method must be 'tobs' or 'parseval', got {self.psd_method!r}")
        if self.n_laws is not None and not (0 <= self.n_laws <= len(TAU_SUN_SINGLE)):
            raise ValueError(f"--nlaws must be between 0 and {len(TAU_SUN_SINGLE)}, got {self.n_laws}")
        if self.debug and not self.verbose:
            print("WARNING: --debug set without --verbose. enabling verbose output.")
            self.verbose = True

PRESETS = {
    "dwarf": {},
    "giant": {
        "lower_ex": 1.0,
        "lower_bg": 1.0,
        # "smooth_ps": 0.5,
        "smooth_width": 5.0,
        "numax_method": "nusyd",
        # "ind_width": ...,
    },
}

class Star:
    """Call ``.run()``"""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.name = cfg.star
        self.results = {}
        self.plot_data = {}
        self.history = []   # one snapshot per pass of (fit_background -> fit_global), for the iteration plot

    # # automatically runs after __init__
    # def __post_init__(self):
    #     if cfg.n_laws is not None and not (0 <= cfg.n_laws <= len(TAU_SUN_SINGLE)):
    #         raise ValueError(f"--nlaws must be between 0 and {len(TAU_SUN_SINGLE)}, got {cfg.n_laws}")

    #     # check for debug and verbose
    #     if self.debug and not self.verbose:
    #         print("WARNING: --debug set without --verbose. enabling verbose output.")
    #         self.verbose = True

    # Can use these later after potentially cleaning up the code a bit
    # def _log(self, msg):
    #     """Normal user-facing message -- prints under --verbose."""
    #     if self.cfg.verbose:
    #         print(msg)

    # def _debug(self, msg):
    #     """Internal diagnostic -- only prints under --debug."""
    #     if self.cfg.debug:
    #         print(f"[debug] {msg}")

    # ------------------------------------------------------------------
    # 0. data loading
    # ------------------------------------------------------------------
    def load(self):
        cfg = self.cfg
        ps_path = Path(cfg.inpdir) / f"{self.name}_PS.txt"
        lc_path = Path(cfg.inpdir) / f"{self.name}_LC.txt"

        if not ps_path.exists() and not lc_path.exists():
            print(f"No {self.name}_PS.txt or {self.name}_LC.txt found in {cfg.inpdir}/, trying .csv")
            ps_path = Path(cfg.inpdir) / f"{self.name}_PS.csv"
            lc_path = Path(cfg.inpdir) / f"{self.name}_LC.csv"

        # if no files, throw error
        if not ps_path.exists() and not lc_path.exists():
            raise FileNotFoundError(
                f"No {self.name}_PS.csv or {self.name}_LC.csv found in {cfg.inpdir}/"
            )

        if cfg.debug:
            if lc_path.exists() and ps_path.exists():
                print('Both LC and PSD are provided.')
                print('LC used for nyquist and baseline, PSD used for PSD.')


        self.nyquist = None
        self.baseline = None
        self.tobs = None   # effective observing time [days], set when the PSD is computed (psd_method='tobs')
        if lc_path.exists():
            time, flux = _load_two_columns(lc_path)
            time = time - time.min() # in the case of jd
            # cadence_diffs = np.diff(time) # days
            # cadence = np.median(cadence_diffs) # days
            # if cadence_diffs.std() / cadence > 0.1:  # check if the spread is bigger than 10%
            #     # if cfg.debug: # this should probably always print as a warning
            #     print(f"WARNING: time sampling is not uniform (cadence std/median = "
            #             f"{cadence_diffs.std()/cadence:.2f}). Nyquist/aliasing assumptions below "
            #             f"may not hold -- check for multi-sector/mixed-cadence data.")
            cadence_diffs = np.diff(time) # days
            cadence = np.median(cadence_diffs) # days
            # local cadence = median of blocks of 100 time steps (gaps and dropped cadences barely move a block median)
            nblock = len(cadence_diffs) // 100
            if nblock > 1:
                local = np.median(cadence_diffs[:nblock * 100].reshape(nblock, 100), axis=1)
                off = np.abs(local / cadence - 1) > 0.2         # blocks more than 20% away from the median cadence
                if off.mean() > 0.05:                           # and they make up more than 5% of the light curve
                    # if cfg.debug: # this should probably always print as a warning
                    print(f"WARNING: the cadence is not constant ({100 * off.mean():.0f}% of the light curve differs by more than 20% "
                          f"from the median of {cadence * 1440:.1f} min; local cadences range {local.min() * 1440:.1f}-{local.max() * 1440:.1f} min). "
                          f"Nyquist/aliasing assumptions below may not hold -- check for multi-sector/mixed-cadence data.")
            # calculate cadence normally - warning above doesn't exit
            cadence = np.median(np.diff(time)) * 86400.0  # seconds
            self.nyquist = 1e6 / (2.0 * cadence)
            nyq_median = self.nyquist                 # median-cadence value, kept for the check below
            self.baseline = (time.max() - time.min()) * 86400.0
        if cfg.nyquist_frequency is not None:        # overrides the above calculation
            if lc_path.exists() and cfg.nyquist_frequency > 1.01 * nyq_median:
                print(f"WARNING: --fnyq ({cfg.nyquist_frequency:.1f} muHz) is above the median-cadence Nyquist "
                      f"({nyq_median:.1f} muHz). The spectral window can then include aliases, which makes Tobs too "
                      f"small and the PSD too low (up to ~2x). Provide your own PSD if you need a specific normalization.")
            self.nyquist = cfg.nyquist_frequency

        if ps_path.exists():
            freq, power = _load_two_columns(ps_path)
            if cfg.oversampling_factor == 1:
                if cfg.debug:
                    print('PSD input assuming critical sampling.')
        else:
            if cfg.psd_method == "tobs":
                # amplitude spectrum -> PSD = amp^2 * Tobs, with Tobs from the spectral window
                # (effective observing time; handles gaps / non-uniform sampling).
                # flux is assumed fractional (x1e6 -> ppm), same convention as the v1 var(flux*1e6) below.
                of = cfg.oversampling_factor
                fmax = self.nyquist / models.CD_TO_UHZ     # muHz -> c/d (the function takes fmin/fmax in c/d)
                freq, amp = models.calc_lomb_scargle(time, flux * 1e6, fmax=fmax, oversample=of)
                _, _, tobs = models.spectral_window(time, fmax=fmax, oversample=1)   # Tobs is in days; same fmax as the PSD
                self.tobs = tobs
                power = amp ** 2 * (tobs * 86400.0 * 1e-6)        # ppm^2 / muHz  (Tobs: days -> muHz^-1)
                # calc_lomb_scargle drops negative powers; that would break the grid / critical-sampling slice
                df_cd = 1.0 / (time.max() - time.min())
                n_expected = len(np.arange(df_cd, fmax, df_cd / of))
                if len(freq) != n_expected:
                    print(f"WARNING: {n_expected - len(freq)} invalid (negative-power) frequency point(s) were dropped "
                          f"from the PSD; the frequency grid is no longer uniform.")
            else:
                # LEGACY (psd_method="parseval"): v1 calculation, kept unchanged
                freq_hz, sc = LombScargle(time, flux).autopower(method="fast", 
                        samples_per_peak=cfg.oversampling_factor, maximum_frequency=self.nyquist)
                freq = freq_hz * (1e6 / 86400.0) # convert to muhz
                power = 4.0 * sc * np.var(flux * 1e6) / (np.sum(sc) * (freq[1] - freq[0]))
            # cfg.oversampling_factor = 5
            if cfg.cache_PSD:
                _save_two_columns(freq, power, Path(cfg.inpdir) / f"{self.name}_PS.txt", cfg.overwrite)

        # drop nan/inf and zero frequency
        good = np.isfinite(freq) & np.isfinite(power) & (freq > 0)
        freq = freq[good]
        power = power[good]

        if cfg.oversampling_factor == 1:
            self.freq_os = freq
            self.pow_os = power
            self.freq_cs = freq
            self.pow_cs = power
        else: # create a critically sampled psd by slicing
            self.freq_os = freq
            self.pow_os = power
            of = cfg.oversampling_factor
            # "tobs" grid starts at exactly 1/T (multiples of 1/T every `of` points -> [::of]);
            # the legacy autopower grid starts at ~0.5/(T*of), hence the old [of-1::of]
            start = 0 if cfg.psd_method == "tobs" else of - 1
            self.freq_cs = self.freq_os[start::of]
            self.pow_cs = self.pow_os[start::of]
        # self.freq_os, self.pow_os = freq[good], power[good]
        # of = cfg.oversampling_factor
        # self.freq_cs = self.freq_os[of - 1 :: of]
        # self.pow_cs = self.pow_os[of - 1 :: of]
        if self.baseline is None:
            self.baseline = 1.0 / ((self.freq_cs[1] - self.freq_cs[0]) * 1e-6)
        if cfg.verbose:
            print(f"# {self.name}: PS loaded, {len(self.freq_os)} points, "
                  f"oversampling factor {cfg.oversampling_factor}, resolution {self.freq_os[1]-self.freq_os[0]:.5f} muHz"
                  + (f", Tobs = {self.tobs:.1f} d (baseline {self.baseline/86400.0:.1f} d)" if self.tobs is not None else ""))

    # ------------------------------------------------------------------
    # 1. initial numax estimate (skipped if cfg.numax is given)
    # ------------------------------------------------------------------

    def estimate_numax(self):
        cfg = self.cfg
        if cfg.numax is not None:
            if cfg.verbose:
                print('Numax guess given, skipping intial estimation.')
            self.numax0 = cfg.numax
            return
        if cfg.numax_method == "nusyd":
            self._estimate_numax_nusyd()
        elif cfg.numax_method == "acf":
            self._estimate_numax_acf()
        else:
            raise ValueError("cfg.numax_method must be 'acf' or 'nusyd'")
        self.initial_numax = self.numax0

    def _estimate_numax_acf(self):
        cfg = self.cfg
        # check if the user input a numax estimate, and skip
        # if cfg.numax is not None:
        #     if cfg.verbose:
        #         print('Numax guess given, skipping intial estimation.')
        #     self.numax0 = cfg.numax
        #     return

        # apply limits to the frequencies provided by user to calculate over
        freq, power = self.freq_os, self.pow_os # court - why do we always rename these variables
        lower_bound, upper_bound = models.limits(cfg.lower_ex, cfg.upper_ex, freq)
        # if self.nyquist is not None: # FLAG FOR POTENTIAL REMOVAL ?
        #     upper_bound = min(upper_bound, self.nyquist)
        mask = models.in_range(freq, lower_bound, upper_bound)
        freq, power = freq[mask], power[mask] 

        # bin the power in log space, cfg.binning and cfg.bin_mode only used in this module
        # bin_freq, bin_pow, _, _ = models.bin_data(freq, power, cfg.binning, log=True, mode=cfg.bin_mode)
        # smooth the power for crude bg fit
        smooth_freq, smooth_pow, _, _ = models.bin_data(freq, power, cfg.smooth_width, log=False)
        if freq.min() < cfg.smooth_width:
            keep = smooth_freq >= cfg.smooth_width
            smooth_freq, smooth_pow = smooth_freq[keep], smooth_pow[keep]
        spline = InterpolatedUnivariateSpline(smooth_freq, smooth_pow, k=1)
        crude_bgcorr = power / spline(freq)

        ## COURT NOTE: BELOW IS ARBITRARY, SHOULD BE DEFINED PHYSICALLY ##
        # regime for trial "box" sizes used by the collapsed ACF search
        if (self.nyquist is not None and self.nyquist <= 300.0) or freq.max() < 300.0:
            boxes = np.logspace(np.log10(0.5), np.log10(25.0), cfg.n_trials)
        else:
            boxes = np.logspace(np.log10(50.0), np.log10(500.0), cfg.n_trials)


        resolution = self.freq_os[1] - self.freq_os[0]
        trials = []
        for box in boxes:
            subset = int(np.ceil(box / resolution))
            step = int(np.ceil(box * cfg.step / resolution))
            centers, metric = [], []
            start = 0
            while start + subset <= len(freq):
                chunk = crude_bgcorr[start : start + subset]
                acf = models.autocorrelate(chunk)
                metric.append(np.sum(np.abs(acf - acf.mean())))
                centers.append(freq[start : start + subset].mean())
                start += step
            if len(metric) < 5:
                continue
            metric = models.normalize(np.array(metric))
            centers = np.array(centers)
            i0 = np.argmax(metric)
            try:
                guess = [np.median(metric), 1.0 - np.median(metric), centers[i0],
                         WIDTH_SUN * (centers[i0] / NUMAX_SUN)]
                popt, _ = curve_fit(models.gaussian, centers, metric, p0=guess, maxfev=5000,
                                     bounds=((-np.inf, -np.inf, 1, -np.inf), (np.inf, np.inf, np.inf, np.inf)))
                snr = min(models.gaussian(popt[2], *popt) / abs(popt[0]), 100.0)
                trials.append({"numax": popt[2], "snr": snr, "centers": centers, "metric": metric, "fit": popt})
            except RuntimeError:
                continue

        if not trials:
            raise RuntimeError(
                "Could not find a convincing power excess. Try adjusting --lx/--ux, "
                "--bin, or provide --numax directly."
            )
        best = max(trials, key=lambda t: t["snr"])
        self.numax0 = best["numax"]
        self.numax_trials = trials
        self.plot_data["numax_estimate"] = {"freq": freq, "crude_bgcorr": crude_bgcorr, "best": best}
        if cfg.verbose:
            print(f"# numax estimate: {self.numax0:.2f} muHz (S/N={best['snr']:.1f}, "
                  f"from {len(trials)}/{cfg.n_trials} trials)")

    def _estimate_numax_nusyd(self):
        """nuSYD (Sreenivas+2024, MNRAS 530, 3477) for numax estimation"""
        from scipy.ndimage import gaussian_filter1d
        cfg = self.cfg
        freq, power = self.freq_os, self.pow_os
        nyq = self.nyquist if self.nyquist is not None else freq.max()
        inband = freq <= nyq                      # nuSYD (noise region, apodization) is only defined up to Nyquist
        freq, power = freq[inband], power[inband]
        res = freq[1] - freq[0]
        hi_noise = freq >= 0.97 * nyq
        if not hi_noise.any():                    # spectrum stops short of 0.97*Nyquist
            hi_noise = freq >= 0.97 * freq.max()
            if cfg.verbose:
                print(f"WARNING: PSD ends at {freq.max():.1f} muHz, below 0.97*Nyquist ({0.97*nyq:.1f}); "
                      f"white noise taken from the top 3% of the spectrum instead.")
        lower_bound, upper_bound = models.limits(cfg.lower_ex, cfg.upper_ex, freq)

        # (ii) crude numax from mean power level (eq. 1; calibrated on Kepler LC, Nyq=283 muHz)
        p_stellar = power[models.in_range(freq, lower_bound, nyq)].mean() - power[hi_noise].mean()
        if p_stellar <= 0:
            raise RuntimeError("nuSYD: mean stellar power <= 0, cannot make initial numax.")
        x = np.log10(p_stellar)
        numax = min(10 ** (3.08 - 0.0824 * x - 0.115 * x ** 2), nyq)

        for it in range(cfg.n_trials):
            # (iii) white noise: high-freq region, or 0.6-0.7 numax if numax > 0.9 Nyquist
            if numax < 0.9 * nyq:
                noise = power[hi_noise].mean()
            else:
                noise = power[models.in_range(freq, 0.6 * numax, 0.7 * numax)].mean()
            ps = power - noise
            if it == cfg.n_trials - 1:   # apodization correction, final iteration only
                ps = ps / np.sinc(0.5 * freq / nyq) ** 2   # np.sinc(x)=sin(pi x)/(pi x)
            # (iv) remove granulation slope: divide by (nu/numax)^-2
            ps = ps * (freq / numax) ** 2
            # (v) Gaussian smoothing, FWHM = 2*dnu, dnu = 0.26 numax^0.772
            dnu = 0.26 * numax ** 0.772
            sigma_bins = (2.5 * dnu / models.SIGMA_TO_FWHM) / res
            smooth = gaussian_filter1d(ps, sigma_bins, mode="nearest")
            win = np.where(models.in_range(freq, max(0.5 * numax, lower_bound), min(2.0 * numax, upper_bound)))[0]
            if len(win) == 0:
                raise RuntimeError("nuSYD: the search window (0.5-2x the current numax, limited by --lx/--ux) is empty. Check --lx/--ux.")
            ipk = win[np.argmax(smooth[win])]
            numax = freq[ipk]

        # width W between half-power points of the envelope (linear interpolation)
        half = smooth[ipk] / 2.0
        below = np.where(smooth < half)[0]
        lo_i, hi_i = below[below < ipk], below[below > ipk]
        f_lo = np.interp(half, smooth[lo_i[-1]:lo_i[-1] + 2], freq[lo_i[-1]:lo_i[-1] + 2]) if len(lo_i) else freq[0]
        f_hi = np.interp(half, smooth[hi_i[0] - 1:hi_i[0] + 1][::-1], freq[hi_i[0] - 1:hi_i[0] + 1][::-1]) if len(hi_i) else freq[-1]
        W = f_hi - f_lo

        # bias from the slope division (eq. 2), sigma_Gauss from W (Sect. 3.1)
        sigma_g = 0.248 * W ** 1.08
        numax_corr = numax * (1.0 - 2.0 * (sigma_g / numax) ** 2)
        # if cfg.nusyd_calibrate:
        #     numax_corr *= 1.015           # paper's offset relative to SYD (Sect. 3.3)

        self.numax0 = numax_corr
        self.numax_trials = []
        self.plot_data["nusyd"] = {"freq": freq, "ps": ps, "smooth": smooth,
                                   "numax_uncorr": numax, "numax": numax_corr,
                                   "W": W, "edges": (f_lo, f_hi), "limits": (lower_bound, upper_bound)}
        if cfg.verbose:
            print(f"# nuSYD numax: {numax_corr:.2f} muHz ")#(uncorrected {numax:.2f}, W={W:.2f})")


    # ------------------------------------------------------------------
    # 2. background fit
    # ------------------------------------------------------------------
    def fit_background(self):
        cfg = self.cfg
        freq, power = self.freq_os, self.pow_os
        lower, upper = models.limits(cfg.lower_bg, cfg.upper_bg, freq)
        # if self.nyquist is not None: ## FLAG FOR REMOVAL - SHOULD BE FREQ.MAX
        #     upper = min(upper, self.nyquist)
        mask = models.in_range(freq, lower, upper)
        self.frequency = freq[mask]
        self.random_pow = power[mask] ## change random_pow name PLEASE
        ## I think the resolution was defined elsewhere?
        self.resolution = self.frequency[1] - self.frequency[0] 
        self.bg_mask = (lower, upper)

        numax0 = self.numax0
        dnu0 = cfg.dnu if cfg.dnu is not None else models.delta_nu(numax0)
        self.dnu0 = dnu0
        width = WIDTH_SUN * (numax0 / NUMAX_SUN)
        ps_lo = cfg.lower_ps if cfg.lower_ps is not None else numax0 - width * cfg.ex_width
        ps_hi = cfg.upper_ps if cfg.upper_ps is not None else numax0 + width * cfg.ex_width
        self.ps_mask = (ps_lo, ps_hi)
        if not np.any(models.in_range(self.frequency, ps_lo, ps_hi)):
            raise ValueError(
                "The power-excess region (around numax) is empty within the background-fit "
                "range. Check --numax and/or --lp/--up."
            )

        taus, b = self._granulation_timescales(numax0)
        self.n_laws_auto = len(taus)

        # white noise: mean power in the top 10% of the (masked) frequency range
        # note: this could include oscillations if not careful
        top_mask = self.frequency > (self.frequency.max() - 0.1 * self.frequency.max())
        # adding a check for a warning if the WN region overlaps w oscillations
        if self.frequency[top_mask][0] < ps_hi and cfg.debug:
            print('WARNING: the WN estimation region overlaps with the oscillations')
        self.noise_estimate = self.random_pow[top_mask].mean()

        # red-noise amplitude guesses, one per Harvey component
        excess_mask = models.in_range(self.frequency, ps_lo, ps_hi)
        ## Court note: this smooth is probably not needed
        # boxkernel = Box1DKernel(max(int(np.ceil(cfg.box_filter / self.resolution)), 1))
        # smooth_pow = convolve(self.random_pow, boxkernel)
        smooth_pow = self.random_pow ## TEMPORARY FIX TO TEST REMOVING --bf
        outside = smooth_pow[~excess_mask]
        n_laws = len(taus) ## COURT NOTE: CHECK??
        guesses = np.zeros(n_laws * 2 + 1)
        char_freq = 1e5 / taus  # see write-up: unresolved unit-conversion question inherited from upstream
        for i, (bi, nu) in enumerate(zip(b, char_freq)):
            idx = np.argmin(np.abs(self.frequency[~excess_mask] - nu)) if len(outside) else 0
            half = cfg.n_rms // 2
            lo_i, hi_i = max(idx - half, 0), min(idx + half, len(outside))
            window = outside[lo_i:hi_i] if hi_i > lo_i else outside
            amp = np.sqrt(max(window.mean(), 1e-30) / (4.0 * bi))
            guesses[2 * i], guesses[2 * i + 1] = bi, amp
        guesses[-1] = self.noise_estimate

        # the points the fit is actually done against
        if cfg.likelihood == "gaussian":
            # v1 likelihood: log-bin the spectrum and fit the binned points
            bin_freq, bin_pow, bin_err, bin_n = models.bin_data(self.frequency, self.random_pow, cfg.ind_width, log=True, mode=cfg.bin_mode)
            keep = ~models.in_range(bin_freq, ps_lo, ps_hi)
            bin_freq, bin_pow, bin_err, bin_n = bin_freq[keep], bin_pow[keep], bin_err[keep], bin_n[keep]
            # this line is not needed for the proper likelihood, only the v1 version
            bin_err = np.where(bin_err > 0, bin_err, np.nanmedian(bin_err[bin_err > 0]) if np.any(bin_err > 0) else 1.0)
        else:
            # chi2 likelihood: no binning, fit every point of the PSD outside the excess window
            bin_freq, bin_pow = self.frequency[~excess_mask], self.random_pow[~excess_mask]
            bin_err, bin_n = np.ones_like(bin_pow), np.ones_like(bin_pow) # (not used by the chi2 likelihood)
        self.bin_freq, self.bin_pow, self.bin_err, self.bin_n = bin_freq, bin_pow, bin_err, bin_n

        candidates = self._n_laws_to_try(n_laws)
        results = []
        for n_free in candidates:
            # note: n_free is a tuple containing the nlaws and whether wn is fixed (bool)
            fit = self._fit_one_background_model(n_free, guesses, self.noise_estimate)
            results.append(fit)
        finite = [r for r in results if np.isfinite(r[cfg.metric])]
        if not finite:
            ## court note: the -b option below does not exist anymore
            raise RuntimeError(
                "Background fit failed to converge for every candidate model. "
                "Try adjusting --iw/--lb/--ub, or run with -b to skip the background fit."
            )
        best = min(finite, key=lambda r: r[cfg.metric])

        self.n_laws = best["n_laws"]
        ## court note: there is an option to always fix, but no option to always fit
        self.fix_wn = best["fix_wn"]
        self.bg_pars = best["pars"]
        self.white_noise = best["white_noise"]  # always populated, fixed or free (see write-up)
        self.bg_candidates = results
        # bg_pars never includes the white-noise term (it's tracked separately
        # in self.white_noise regardless of whether it was fixed or freely
        # fit), so it must always be passed explicitly here.
        ## court note: this gets overwritten on iterate, may want to save for plotting?
        self.bg_model_fn = lambda f: models.harvey_background(
            f, list(self.bg_pars), white_noise=self.white_noise
        )
        self.bg_div = self.random_pow / self.bg_model_fn(self.frequency)
        self.bg_sub = self.random_pow - self.bg_model_fn(self.frequency)

        ## COURT NOTE: v1 printed much more information, may want to restore that
        if cfg.verbose:
            print(f"# background: selected {self.n_laws}-Harvey-law model "
                  f"({'fixed' if self.fix_wn else 'free'} white noise), "
                  f"{cfg.metric.upper()}={best[cfg.metric]:.2f}")

    def _granulation_timescales(self, numax0):
        """Solar-scaled Harvey timescales. Honors cfg.n_laws exactly if given."""
        cfg = self.cfg
        full = TAU_SUN_SINGLE * (NUMAX_SUN / numax0)             # longest -> shortest
        allowed = (full <= self.baseline) & ((1e5 / full) >= self.frequency.min())
        taus = full[allowed]
        if len(taus) == 0:
            taus = full[-1:]

        if cfg.n_laws is None:
            taus = taus[-cfg.max_laws_auto:]
        elif cfg.n_laws <= len(taus):
            taus = taus[-cfg.n_laws:]
        elif cfg.n_laws <= len(full):
            # filters overridden: take the next longer-timescale (lower-frequency) components
            taus = full[-cfg.n_laws:]
            if cfg.verbose:
                print(f"# note: --nlaws {cfg.n_laws} exceeds the {allowed.sum()} component(s) allowed "
                      f"by the baseline/frequency-range filters for numax={numax0:.1f} muHz; "
                      f"added {cfg.n_laws - allowed.sum()} longer-timescale component(s) from the solar array.")
        else:
            raise ValueError(f"--nlaws {cfg.n_laws} exceeds the {len(full)} components in TAU_SUN_SINGLE.")
        b = taus * 1e-6
        return taus, b

    # def _granulation_timescales(self, numax0):
    #     """Solar-scaled Harvey timescales. Honors cfg.n_laws exactly if given."""
    #     cfg = self.cfg
    #     scale = NUMAX_SUN / numax0
    #     taus = TAU_SUN_SINGLE * scale
    #     taus = taus[taus <= self.baseline]
    #     taus = taus[(1e5 / taus) >= self.frequency.min()]
    #     if len(taus) == 0:
    #         taus = (TAU_SUN_SINGLE * scale)[-1:]

    #     if cfg.n_laws is None:
    #         taus = taus[-cfg.max_laws_auto:] if len(taus) > cfg.max_laws_auto else taus
    #     elif cfg.n_laws <= len(taus):
    #         taus = taus[-cfg.n_laws:]
    #     else:
    #         # FIXED vs. upstream: extrapolate additional (shorter-timescale)
    #         # components geometrically instead of inserting one arbitrary
    #         # component and silently ignoring the rest of the request.
    #         log_ratio = np.mean(np.diff(np.log(TAU_SUN_SINGLE[-3:]))) if len(TAU_SUN_SINGLE) >= 3 else -0.5
    #         extra_needed = cfg.n_laws - len(taus)
    #         shortest = taus.min() if len(taus) else TAU_SUN_SINGLE[-1] * scale
    #         extra = shortest * np.exp(log_ratio * np.arange(1, extra_needed + 1))
    #         taus = np.sort(np.concatenate([taus, extra]))[::-1]
    #         if cfg.verbose:
    #             print(f"# note: --nlaws {cfg.n_laws} exceeds the {len(taus)-extra_needed} component(s) "
    #                   f"the solar scaling relation suggests for numax={numax0:.1f} muHz; "
    #                   f"{extra_needed} extra, shorter-timescale component(s) were extrapolated.")
    #     b = taus * 1e-6
    #     return taus, b

    # this function builds the set up for the number of attempts that the bg fitter will try
    # by this we mean with the AIC and BIC metrics
    def _n_laws_to_try(self, n_laws_auto):
        cfg = self.cfg
        if cfg.n_laws is not None:
            n_options = [cfg.n_laws]
        else:
            n_options = list(range(n_laws_auto + 1))
        candidates = []
        for n in n_options:
            candidates.append((n, True))
            if not cfg.fix_wn:
                candidates.append((n, False))
        return candidates

    ## court note: check this function, something seems fishy
    ## the variable names have got to be clarified
    def _fit_one_background_model(self, spec, guesses, noise_estimate):
        n_free, fixed = spec
        cfg = self.cfg
        n_params_used = n_free * 2 + (0 if fixed else 1)
        p0 = list(guesses[-(n_params_used):]) if n_params_used else []
        ## court note: these bounds are wide, surely can be adjusted ?
        bounds = ([0.0, 0.0] * n_free, [np.inf, np.inf] * n_free)
        if not fixed:
            bounds = (bounds[0] + [0.0], bounds[1] + [np.inf])
        out = {"n_laws": n_free, "fix_wn": fixed, "pars": None,
               "white_noise": noise_estimate if fixed else None, "aic": np.inf, "bic": np.inf}
        if n_free == 0 and fixed:
            model = np.full_like(self.bin_pow, noise_estimate)
            out["pars"] = []
        else:
            fn = models.make_harvey_function(n_free, fixed_white_noise=noise_estimate if fixed else None)
            try:
                if cfg.likelihood == "gaussian":
                    # upstream pySYD's approach: weighted least squares
                    # (Gaussian-residual MLE), sigma from the empirical
                    # per-bin scatter.
                    pars, _ = curve_fit(fn, self.bin_freq, self.bin_pow, p0=p0, sigma=self.bin_err, bounds=bounds)
                elif cfg.likelihood == "chi2":
                    # proper MLE for chi-square(2 dof)/exponential
                    # power-spectrum noise, weighted by how many raw points
                    # went into each bin.
                    ## court note: this uses binned psd, probably should use raw
                    def nll(params):
                        return models.chi2_2dof_nll(self.bin_pow, fn(self.bin_freq, *params), self.bin_n)
                    res = minimize(nll, p0, method="L-BFGS-B", bounds=list(zip(*bounds)))
                    if not np.isfinite(res.fun):
                        raise RuntimeError("chi2 minimization did not converge")
                    pars = res.x
                else:
                    raise ValueError("cfg.likelihood must be 'chi2' or 'gaussian'")
            except RuntimeError:
                return out
            out["pars"] = list(pars)
            if not fixed:
                out["white_noise"] = pars[-1]
                out["pars"] = list(pars[:-1])
            model = models.harvey_background(self.bin_freq, out["pars"], white_noise=out["white_noise"])
        n_eff_params = n_params_used if n_free or not fixed else 1
        if cfg.likelihood == "gaussian":
            ## COURT NOTE: check below
            # technically this should use the bin_errs, but this was a problem in v1 too
            like = models.Likelihood(self.bin_pow, model, n_eff_params, mode="gaussian")
        else:
            like = models.Likelihood(self.bin_pow, model, n_eff_params, mode="chi2", n_points_per_bin=self.bin_n)
        out["aic"], out["bic"] = like.aic(), like.bic()
        return out

    # ------------------------------------------------------------------
    # 3. global fit: numax (smoothed + Gaussian) and dnu (ACF)
    # ------------------------------------------------------------------
    # def fit_global(self):
    #     cfg = self.cfg
    #     sm_par = cfg.sm_par if cfg.sm_par is not None else max(4.0 * (self.numax0 / NUMAX_SUN) ** 0.2, 1.0)
    #     sigma_bins = max(int(sm_par * (self.dnu0 / self.resolution) / models.SIGMA_TO_FWHM), 1)
    #     pssm = convolve(self.random_pow, Gaussian1DKernel(sigma_bins))
    #     pssm_bgcorr = pssm - self.bg_model_fn(self.frequency)
    #     lo, hi = self.ps_mask
    #     region = (self.frequency >= lo) & (self.frequency <= hi)
    #     region_freq, region_pow = self.frequency[region], pssm_bgcorr[region]
    #     i0 = np.argmax(region_pow)
    #     self.numax_smooth = region_freq[i0]
    #     self.exp_dnu = models.delta_nu(self.numax_smooth)

    #     guess = [0.0, abs(region_pow.max()), self.numax_smooth,
    #              (region_freq.max() - region_freq.min()) / models.SIGMA_TO_FWHM]
    #     popt, _ = curve_fit(models.gaussian, region_freq, region_pow, p0=guess, maxfev=1000,
    #                          bounds=((-np.inf, 0.0, 0.01, 0.01), (np.inf, np.inf, np.inf, np.inf)))
    #     self.numax_gauss, self.numax_gauss_sigma = popt[2], popt[3]
    #     self.numax_gauss_fwhm = models.fwhm_from_sigma(popt[3])
    #     self.plot_data["global"] = {"region_freq": region_freq, "region_pow": region_pow, "gauss": popt}

    #     self._compute_acf()
    #     self._fit_dnu()
    #     self._echelle()

    def fit_global(self):
        cfg = self.cfg
        ## court note: sreenivas 2026 recommends that should be 2 dnu not 1 dnu as minimum
        ## previous was 1 dnu minimum
        sm_par = cfg.sm_par if cfg.sm_par is not None else max(4.0 * (self.numax0 / NUMAX_SUN) ** 0.2, 2.0)
        if cfg.sm_par and (cfg.sm_par < 2) and cfg.debug:
            print('WARNING: the user provided sm_par is smaller than our typically allowed minimum (2)')
        ## court note that this dnu0 is about to get overwritten
        sigma_bins = max(int(sm_par * (self.dnu0 / self.resolution) / models.SIGMA_TO_FWHM), 1)
        pssm = convolve(self.random_pow, Gaussian1DKernel(sigma_bins))
        pssm_bgcorr = pssm - self.bg_model_fn(self.frequency)

        # ## COURT NOTE: this change was ad hoc, could be reverted
        # # 1. smoothed numax from a wide window (0.5-2 x numax0), not the narrow ps_mask
        # wide_lo = max(self.frequency.min(), 0.75 * self.numax0)
        # wide_hi = min(self.frequency.max(), 1.25 * self.numax0)
        # wide = (self.frequency >= wide_lo) & (self.frequency <= wide_hi)
        # if not np.any(wide):
        #     raise ValueError("Wide numax search window is empty. Check --numax and the frequency range.")
        # wide_freq, wide_pow = self.frequency[wide], pssm_bgcorr[wide]
        # self.numax_smooth = wide_freq[np.argmax(wide_pow)]
        # self.exp_dnu = models.delta_nu(self.numax_smooth)

        # 2. rebase the excess mask on numax_smooth (same width formula; user --lp/--up still win)
        width = WIDTH_SUN * (self.numax0 / NUMAX_SUN)
        lo = cfg.lower_ps if cfg.lower_ps is not None else self.numax0 - width * cfg.ex_width
        hi = cfg.upper_ps if cfg.upper_ps is not None else self.numax0 + width * cfg.ex_width
        self.ps_mask = (lo, hi)
        region = models.in_range(self.frequency, lo, hi)
        region_freq, region_pow = self.frequency[region], pssm_bgcorr[region]
        self.numax_smooth = region_freq[np.argmax(region_pow)]
        # self.exp_dnu = models.delta_nu(self.numax_smooth)


        # 3. Gaussian fit inside the rebased region
        region = models.in_range(self.frequency, lo, hi)
        region_freq, region_pow = self.frequency[region], pssm_bgcorr[region]

        guess = [0.0, abs(region_pow.max()), self.numax_smooth,
                 (region_freq.max() - region_freq.min()) / models.SIGMA_TO_FWHM]
        ## court note: this func has a flat value that should really be zero but is allowed to vary
        # popt, _ = curve_fit(models.gaussian, region_freq, region_pow, p0=guess, maxfev=1000,
        #                      bounds=((-np.inf, 0.0, 0.01, 0.01), (np.inf, np.inf, np.inf, np.inf)))
        popt, _ = curve_fit(models.gaussian, region_freq, region_pow, p0=guess, maxfev=1000,
                             bounds=((-np.inf, 0.0, region_freq.min(), 0.01), 
                             (np.inf, np.inf, region_freq.max(), region_freq.max() - region_freq.min()))) # the centre has to stay inside the fitted region
        self.numax_gauss, self.numax_gauss_sigma = popt[2], popt[3]
        self.numax_gauss_fwhm = models.fwhm_from_sigma(popt[3])
        self.plot_data["global"] = {"region_freq": region_freq, "region_pow": region_pow, "gauss": popt}
        self.exp_dnu = models.delta_nu(self.numax_gauss)

        self._compute_acf()
        self._fit_dnu()
        self._echelle()
        self.history.append(self._snapshot())

    def _compute_acf(self):
        cfg = self.cfg
        smoothed = self.sp_smooth(self.bg_div)
        # if cfg.smooth_ps > 0:
        #     boxkernel = Box1DKernel(max(int(np.ceil(cfg.smooth_ps / self.resolution)), 1))
        #     if cfg.debug and (max(int(np.ceil(cfg.smooth_ps / self.resolution)), 1) == 1):
        #         print(f"WARNING: --sp ({cfg.smooth_ps} muHz) is smaller than the frequency resolution "
        #               f"({self.resolution:.4f} muHz), so no smoothing is applied in the dnu estimation.")
        #     smoothed = convolve(self.bg_div, boxkernel)
        # else:
        #     smoothed = self.bg_div
        ## court note: surely that doesn't need to be stored to self
        self.bgcorr_smooth = smoothed
        lo, hi = self.ps_mask # this is the one we just made with numax smooth
        chunk = smoothed[models.in_range(self.frequency, lo, hi)]
        lag = np.arange(len(chunk)) * self.resolution
        acf = models.autocorrelate(chunk, cfg.fft) # is this accessible by user ?
        # note: simplified the below
        # keep = (lag >= self.exp_dnu / 4.0) & (lag <= 2.0 * self.exp_dnu + self.exp_dnu / 4.0)
        keep = models.in_range(lag, 0.25*self.exp_dnu, 2.25*self.exp_dnu)
        lag, acf = lag[keep], acf[keep]
        acf = models.normalize(acf) # normalization - harmless
        self.lag, self.acf = lag, acf

    def _fit_dnu(self):
        cfg = self.cfg
        if cfg.weight_dnu:
            peaks_x, peaks_y, weighted = models.top_n_peaks(
                self.lag, self.acf, cfg.n_peaks,
                min_separation=self.exp_dnu / 4.0 / self.resolution,
                weight_center=self.exp_dnu)
        else:
            peaks_x, peaks_y, weighted = models.top_n_peaks(
                self.lag, self.acf, cfg.n_peaks,
                min_separation=self.exp_dnu / 4.0 / self.resolution)
        if len(peaks_x) == 0:
            raise RuntimeError("No ACF peaks found near the expected dnu; check --sp/--thresh, or provide --dnu.")
        best_i = np.argmin(np.abs(peaks_x - self.exp_dnu))
        best_lag, best_val = peaks_x[best_i], peaks_y[best_i]

        left = self.lag[(self.lag < best_lag) & (self.acf <= best_val / 2.0)]
        right = self.lag[(self.lag > best_lag) & (self.acf <= best_val / 2.0)]
        left_edge = left[-1] if len(left) else self.lag[0]
        right_edge = right[0] if len(right) else self.lag[-1]
        window = (best_lag - (best_lag - left_edge) * cfg.threshold,
                  best_lag + (right_edge - best_lag) * cfg.threshold)
        zoom = models.in_range(self.lag, window[0], window[1])
        zoom_lag, zoom_acf = self.lag[zoom], self.acf[zoom]

        guess = [zoom_acf.mean(), best_val, best_lag, best_lag * 0.02]
        bounds = ((-np.inf, 0.0, zoom_lag.min(), 1e-2), (np.inf, np.inf, zoom_lag.max(), 2 * (zoom_lag.max() - zoom_lag.min())))
        guess = [np.clip(g, lo, hi) for g, lo, hi in zip(guess, bounds[0], bounds[1])]
        popt, _ = curve_fit(models.gaussian, zoom_lag, zoom_acf, p0=guess, bounds=bounds, maxfev=1000)
        self.dnu = popt[2]
        self.plot_data["acf"] = {"lag": self.lag, "acf": self.acf, "zoom_lag": zoom_lag,
                                  "zoom_acf": zoom_acf, "gauss": popt, "peaks": (peaks_x, peaks_y),
                                  "weighted": weighted, "best": (best_lag, best_val),
                                  "window": window, "exp_dnu": self.exp_dnu}

    # def _echelle(self):
    #     cfg = self.cfg
    #     use_dnu = self.dnu
    #     if cfg.smooth_ech:
    #         boxkernel = Box1DKernel(max(int(np.ceil(cfg.smooth_ech / self.resolution)), 1))
    #         z_source = convolve(self.bg_corr_for_echelle(), boxkernel)
    #     else:
    #         z_source = self.bg_corr_for_echelle()

    #     if cfg.noy in ("0+0", "0-0"):
    #         width = WIDTH_SUN * (self.numax_smooth / NUMAX_SUN)
    #         ny, nshift = int(np.ceil(width / use_dnu)), 0
    #     else:
    #         sign = 1 if "+" in cfg.noy else -1
    #         sep = "+" if "+" in cfg.noy else "-"
    #         ny, nshift = int(cfg.noy.split(sep)[0]), sign * int(cfg.noy.split(sep)[-1])

    #     nx = cfg.nox if (cfg.nox and cfg.nox < int(np.ceil(use_dnu / self.resolution))) else \
    #         int(np.ceil(use_dnu / self.resolution / cfg.npb))
    #     x_edges = np.linspace(0.0, 2 * use_dnu, 2 * nx + 1)
    #     y_edges = np.arange(self.frequency.min(), self.frequency.max(), use_dnu)
    #     lower = self.numax_smooth - use_dnu * ny / 2.0 + use_dnu * nshift
    #     upper = self.numax_smooth + use_dnu * ny / 2.0 + use_dnu * (nshift + 1)
    #     y_edges = y_edges[models.in_range(y_edges, lower, upper)]
    #     if len(y_edges) < 2:
    #         self.echelle_ed, self.echelle_extent = None, None
    #         return

    #     z = np.full((ny + 1, 2 * nx), np.nan)
    #     folded = self.frequency % use_dnu
    #     for i in range(1, len(y_edges)):
    #         y_sel = (self.frequency >= y_edges[i - 1]) & (self.frequency < y_edges[i])
    #         for j in range(nx):
    #             x_sel = (folded >= x_edges[j]) & (folded < x_edges[j + 1])
    #             sel = x_sel & y_sel
    #             if np.any(sel):
    #                 z[i][j] = z_source[sel].sum()
    #     z[0, :nx] = np.nan
    #     z[-1, nx:] = np.nan
    #     for k in range(min(ny, z.shape[0] - 1)):
    #         z[k][nx:] = z[k + 1][:nx]
    #     flat = z.flatten()
    #     if cfg.clip_value > 0:
    #         med = np.nanmedian(flat)
    #         cut = med + cfg.clip_value * med
    #         flat[flat >= cut] = cut
    #     self.echelle_ed = flat.reshape(z.shape)
    #     self.echelle_extent = [x_edges.min(), x_edges.max(), y_edges.min(), y_edges.max()]

    def _echelle(self):
        cfg = self.cfg
        use_dnu = self.dnu
        z_source = self.bg_corr_for_echelle()
        if cfg.smooth_ech: # fraction of dnu, boxcar
            z_source = convolve(z_source, Box1DKernel(max(int(np.ceil(cfg.smooth_ech * use_dnu / self.resolution)), 1)))

        # range: the number of orders in the first part of --noy centred on numax, or 0.4-1.7 x numax if that is 0
        ny = cfg.norders
        if ny == 0:
            fmin, fmax = 0.5 * self.numax_smooth, 1.5 * self.numax_smooth
        else:
            fmin = self.numax_smooth - ny * use_dnu / 2.0
            fmax = fmin + ny * use_dnu
        fmin, fmax = max(fmin, self.frequency.min()), min(fmax, self.frequency.max()) # stay inside the spectrum
        fstart = fmin - (fmin % use_dnu) # snap to a multiple of dnu so the rows line up with the fold
        n_stack = int((fmax - fstart) / use_dnu)
        if n_stack < 1:
            self.echelle_ed, self.echelle_extent = None, None
            return

        # replicated echelle: each row spans 2 dnu, one pixel per data point (np.interp)
        base = np.linspace(0, 2 * use_dnu, int(2 * use_dnu / self.resolution))
        z = np.zeros([n_stack, len(base)])
        for istack in range(n_stack):
            z[istack, :] = np.interp(fstart + istack * use_dnu + base, self.frequency, z_source)
        ## FLAG: clip_value probably should go (it is used in too many places) -- revisit
        if cfg.clip_value > 0:
            cut = np.nanmedian(z) + cfg.clip_value * np.nanmedian(z)
            z[z >= cut] = cut
        self.echelle_ed = z
        self.echelle_extent = [0, 2 * use_dnu, fstart, fstart + n_stack * use_dnu]



    def _snapshot(self):
        """Everything the plots need from one pass (bg_model_fn is a lambda that reads the
        current attributes, so the fitted parameters are copied here instead)."""
        return {"numax0": self.numax0, "ps_mask": self.ps_mask, "n_laws": self.n_laws,
                "bg_pars": list(self.bg_pars), "white_noise": self.white_noise,
                "bin_freq": self.bin_freq, "bin_pow": self.bin_pow,
                "numax_smooth": self.numax_smooth, "numax_gauss": self.numax_gauss, "dnu": self.dnu,
                "global": self.plot_data["global"], "acf": self.plot_data["acf"]}

    # def _next_numax(self):
    #     """numax0 for the next pass. numax_smooth is preferred, but if it sits at an edge of the
    #     excess window (usually the low-frequency edge, where background leaks in) it is replaced by
    #     numax_gauss. Returns (value, which), or (None, None) if both are at the edge."""
    #     lo, hi = self.ps_mask
    #     edge = EDGE_FRAC * (hi - lo)
    #     for name, value in (("numax_smooth", self.numax_smooth), ("numax_gauss", self.numax_gauss)):
    #         if lo + edge < value < hi - edge:
    #             return value, name
    #     return None, None

    def _next_numax(self):
        """numax0 for the next pass. numax_smooth is used unless it sits at an edge of the excess window (an argmax stuck at an
        edge usually means background leaking in); then a credible numax_gauss (centre inside the window, narrower than half of
        it) is used even if it is close to an edge. Returns (value, which), or (None, None) if neither can be used."""
        lo, hi = self.ps_mask
        edge = EDGE_FRAC * (hi - lo)
        if lo + edge < self.numax_smooth < hi - edge:
            return self.numax_smooth, "numax_smooth"
        if lo < self.numax_gauss < hi and self.numax_gauss_sigma < (hi - lo) / 2:
            return self.numax_gauss, "numax_gauss"
        if self.numax_smooth >= hi - edge:
            return self.numax_smooth, "numax_smooth"   # the peak runs off the high-frequency end: re-centring on it moves the window towards it
        return None, None                               # smooth stuck at the low edge and no credible Gaussian

    def sp_smooth(self, y, resolution=None):
        """Smooth y with the --sp box (a fraction of the expected dnu), as done for the ACF input.
        resolution defaults to the main fit's; the MC step passes its own (critically sampled) one."""
        if self.cfg.smooth_ps > 0:
            resolution = resolution or self.resolution
            return convolve(y, Box1DKernel(max(int(np.ceil(self.cfg.smooth_ps * self.exp_dnu / resolution)), 1)))
        return y

    def bg_corr_for_echelle(self):
        return self.bg_div


    # ------------------------------------------------------------------
    # driver
    # ------------------------------------------------------------------
    def run(self):
        cfg = self.cfg
        self.load()
        self.estimate_numax()
        self.fit_background()
        self.fit_global()
        for i in range(cfg.refine_iters):          # default 0 = no iterations
            new, which = self._next_numax()
            if new is None:
                print("WARNING: numax_smooth and numax_gauss are both at the edge of the excess window "
                      "(background probably leaking into it); stopping the iteration and keeping the previous pass.")
                break
            if cfg.verbose:
                print(f"# iteration {i + 1}: numax0 {self.numax0:.2f} -> {new:.2f} ({which})")
            self.numax0 = new
            self.fit_background()                   # remasks around the new numax
            self.fit_global()
        else:                                       # no early stop (also runs when refine_iters = 0)
            lo, hi = self.ps_mask
            if not lo + EDGE_FRAC * (hi - lo) < self.numax_smooth < hi - EDGE_FRAC * (hi - lo):
                print(f"WARNING: final numax_smooth ({self.numax_smooth:.2f}) is at the edge of the excess window "
                      f"({lo:.1f}-{hi:.1f} muHz); the background may be leaking into the window, so check the plots.")
        if self.cfg.mc_iter > 1:
            print('Estimating uncertainties...')
            self.estimate_uncertainties()
        self.collect_results()
        self.save_results()
        return self.results

    # ------------------------------------------------------------------
    # uncertainties (optional, --mc > 1)
    # ------------------------------------------------------------------
    def estimate_uncertainties(self):
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed)
        samples = {"numax_smooth": [], "numax_gauss": [], "dnu": [], "white_noise": []}
        for i in range(self.n_laws):
            samples[f"tau_{i+1}"] = []
            samples[f"sigma_{i+1}"] = []
        freq_use, pow_use = self.freq_cs, self.pow_cs
        region = models.in_range(freq_use, self.bg_mask[0], self.bg_mask[1])
        freq_use, pow_use = freq_use[region], pow_use[region]
        # for _ in range(cfg.mc_iter - 1):
        #     resampled = rng.chisquare(2, len(pow_use)) * pow_use / 2.0
        #     try:
        #         self._resample_and_refit(freq_use, resampled, samples)
        #     except RuntimeError:
        #         continue
        # self.uncertainty_samples = samples
        n_draws = cfg.mc_iter - 1
        for i in range(n_draws):
            resampled = rng.chisquare(2, len(pow_use)) * pow_use / 2.0
            try:
                self._resample_and_refit(freq_use, resampled, samples)
            except RuntimeError:
                pass # a failed draw is just skipped
            if cfg.verbose: # progress bar
                filled = int(30 * (i + 1) / n_draws)
                print(f"\r  MC: [{'#' * filled}{'-' * (30 - filled)}] {i + 1}/{n_draws}", end="", flush=True)
        if cfg.verbose:
            print()
        self.uncertainty_samples = samples
        # draws = range(cfg.mc_iter - 1)
        # if cfg.verbose:
        #     from tqdm import tqdm # as in v1 (it is a v1 dependency)
        #     draws = tqdm(draws)
        # for _ in draws:
        #     resampled = rng.chisquare(2, len(pow_use)) * pow_use / 2.0
        #     try:
        #         self._resample_and_refit(freq_use, resampled, samples)
        #     except RuntimeError:
        #         continue
        # self.uncertainty_samples = samples

    ## Court note: flagged for cleanup - should be same as typical version ?
    def _resample_and_refit(self, frequency, power, samples):
        cfg = self.cfg
        lo, hi = self.ps_mask
        # the points the fit is actually done against (same as the main fit)
        if cfg.likelihood == "gaussian":
            bin_freq, bin_pow, bin_err, bin_n = models.bin_data(frequency, power, cfg.ind_width,  log=True, mode=cfg.bin_mode)
            keep = ~models.in_range(bin_freq, lo, hi)
            bin_freq, bin_pow, bin_err, bin_n = bin_freq[keep], bin_pow[keep], bin_err[keep], bin_n[keep]
            bin_err = np.where(bin_err > 0, bin_err, np.nanmedian(bin_err[bin_err > 0]) if np.any(bin_err > 0) else 1.0) # same as the main fit
        else:
            outside = ~models.in_range(frequency, lo, hi)
            bin_freq, bin_pow = frequency[outside], power[outside]
            bin_err, bin_n = np.ones_like(bin_pow), np.ones_like(bin_pow) # (not used by the chi2 likelihood)
        fixed = self.white_noise if self.fix_wn else None
        fn = models.make_harvey_function(self.n_laws, fixed_white_noise=fixed)
        p0 = list(self.bg_pars) + ([] if self.fix_wn else [self.white_noise])
        bounds = ([0.0, 0.0] * self.n_laws, [np.inf, np.inf] * self.n_laws)
        if not self.fix_wn:
            bounds = (bounds[0] + [0.0], bounds[1] + [np.inf])
        if cfg.likelihood == "gaussian":
            pars, _ = curve_fit(fn, bin_freq, bin_pow, p0=p0, sigma=bin_err, bounds=bounds)
        elif cfg.likelihood == "chi2":
            def nll(params):
                return models.chi2_2dof_nll(bin_pow, fn(bin_freq, *params), bin_n)
            res = minimize(nll, p0, method="L-BFGS-B", bounds=list(zip(*bounds)))
            if not np.isfinite(res.fun):
                raise RuntimeError("chi2 minimization did not converge")
            pars = res.x
        else:
            raise ValueError("cfg.likelihood must be 'chi2' or 'gaussian'")
        white = self.white_noise if self.fix_wn else pars[-1]
        harvey_pars = pars if self.fix_wn else pars[:-1]
        model_fn = lambda f: models.harvey_background(f, list(harvey_pars), white_noise=white)
        bg_div = power / model_fn(frequency)

        sm_par = self.cfg.sm_par if self.cfg.sm_par is not None else max(4.0 * (self.numax0 / NUMAX_SUN) ** 0.2, 2.0) # same as the main fit
        resolution = frequency[1] - frequency[0]
        sigma_bins = max(int(sm_par * (self.dnu0 / resolution) / models.SIGMA_TO_FWHM), 1)
        pssm = convolve(power, Gaussian1DKernel(sigma_bins))
        pssm_bgcorr = pssm - model_fn(frequency)
        region = models.in_range(frequency, lo, hi)
        region_freq, region_pow = frequency[region], pssm_bgcorr[region]
        numax_smooth = region_freq[np.argmax(region_pow)]
        guess = [0.0, abs(region_pow.max()), numax_smooth,
                 (region_freq.max() - region_freq.min()) / models.SIGMA_TO_FWHM]
        # popt, _ = curve_fit(models.gaussian, region_freq, region_pow, p0=guess, maxfev=1000,
        #                      bounds=((-np.inf, 0.0, 0.01, 0.01), (np.inf, np.inf, np.inf, np.inf)))
        popt, _ = curve_fit(models.gaussian, region_freq, region_pow, p0=guess, maxfev=1000,
                        bounds=((-np.inf, 0.0, region_freq.min(), 0.01), 
                        (np.inf, np.inf, region_freq.max(), region_freq.max() - region_freq.min())))

        smoothed = self.sp_smooth(bg_div, resolution) # same --sp rule as the main fit
        chunk = smoothed[region]
        lag = np.arange(len(chunk)) * resolution
        acf = models.autocorrelate(chunk)
        keep2 = models.in_range(lag, 0.25*self.exp_dnu, 2.25*self.exp_dnu)
        lag, acf = lag[keep2], acf[keep2]
        acf = models.normalize(acf)
        zoom = models.in_range(lag, self.plot_data["acf"]["zoom_lag"].min(), self.plot_data["acf"]["zoom_lag"].max())
        dnu_guess = self.plot_data["acf"]["gauss"]
        popt_dnu, _ = curve_fit(models.gaussian, lag[zoom], acf[zoom], p0=dnu_guess, maxfev=1000)

        samples["numax_smooth"].append(numax_smooth)
        samples["numax_gauss"].append(popt[2])
        samples["dnu"].append(popt_dnu[2])
        samples["white_noise"].append(white)
        for i in range(self.n_laws):
            samples[f"tau_{i+1}"].append(harvey_pars[2 * i] * 1e6)
            samples[f"sigma_{i+1}"].append(harvey_pars[2 * i + 1])

    # ------------------------------------------------------------------
    # output
    # ------------------------------------------------------------------
    def collect_results(self):
        r = {
            "numax_smooth": self.numax_smooth,
            "numax_gauss": self.numax_gauss,
            "numax_gauss_sigma": self.numax_gauss_sigma,
            "numax_gauss_fwhm": self.numax_gauss_fwhm,
            "dnu": self.dnu,
            "white_noise": self.white_noise,
            "n_laws": self.n_laws,
            "fix_wn": self.fix_wn,
        }
        for i, (tau, sigma) in enumerate(zip(self.bg_pars[0::2], self.bg_pars[1::2])):
            r[f"tau_{i+1}"] = tau * 1e6
            r[f"sigma_{i+1}"] = sigma
        if hasattr(self, "uncertainty_samples"):
            for key, vals in self.uncertainty_samples.items():
                if len(vals) > 1:
                    r[f"{key}_err"] = np.std(vals)
        self.results = r

    def save_results(self):
        cfg = self.cfg
        outdir = Path(cfg.outdir) / self.name
        outdir.mkdir(parents=True, exist_ok=True)
        path = _next_available_path(outdir / f"{self.name}_results.csv", cfg.overwrite)
        pd.DataFrame([self.results]).to_csv(path, index=False)
        if cfg.verbose:
            print(f"# numax_gauss = {self.numax_gauss:.2f} muHz  | numax_smooth = {self.numax_smooth:.2f} muHz  |  dnu = {self.dnu:.3f} muHz  |  \n"
                  f"{self.n_laws} Harvey law(s), white noise = {self.white_noise:.3f} ppm^2/muHz")
            print(f"# results written to {path}")


def _next_available_path(path, overwrite):
    """If overwrite is False and path already exists, return path with a
    numeric suffix (_1, _2, ...) inserted before the extension instead --
    matching upstream pySYD's behavior of preserving prior runs rather than
    silently overwriting them. If overwrite is True, return path unchanged."""
    path = Path(path)
    if overwrite or not path.exists():
        return path
    i = 1
    while True:
        candidate = path.with_name(f"{path.stem}_{i}{path.suffix}")
        if not candidate.exists():
            return candidate
        i += 1


# def _load_two_columns(path):
#     data = np.loadtxt(path)
#     return data[:, 0], data[:, 1]

def _load_two_columns(path):
    """First two columns of a text file: whitespace-, tab- or comma-delimited; '#' comments and text header lines are skipped."""
    rows = []
    with open(path) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            try:
                a, b = (float(x) for x in line.replace(",", " ").split()[:2])
            except ValueError:
                continue # a text header line
            rows.append((a, b))
    data = np.array(rows)
    return data[:, 0], data[:, 1]


def _save_two_columns(x, y, path, overwrite):
    path = Path(path)
    if path.exists() and not overwrite:
        return
    np.savetxt(path, np.column_stack([x, y]))
