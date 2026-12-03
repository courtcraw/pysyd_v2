# Courtney's notes on how this code works

how to run (for now):
```
python -m pysyd_v2.cli --star 3347458 --show 
```

in cli.py:
```
def main(argv=None):
    args = build_parser().parse_args(argv)
    cfg = Config(**vars(args))
    star = Star(cfg)
    star.run()
    make_plot(star, show=cfg.show, save=cfg.save, outdir=None)
```

so it reads the args from the cli, creates a configuration setup (cfg), then initializes star with it, then runs.

Note: will do a check for consistent variable inputs and notify user of changes

## step 0: load data

- if LC, calculates nyquist and baseline (WRONG FOR TESS DATA!!!)
        - note that nyquist and baseline not really used downstream if PSD provided.
- if PSD, loads
- if LC and no PSD, calculates PSD.

- if no _PS.txt, the computed PSD is saved into inpdir, and the next run loads that instead of recomputing from the LC

- checks oversample factors and creates critically sampled and oversampled PSDs if needed.

## step 1: estimate numax

- check for user input, if given, skip entire module

- bounds the PSD according to cfg.lower_ex and cfg.upper_ex if given
- if there is a nyquist estimation (if LC given), make sure PSD doesn't extend beyond it (FLAG FOR REMOVAL, user input bounds should override, and if PSD given should not be used at all)

- bins the power in log space, with cfg.bin_mode being either mean or median (default mean), with width equal to cfg.binning (def 0.005 dex, --bin)
- court note: binning in log first is maybe redundant
- smooths the power again in linear space with width cfg.smooth_width (default 5 - muHz)
- Court note: units of smooths should be adjusted probably ? typically some function of dnu
- checks that the minimum frequency is not smaller than the smooth width, if it is it removes the frequencies below the smooth width
- fits the crude bg (found via this smoothing bit) with a linear spline interpolator (k=1)
- divides the original power (unsmoothed and unbinned) by the crude bg

- then it makes some trial box sizes, cfg.n_trials of them. These are mostly arbitrary, it seems
- Court note: PLEASE check the above, and define in some physical way

----
- alternative version: using nuSYD method from Sreenivas et al. 2024

- Court note: probably need to check that the stuff in there all makes sense


## step 2: fit the background

- uses the oversampled freq and power (if exists, if only PS then it's os = 1)
- cuts to lower_bg and upper_bg if they exist (else frequency min and max)
- cuts to nyquist at upper if it exists (probably should be removed ?)
- masks out the frequency and power to those bounds

- takes the initial numax estimate either from 1 or from user input
- uses that numax to predict a delta_nu guess using a scaling relation (0.22 * (numax ** 0.797))
- estimates a predicted osc width using a scaling relation (width = WIDTH_SUN * (numax0 / NUMAX_SUN))
- masks out the oscillations using numax0 +/- width * cfg.ex_width (or with lower_ps and upper_ps if provided)

- using scaling relations for the solar granulations, predicts initial guesses for taus from the initial guess for numax
- also sets the maximum allowed value for n_laws
- Court: check the above, there is something with it not allowing certain nlaws outside the bounds of frequency, should throw a warning probably

- takes a WN estimate by calculating the mean power in the top 10% of the power spectrum
- note that this could include oscillations, as it hasn't removed those yet.
- added a warning if those regions overlap

- then it gets initial guesses for the harvey profile amplitudes
- for each n_law, it finds a region with width cfg.n_rms around the initial tau guess and measures the mean power there, then converts to an amplitude (harvey amplitude, that P = 4σ²τ thing)
- stores those and the WN estimate (WN is the last value in the array)

- bins the spectrum using cfg.ind_width (in log space)
- remasks the oscillations out (binned spectrum has diff freqs)
- saves bin_errs that are only used in the legacy versions with wrong likelihood

- using user input info on cfg.n_laws and cfg.fix_wn, it builds a set up of trial values for the background fitting to compare using AIC and BIC
- NOTE: this is where things will go weird if you start changing nlaws and stuff
- _granulation_timescales will filter out taus with taus > baseline and 1e5/taus < frequency.min(), and if cfg.n_laws is bigger than that, then it will add the next low frequency component, ignoring the filters.

- then it runs the trials. For each of the set ups, it fits that model to the (log) binned frequency and power using the likelihood function defined.
- COURT NOTE: probably the chi2 2dof fit is still wrong since it uses the bins instead of just the normal PSD ? would sacrifice a bit of speed
- COURT NOTE: should change the 'chi2' likelihood flag name to be clearer
- checks that there is at least one result that converged, else throws warning
- chooses the best model based on choice of cfg.metric ('BIC' or 'AIC'). default BIC
- if there is a tie, then the simpler model is chosen (less free parameters)

- saves the best fitting parameters and the model it chose
- creates the bgdiv and bgsub PSDs and saves them.

## step 3: fitting numax

- sets the (heavy, for numax) smoothing width if provided, else does (max(4.0 * (self.numax0 / NUMAX_SUN) ** 0.2, 2.0)) (which is then multiplied by dnu(from numax0)/resolution and converted to a sigma instead of a FWHM)
- "For the purpose of measuring νmax, we smoothed the background-corrected power density spectra with a Gaussian kernel, with a width of deltaν*max(2, 4(νmax/νmaxsun)**0.2). We set a lower limit of 2dν instead of the pySYD default value of 1dν to ensure that the envelope remains smooth at low νmax values (K. R. Sreenivas et al. 2024)." - Sreenivas 2026
- uses this width to smooth (linear, boxcar smooth) the psd and then subtracts the background model

- NOTE: BELOW HAS BEEN CHANGED FROM V1, COULD BE REVERTED
- first takes a wide window around the initial numax guess (0.75*numax0 to 1.25*numax0)
- searches for numax_smooth peak inside that wide window
- uses that value to calculate an expected delta nu from the scaling relation (not the same as dnu0 above)

- now it takes the smooth_numax value and defines a region around it, same as before: either cfg.lower_ps and upper_ps or self.numax_smooth +/- width * cfg.ex_width. width is scaled from the sun.

- inside that region, it fits a gaussian to the heavily smoothed bg_sub psd
- numax_gauss is the center of that gaussian, and sigma is the std deviation of it (not the FWHM)

## step 4: fitting dnu

- then it computes the ACF on the background divided psd
- this uses cfg.smooth_ps (if >0, otherwise doesn't smooth), current default 0.5 (muhz)
- throws a warning if the boxkernel turns out to be 1 freq resolution element
- creates a set of lags to test based on the frequency resolution
- calculates the ACF for those lag values
- removes stuff outside the region (0.25,2.25) of expected delta nu
- normalizes the ACF

- then "fits dnu"
- takes the "top n peaks" of the acf (using cfg.n_peaks, default 5). however, it first applies a weighting function centered on the expected delta nu, to try to avoid picking harmonics. it also uses a "distance" argument to try to keep the chosen values separated (note that this had a bug in v1, where it wasn't in freq resolution units, which has been fixed)
- then it ranks those 5 peaks by the *unweighted* height of the ACF, and chooses the highest one for continuing (thats why the orange points in panel 4 do not look like typical maxima)
- around that value, it finds the points corresponding to the FWHM around that peak in the ACF and selects that as a window, which it calls "ACF zoom". if cfg.threshold is provided (i.e. not 1), it multiplies those bounds by that value on each side
- then it fits a gaussian to that zoomed ACF region, and takes the mean of that gaussian as the dnu value to save

## step 5: plot an echelle

- then it plots an echelle using the dnu it just found
- if cfg.smooth_ech is provided, then it smooths with that width (after converting to n of points)
- then it has these funky noy and nox defaults for the number of bins and stuff in the echelle plotter (this could probably be updated easily)


## step 6: optional - iterate

- this is added in v2, in case the initial numax estimate is very different from the measured numax, because the oscillations may not have been fully masked out in the bg fitting module
- so now we do the bg fitting process again
- first assign numax_smooth to numax0 (initial guess) - this could be changed to be flagged if needed
- refit the background, since it will mask around this guess now
- refits numax and dnu again, since bg fitting changes those values too

## step 7: optional - uncertainties via monte carlo

- only runs if cfg.mc_iter > 1
- you can set a seed too in cfg.seed if you want to get the same values each time
- this module doesn't do the BIC/AIC testing, it just takes whatever it found for the bg in the main version
- it uses the critically sampled frequency and power
- it generates mc_iters number of new psds by, at each point, drawing a random number from a chi_2dof distribution with mean of 2 and multiplying that number by (original power/2). The factors are there so that we don't change the mean power of the psd.
- then it refits everything on those new psds, but mostly keeps the fits constrained to the measured parameters

## step 8: collecting/saving

- saves these things as a .csv from a dict (this is not backwards compatible, should maybe be ?)
- if cfg.overwrite, always saves to the base level path in results folder
- otherwise adds a _1 to each file name

## step 9: plotting

- makes a plot with all the relevant information
- this will be fixed up at the end I think


---

## Some overall notes

- critical sampled psd only used for the uncertainties and for calculating the baseline (by taking the freq resolution) - that being said we should probably be using critically sampled PSD in some other places
- possible issue where smoothed numax can run away if it is near the edges of the window for numax estimation (usually bad bg correction in that case) - how to fix?





---

# known issues for TESS

Time sampling and Nyquist

The Nyquist comes from the median cadence, and the cadence is assumed constant. TESS data can mix cadences (20 s, 2 min, 10 min, 30 min) across sectors.
Multi-sector baselines include the gaps between sectors.
The Nyquist unit bug in the PSD grid is inherited from v1, and the PSD normalization depends on the frequency range.

Gaps and statistics

The χ²2dof likelihood and the MC resampling assume independent critically sampled bins. Gaps and orbit-edge cuts reduce the effective degrees of freedom, so formal uncertainties are somewhat too small. This is small for Kepler, larger for TESS.
The MC resamples the noisy observed PSD, which adds noise on top of noise.

Resolution

A single sector gives ~0.4 µHz resolution, so few points fall across the envelope and the ACF peak. Lag sampling is coarse, and --sp (0.5 µHz) does nothing once the resolution is coarser than it.
Harvey timescales longer than the baseline are dropped, so fewer granulation components are available.

Defaults and heuristics

Several defaults are red-giant-friendly (--lx, --lb, --iw, --sp).
The step-1 box regimes depend on the Nyquist, so a TESS 2-min spectrum is treated as a "high numax" case even for a giant.
The nuSYD initial-guess polynomial (eq. 1) is Kepler-calibrated.











