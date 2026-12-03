Aug 20, 2026
- added chi2_2dof likelihood for fitting bg
- change bg fitting to bin in log space instead of linear (toggle?) (ideally need not be binned at all)
- edited --iw default accordingly (1 -> 0.03)
- added back component harvey profiles to the plot output
- update plotting to have math characters

Sept 29, 2026
- starting to edit everything
- adding a debug mode for increased terminal output beyond just verbose
- changing default oversampling factor to 1
- started to change the way PSDs are calculated - still need to finish that

Nov 12, 2026
- trying to remember what I was doing
- PSD normalization and bounds seem messed up
- a little bit of a difficult fix, needs changes in a lot of places

Nov 2026
- added the nusyd module to part 1 (still need to figure out plots for it)
- added an option to iterate the bg fit after estimating numax
- changed the order for numax estimation, so it does numax_smooth and then recenters the window for numax fitting on that value for the gaussian fit (could potentially be removed, the iteration is probably slightly better?)
- added a warning if the WN estimation and the osc region overlap
- There is a problem in v1 where the bg is fitted with a weighted chi2 and the AIC/BIC is not calculated with the same weighting. Currently still in v2 but if fixed should be noted
- changed minimum sm_par to 2 deltanu as per Sreenivas 2026 recommendation
- fixed a bug from v1 in the dnu estimation where the minimum separation between dnu guesses from the ACF were meant to be separated by dnu/4 but was missing a conversion to point coordinates instead of muhz.

Nov 25, 2026
- reverted the order of numax estimation in favor of a fully iterated fit, so now it is back to initial numax estimate -> same ps_mask as bg -> estimate numax_smooth and numax_gauss -> iterate full bg fit with numax_smooth as initial numax_estimate
- quick test showed that I got the same output numax with this order than with the previous order (with iterations)
- removed defaults from cli.py in favor of keeping them in pipeline.py only (will need to check any of them in the help text)
- added 2 presets of defaults, one for dwarfs and one for giants (can edit these later). dwarf is default as it was in v1 (only changes smooth_ps and smooth_width for now)
- fixed the PSD calculation. V1 uses parseval's theorem to normalize, which assumes that the freq is calculated from 0 to nyquist, but the v1 nyquist is defined wrong (wrong units). Also, for TESS data, that nyquist will be poorly defined. now we use the typical normalization in asteroseismology sqrt(4P/N) then multiplying by Tobs
- step 1 nusyd version now uses the same type of input parameters as the ACF version (but maybe doesn't really apply them the same way ?)
- saved the module 1 numax to a new variable so it doesn't get overwritten on iterations and then plotted as if it were from module 1
- allow the user to input the frequency maximum for the psd calculation, which will be useful for TESS data where the nyquist (as it is currently calculated) is a poor representation
- removed bg fit cut at nyquist to allow for user override. Nyquist only not None when the LC is calculated, and it only calculates the psd to nyquist, so it should always be the same as max(freq).
- made exp_dnu pull from numax_gauss which is slightly more robust on iter 0


Nov 26, 2026
- removed --bf option. it is only used to smooth the psd before taking an average while deciding an initial guess of amplitude for the bg fits.
- changed --sp to default to a fraction of dnu, which should reduce the number of knobs people need to turn
- cleaned up some code bits that were repeated often so that changes require changes in less places across the code
- replaced the echelle plotter so it doesn't need so much fiddling with the x and y bins
- added in option to revert to the v1 likelihood function
- removed fitting to bins in bg for chi2 likelihood, binned points only plot if using v1 likelihood


Nov 27, 2026
- removed presets, they currently don't do anything
- added in fmin and fmax to jointly set all frequency bounds to that
- added in a cache-PSD flag to turn on caching the file
- removed redundant binning in numax ACF estimator (it previously binned twice in a row). This removes the need for --binning.


Dec 3, 2026
- fixed the cadence warning for mixed cadence data
- adjusted the logic for passing back numax, now take numax_smooth unless its at an edge, then take numax_gauss, if both on edge, then stop.
- fixed a bug where numax_gauss was allowed to fit too wide of bounds, sometimes even 0 muhz.




