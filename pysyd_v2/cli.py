"""Command-line entry point: single-star only (no batch/parallel mode -- see write-up)."""
import argparse
import sys

from .pipeline import Config, Star, PRESETS
from .plotting import make_plot


def build_parser():
    p = argparse.ArgumentParser(prog="pysyd-v2", description="pySYD-v2", argument_default=argparse.SUPPRESS)
    p.add_argument("--star", required=True, help="target ID; expects <inpdir>/<star>_PS.txt and/or _LC.txt")
    # p.add_argument("--preset", choices=list(PRESETS), 
    #                     help="either 'dwarf' or 'giant', any flags passed override the defaults")
    p.add_argument("--inpdir", help="dir where the data lives; default=data")
    p.add_argument("--outdir", help="dir where the results will be output; default=results")
    p.add_argument("--fmin", type=float, 
                        help="lower frequency limit for both the numax estimate (--lx) and the background fit (--lb)")
    p.add_argument("--fmax", type=float,
                        help="upper frequency limit for both the numax estimate (--ux) and the background fit (--ub)")

    g_lcpsd = p.add_argument_group("LC and PSD management")
    g_lcpsd.add_argument("--of", "--oversample", dest="oversampling_factor", type=int,
                        help="oversampling factor - used for PS estimation if needed. default is 1")
    g_lcpsd.add_argument("--fnyq", dest="nyquist_frequency", type=float,
                        help="nyquist frequency - use this to override the default calculation (e.g. for TESS data)")
    g_lcpsd.add_argument("--cache-psd", dest="cache_psd", action="store_true",
                        help="save a PSD computed from an LC to <inpdir>/<star>_PS.txt so later runs load it instead of recomputing; default is off")

    ## Courtney - do we need these argument groups ??
    g1 = p.add_argument_group("numax initial estimate")
    g1.add_argument("--numax", type=float, help="input a numax and skip the numax estimate step")
    g1.add_argument("--numax-method", dest="numax_method", choices=["acf", "nusyd"],
                        help="Method for initial numax estimation, options acf or nusyd")
    ## COURTNEY - all freq lower limits should probably default to same value ?
    g1.add_argument("--lx", "--lowerx", dest="lower_ex", type=float,
                        help="lower frequency limit for numax estimate step")
    g1.add_argument("--ux", "--upperx", dest="upper_ex", type=float,
                        help="upper frequency limit for numax estimate step")
    # g1.add_argument("--bin", "--binning", dest="binning", type=float,
    #                     help="(log) binning value for numax estimate")
    ## COURTNEY - I believe the below is a global property
    g1.add_argument("--bm", "--mode", dest="bin_mode", choices=["mean", "median"],
                        help="binning mode for numax estimate (either mean or median)- also used in bg fit")
    g1.add_argument("--sw", "--smoothwidth", dest="smooth_width", type=float, 
                        help="smoothing width (muHz) for acf numax estimate step, recommend 20 for dwarfs and 5 for giants")
    g1.add_argument("--trials", dest="n_trials", type=int,
                        help="number of trials for numax estimate step")
    ## COURTNEY - what is this? - it's for the numax ACF search module
    ## flagged for removal
    g1.add_argument("--step", dest="step", type=float,
                        help="sets how much the ACF box moves (in fraction of width) during numax estimation")

    g2 = p.add_argument_group("background fit")
    g2.add_argument("--lb", "--lowerb", dest="lower_bg", type=float, 
                        help="lower frequency limit for background fit step")
    g2.add_argument("--ub", "--upperb", dest="upper_bg", type=float, 
                        help="upper frequency limit for background fit step")
    ## COURTNEY - check below, i believe it was changed
    g2.add_argument("--iw", "--indwidth", dest="ind_width", type=float,
                        help="binning width (linear ?) for background fit step")
    ## COURTNEY - check below, used in background fitting guesses
    g2.add_argument("--rms", dest="n_rms", type=int,
                     help="number of points used in the binning for calculating initial guess for harvey amplitudes")
    g2.add_argument("--laws", "--nlaws", dest="n_laws", type=int,
                     help="force this many Harvey components (default chosen by AIC/BIC)")
    g2.add_argument("--wn", "--fixwn", dest="fix_wn", action="store_true",
                     help="Fix the white noise? default False")
    g2.add_argument("--metric", choices=["aic", "bic"],
                     help="Choose which information criterion to use for bg model selection (default bic)")
    g2.add_argument("--likelihood", choices=["chi2", "gaussian"],
                help="likelihood for the background fit and model selection; chi2 (default) or gaussian (v1 behavior)")
    # g2.add_argument("--bf", "--box", dest="box_filter", type=float,
    #                     help="box smooth/filter width used in bg fit guessing step")

    g3 = p.add_argument_group("global fit")
    ## COURTNEY - check below for proper implementation
    g3.add_argument("--dnu", type=float,
                        help="initial guess for dnu, default calculated from numax")
    g3.add_argument("--lp", "--lowerp", dest="lower_ps", type=float,
                        help="lower frequency limit for numax estimate (overwrites chosen from width)")
    g3.add_argument("--up", "--upperp", dest="upper_ps", type=float, 
                        help="upper frequency limit for numax estimate (overwrites chosen from width)")
    g3.add_argument("--ew", "--exwidth", dest="ex_width", type=float, 
                        help="width used for masking the oscillation region")
    ## COURTNEY - check below
    g3.add_argument("--sm", "--smpar", dest="sm_par", type=float, 
                        help="smoothing value for the smoothed_numax (calculated from numax)")
    g3.add_argument("--sp", "--smoothps", dest="smooth_ps", type=float,
                        help="(box) smoothing value for dnu estimation, percent of dnu, default is 10 percent")
    ## COURTNEY - check below
    g3.add_argument("--thresh", dest="threshold", type=float, 
                        help="the threshold (?) used for the region around ACF in dnu estimate")
    g3.add_argument("--peak", "--peaks", dest="n_peaks", type=int,
                        help="number of peaks used in dnu estimate module")
    g3.add_argument("--weight-dnu", dest="weight_dnu", action="store_true", 
                        help="turn this on to weight the ACF in the dnu estimation step")

    g4 = p.add_argument_group("uncertainties")
    g4.add_argument("--mc", "--iter", dest="mc_iter", type=int,
                        help="number of iterations for MC uncertainty estimation (200 is typical)")
    g4.add_argument("--seed", type=int,
                        help="seed value for MC uncertainty estimate (suggest not setting unless needed)")

    g_ech = p.add_argument_group("echelle diagram")
    # g_ech.add_argument("--nox", "--nacross", dest="nox", type=int,
    #                     help="number of horizontal bins per order")
    g_ech.add_argument("--norders", dest="norders", type=int,
                        help="N orders to show, default 7, recommend an odd number so middle row contains numax")
    # g_ech.add_argument("--npb", dest="npb", type=int,
    #                     help="points per horizontal bin, alternative to --nox")
    g_ech.add_argument("--smooth-ech", dest="smooth_ech", type=float,
                        help="box filter width applied before building the echelle, percent of dnu, default 0.03")
    g_ech.add_argument("--clip-value", dest="clip_value", type=float,
                        help="clip echelle pixel values above (median + clip_value*median); 0 disables clipping")

    g5 = p.add_argument_group("housekeeping")
    # g5.add_argument("--of", "--oversample", dest="oversampling_factor", type=int,
    #                     help="oversampling factor - used for PS estimation if needed. default is 1")
    g5.add_argument("--refine", dest="refine_iters", type=int,
                        help="number of times to iterate the fitting process, set to 0 if none, default is 1")
    g5.add_argument("--overwrite", action="store_true", 
                        help="default set to False so as not overwrite previous results")
    g5.add_argument("--quiet", dest="verbose", action="store_false",
                        help="set this to True to suppress terminal output")
    g5.add_argument("--show", action="store_true", 
                        help="set to True to view output at runtime, else view from output dir")
    g5.add_argument("--debug", action="store_true",
                        help="set to True to print extensive internal diagnostics for debugging - implies verbose")
    return p


## notes for adding in general terms later
# p.add_argument("--lower", type=float, help="lower frequency limit for both the numax estimate (--lx) and the background fit (--lb)")
# p.add_argument("--upper", type=float, help="upper frequency limit for both (--ux and --ub)")

# def main(argv=None):
#     args = vars(build_parser().parse_args(argv))
#     preset = args.pop("preset", "dwarf")
#     lower, upper = args.pop("lower", None), args.pop("upper", None)
#     if lower is not None:
#         args.setdefault("lower_ex", lower)
#         args.setdefault("lower_bg", lower)
#     if upper is not None:
#         args.setdefault("upper_ex", upper)
#         args.setdefault("upper_bg", upper)
#     cfg = Config(**{**PRESETS[preset], **args})



def main(argv=None):
    args = vars(build_parser().parse_args(argv))
    # preset = args.pop("preset", "dwarf")          # sets the default to dwarf if not provided
    # cfg = Config(**{**PRESETS[preset], **args})   # args second so they override presets
    fmin, fmax = args.pop("fmin", None), args.pop("fmax", None)
    if fmin is not None:
        args.setdefault("lower_ex", fmin)
        args.setdefault("lower_bg", fmin)
    if fmax is not None:
        args.setdefault("upper_ex", fmax)
        args.setdefault("upper_bg", fmax)
    cfg = Config(**args)
    if cfg.debug:
        # print(f"# preset: {preset}")
        print(cfg)                                # print all cfg inputs
    star = Star(cfg)
    star.run()
    make_plot(star, show=cfg.show, save=cfg.save, outdir=None)


if __name__ == "__main__":
    sys.exit(main())
