# How to run this 

Put your lc or psd into the data folder (with _LC.txt or _PS.txt, if not then it will try _LC.csv and _PS.csv), then run this in the lowest level directory (where data, results, and pysyd_v2 live).

Run this in the terminal:
```
python -m pysyd_v2.cli --star [lc/psd name]
```

# (Minimal) options you may want to try

--fmin [x] will set a lower frequency limit to all modules that use the full PSD
--fmax [x] will set an upper frequency limit to all modules that use the full PSD

--show will show the output figures to you rather than just saving them

--overwrite will prevent you from having 100 files if you keep rerunning

--norders [x] will set the number of orders displayed in the echelle (default 7)

--refine [x] will set the number of iterations the bg fit does after finding a new numax (default 1)

--sp [x] changes the percent of (predicted) dnu that the dnu estimator will smooth by. Default 0.05

# Very simple batch mode (temporary, will be edited)

Runs pySYD v2 on a bunch of stars, one after the other, with the same options for all of them.

## Setup
1. Put the star names in `star_names.txt`, one per line (no blank lines at the end if you can help it).
2. Make the script runnable once: `chmod +x run_batch.sh`
3. Run it from the folder you'd normally run `python -m pysyd_v2.cli` from, so it finds your `data/` folder.

## Run it

```
./run_batch.sh --overwrite --lx 1 --lb 1 --norders 11 --mc 100
```

Everything after `./run_batch.sh` is passed straight to `pysyd_v2.cli` for every star, so use the same flags you'd use for a single star. You don't need `--star`, the script adds that. We recommend not adding --show, else you'll have to close all outputs before it continues. Nothing is added for you: if you want old results overwritten, put `--overwrite` in yourself.

