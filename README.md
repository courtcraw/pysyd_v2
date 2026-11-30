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

--sp [x] changes the percent of (predicted) dnu that the dnu estimator will smooth by. Default 0.1, may want to reduce to 0.05 if echelle looks wrong.

