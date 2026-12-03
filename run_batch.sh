#!/bin/bash
# usage: ./run_batch.sh [pysyd options ...]
# runs every star in star_names.txt (one name per line) with the same options
# e.g.   ./run_batch.sh --overwrite --lx 1 --lb 1 --norders 11 --mc 100
while read -r star_name; do
    [ -z "$star_name" ] && continue
    echo "=== $star_name ==="
    python -m pysyd_v2.cli --star "$star_name" "$@" || echo "FAILED: $star_name" >> failed.txt
done < star_names.txt
