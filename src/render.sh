#!/bin/bash
# Renders everything on a GPU machine: src/render.sh <out root> <samples>
O=$1; N=${2:-128}; B="blender -b film.blend --python-exit-code 1 -P"
run(){ $B src/film.py -- --gpu 1 --cfg $1 --frames 0-383 --step $2 --shard $3 --samples $N --out $O/$1 > $O/log_$1_${3/\//of}.txt 2>&1; }
mkdir -p $O; T0=$(date +%s)
for c in wide tall; do $B src/lineup.py -- --cfg $c --mode anchors --scale 10 --out $O >/dev/null 2>&1 & done
for i in 0 1 2; do run wide 1 $i/3 & done; wait
for c in wide tall; do for m in clean cut lineup; do $B src/lineup.py -- --gpu 1 --cfg $c --mode $m --samples 256 --out $O > $O/log_${c}_$m.txt 2>&1 & done; done
for i in 0 1; do run tall 2 $i/2 & done; wait
echo ALLDONE $(( $(date +%s)-T0 ))s > $O/done.txt
