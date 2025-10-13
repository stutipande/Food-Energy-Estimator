#!/bin/bash

for i in $(seq 0 1000 100000); do
	echo "Running batch for $i"
	sbatch feature_extract.sh "$i"
done
