#!/bin/bash
#
#SBATCH --job-name=Extract_image_feature
#SBATCH --output=logs/slurm_%j.log
#
#SBATCH --ntasks=1
#SBATCH --time=60:00
#SBATCH --mem=2G

ml gcc/11.3.0
ml python/3.10.4
ml openmpi/4.1.4
#ml pytorch/1.12.1
ml numpy/1.22.3-scipy-bundle-2022.05

source /fred/oz978/ctaylor/virtualenvs/bin/activate

python --version
which python


python feature_extraction.py -batch_size 1000 -start_index "$1"



