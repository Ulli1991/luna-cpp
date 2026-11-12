#!/bin/bash
#SBATCH -J fp32ana
#SBATCH -p general
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=36
#SBATCH --mem=110G
#SBATCH --time=01:00:00
cd /raven/u/uli/luna-cpp-fp32/runs-fp32
/u/uli/jax-env/bin/python -u analyse.py set
