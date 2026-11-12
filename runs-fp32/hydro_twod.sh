#!/bin/bash
# probe-fp32: double against float geometry presets on one gpudev node, four streams on four A100.
#SBATCH -J fp32hydro
#SBATCH -p gpu1
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=120G
#SBATCH --time=00:15:00
source /etc/profile.d/modules.sh
module purge; module load gcc/14 cuda/13.0 hdf5-serial
cd /raven/u/uli/luna-cpp-fp32
o=runs-fp32/set; mkdir -p $o; mkdir -p $o bin-$SLURM_JOB_ID; b=bin-$SLURM_JOB_ID
cp build-cuda/hydro_* $b/
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm --format=csv,noheader; nvidia-smi --query-gpu=timestamp,clocks.sm --format=csv,noheader -l 20 > $o/clock-$SLURM_JOB_ID.csv &
P="double geo32 mixed low"
(true
 for n in 32 64 128 256; do for m in static moving; do for p in $P; do
   echo "precision=$p"; $b/hydro_wave2d_fp32 $n 1e-8 $m $p --out=$o/wave2d_1e-8_${n}_${m}_$p.npy
 done; done; done) > $o/twod.out 2>&1
