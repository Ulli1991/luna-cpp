#!/bin/bash
# probe-fp32: double against float geometry presets on one gpudev node, four streams on four A100.
#SBATCH -J fp32hydro
#SBATCH -p gpu1
#SBATCH --gres=gpu:a100:4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=240G
#SBATCH --time=00:15:00
source /etc/profile.d/modules.sh
module purge; module load gcc/14 cuda/13.0 hdf5-serial
cd /raven/u/uli/luna-cpp-fp32
o=runs-fp32/$SLURM_JOB_ID; mkdir -p $o bin-$SLURM_JOB_ID; b=bin-$SLURM_JOB_ID
cp build-cuda/hydro_* $b/
nvidia-smi --query-gpu=name,clocks.sm --format=csv,noheader
P="double geo32 mixed low"
(export CUDA_VISIBLE_DEVICES=0
 for m in static moving; do for p in $P; do
   mv=""; [[ $m == moving ]] && mv=--moving
   echo "== sedov 128 $m $p"; $b/hydro_sedov 128 jittered $mv --precision=$p --snapshots=1 --out=$o/sedov128_${m}_$p | grep -vE "^  "
 done; done) > $o/sedov.out 2>&1 &
(export CUDA_VISIBLE_DEVICES=1
 for nx in 64 128; do for m in static moving; do for p in $P; do
   mv=""; [[ $m == moving ]] && mv=--moving
   $b/hydro_wave3d vortex $nx $mv --precision=$p --out=$o/vortex_${nx}_${m}_$p.npy
 done; done; done) > $o/vortex.out 2>&1 &
(export CUDA_VISIBLE_DEVICES=2
 for amp in 1e-3 1e-6; do for nx in 64 128; do for m in static moving; do for p in $P; do
   mv=""; [[ $m == moving ]] && mv=--moving
   $b/hydro_wave3d sound $nx $mv --amp=$amp --precision=$p --out=$o/sound_${amp}_${nx}_${m}_$p.npy
 done; done; done; done) > $o/sound.out 2>&1 &
(export CUDA_VISIBLE_DEVICES=3
 for n in 32 64 128 256; do for m in static moving; do for p in $P; do
   echo "precision=$p"; $b/hydro_wave2d_fp32 $n 1e-8 $m $p --out=$o/wave2d_1e-8_${n}_${m}_$p.npy
 done; done; done
 for n in 256 512; do for m in static moving; do for p in $P; do
   mv=""; [[ $m == moving ]] && mv=--moving
   echo "== kh $n $m $p"; $b/hydro_kh2d $n $mv --precision=$p --out=$o/kh_${n}_${m}_$p | grep -E "^(ours|run|totals|stopped)"
 done; done; done) > $o/twod.out 2>&1 &
wait
