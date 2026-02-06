#!/bin/bash
# Partition to use - generally not needed
#SBATCH -p MAIN
#SBATCH --time=48:0:0
#SBATCH -n 1
#SBATCH -J QC
#SBATCH --requeue 

echo $SLURM_NTASKS > nodes.info
srun hostname >> nodes.info
echo $USER >> nodes.info
pwd >> nodes.info

/sharedscratch/bc537/git_ansatz/softwarewales/GMIN/builds/gfortran/ANSATZGMIN > output