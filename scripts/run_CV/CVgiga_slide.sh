#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gpus-per-task=1
#SBATCH --time=120:00:00
#SBATCH --mem=64G
#SBATCH --partition=h100
#SBATCH --qos=normal
#SBATCH --nodelist=gauss
#SBATCH --job-name="m_sgiga_CV"
#SBATCH --container-writable
#SBATCH --container-mounts="/storage/DSH/projects/D34H/D34H_CNSt_aizoOn:/D34H_CNSt_aizoOn,/mnt/md0/data:/mnt_md0_data"
#SBATCH --container-image="/storage/DSH/projects/D34H/D34H_CNSt_aizoOn/enroot_images/D34H_CNSt_aizoOn_survival-network.sqsh"
#SBATCH --output="/storage/DSH/projects/D34H/D34H_CNSt_aizoOn/slurm_outputs/cv_giga_slide-%j.out"
#SBATCH --error="/storage/DSH/projects/D34H/D34H_CNSt_aizoOn/slurm_outputs/cv_giga_slide-%j.err"

cd ../D34H_CNSt_aizoOn

source ./venvs/surv-prototype/bin/activate

echo "starting GIGA SLIDE training on:"
date

python3 /D34H_CNSt_aizoOn/code/frignanese/d34h-fbk-aizoon_cnst/SurvWR/main.py -config /D34H_CNSt_aizoOn/code/frignanese/d34h-fbk-aizoon_cnst/SurvWR/_src/config/config_giga_slide.yaml -sweep_config /D34H_CNSt_aizoOn/code/frignanese/d34h-fbk-aizoon_cnst/SurvWR/_src/config/CV_sweep/sweep_config_giga_slide.yaml

echo "ending training on:" 
date