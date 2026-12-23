#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gpus-per-task=1
#SBATCH --time=120:00:00
#SBATCH --mem=64G
#SBATCH --partition=l40s
#SBATCH --qos=normal
#SBATCH --nodelist=khayyam
#SBATCH --job-name="m3_conchv15_CV"
#SBATCH --container-writable
#SBATCH --container-mounts="/storage/DSH/projects/D34H/D34H_CNSt_aizoOn:/D34H_CNSt_aizoOn,/mnt/md0/data:/mnt_md0_data"
#SBATCH --container-image="/storage/DSH/projects/D34H/D34H_CNSt_aizoOn/enroot_images/D34H_CNSt_aizoOn_survival-network.sqsh"
#SBATCH --output="/storage/DSH/projects/D34H/D34H_CNSt_aizoOn/slurm_outputs/cv3m_conch-%j.out"
#SBATCH --error="/storage/DSH/projects/D34H/D34H_CNSt_aizoOn/slurm_outputs/cv3m_conch-%j.err"

cd /D34H_CNSt_aizoOn

source ./venvs/surv-prototype/bin/activate

echo "starting CONCH v1.5 training on:"
date

python3 /D34H_CNSt_aizoOn/code/frignanese/d34h-fbk-aizoon_cnst/SurvWR/main.py -config /D34H_CNSt_aizoOn/code/frignanese/d34h-fbk-aizoon_cnst/SurvWR/_src/config/config_conch_v15.yaml -sweep_config /D34H_CNSt_aizoOn/code/frignanese/d34h-fbk-aizoon_cnst/SurvWR/_src/config/CV_sweep/sweep_config_conch_v15_3.yaml
echo "ending training on:" 
date
