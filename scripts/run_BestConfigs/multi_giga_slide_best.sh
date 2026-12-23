#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-task=1
#SBATCH --time=120:00:00
#SBATCH --mem=48G
#SBATCH --partition=l40s
#SBATCH --qos=normal
#SBATCH --nodelist=khayyam
#SBATCH --job-name="test_m_sgiga_OS_train"
#SBATCH --container-writable
#SBATCH --container-mounts="/storage/DSH/projects/D34H/D34H_CNSt_aizoOn:/D34H_CNSt_aizoOn,/mnt/md0/data:/mnt_md0_data"
#SBATCH --container-image="/storage/DSH/projects/D34H/D34H_CNSt_aizoOn/enroot_images/D34H_CNSt_aizoOn_survival-network.sqsh"
#SBATCH --output="/storage/DSH/projects/D34H/D34H_CNSt_aizoOn/slurm_outputs/test_m_giga_slide-%j.out"
#SBATCH --error="/storage/DSH/projects/D34H/D34H_CNSt_aizoOn/slurm_outputs/test_m_giga_slide-%j.err"

cd /D34H_CNSt_aizoOn

source ./venvs/surv-prototype/bin/activate

echo "starting best held-out test GIGA SLIDE training on:"
date

python3 /D34H_CNSt_aizoOn/code/frignanese/d34h-fbk-aizoon_cnst/SurvWR/main.py -config /D34H_CNSt_aizoOn/code/frignanese/d34h-fbk-aizoon_cnst/SurvWR/_src/config/config_giga_slide.yaml -sweep_config /D34H_CNSt_aizoOn/code/frignanese/d34h-fbk-aizoon_cnst/SurvWR/_src/config/exp02/BestConfigs_sweep/multi_sweep_config_giga_slide.yaml

echo "ending training on:" 
date