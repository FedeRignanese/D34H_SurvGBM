#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-task=1
#SBATCH --time=120:00:00
#SBATCH --mem=64G
#SBATCH --partition=l40s
#SBATCH --qos=normal
#SBATCH --nodelist=maryam
#SBATCH --job-name="cv_heldout_best"
#SBATCH --container-writable
#SBATCH --container-mounts="/storage/DSH/projects/D34H/D34H_CNSt_aizoOn:/D34H_CNSt_aizoOn,/mnt/md0/data:/mnt_md0_data"
#SBATCH --container-image="/storage/DSH/projects/D34H/D34H_CNSt_aizoOn/enroot_images/D34H_CNSt_aizoOn_survival-network.sqsh"
#SBATCH --output="/storage/DSH/projects/D34H/D34H_CNSt_aizoOn/slurm_outputs/cv_heldout_best-%j.out"
#SBATCH --error="/storage/DSH/projects/D34H/D34H_CNSt_aizoOn/slurm_outputs/cv_heldout_best-%j.err"

cd /D34H_CNSt_aizoOn

source ./venvs/surv-prototype/bin/activate

echo "starting held-out test UNI training on:"
date

BASEPATH="/D34H_CNSt_aizoOn/code/frignanese/d34h-fbk-aizoon_cnst/SurvWR"

python3 ${BASEPATH}$/main.py \
    --config ${BASEPATH}$/_src/config/config_uni_v2.yaml \
    --sweep_config ${BASEPATH}$/_src/config/exp02/BestConfigs_sweep/multi_sweep_config_uni.yaml \
    --mode 'cv_heldout' \
    --modality 'wsi'

echo "ending training on:" 
date
