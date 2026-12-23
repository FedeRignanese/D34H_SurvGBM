#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-task=0
#SBATCH --time=120:00:00
#SBATCH --mem=32G
#SBATCH --partition=l40s
#SBATCH --qos=normal
#SBATCH --nodelist=khayyam
#SBATCH --job-name="md0_copy_data"
#SBATCH --container-writable
#SBATCH --container-mounts="/storage/DSH/projects/D34H/D34H_CNSt_aizoOn:/D34H_CNSt_aizoOn,/mnt/md0/data:/mnt_md0_data"
#SBATCH --container-image="/storage/DSH/projects/D34H/D34H_CNSt_aizoOn/enroot_images/D34H_CNSt_aizoOn_survival-network.sqsh"
#SBATCH --output="/storage/DSH/projects/D34H/D34H_CNSt_aizoOn/slurm_outputs/md0_copy-%j.out"
#SBATCH --error="/storage/DSH/projects/D34H/D34H_CNSt_aizoOn/slurm_outputs/md0_copy-%j.err"

echo "Creating dir /mnt_md0_data/frignanese"
mkdir -p /mnt_md0_data/frignanese/D34H_CNSt_aizoOn
cd /mnt_md0_data/frignanese/D34H_CNSt_aizoOn

echo "Copying GIGA slide embeddings"
cp -r /D34H_CNSt_aizoOn/data/TCGA-GBM/slide_embeddings_gigapath slide_embeddings_gigapath

echo "Copying GIGA patch embeddings"
cp -r /D34H_CNSt_aizoOn/data/TCGA-GBM/patch_embeddings_gigapath patch_embeddings_gigapath

echo "Copying UNIv2 patch embeddings"
cp -r /D34H_CNSt_aizoOn/data/TCGA-GBM/patch_embeddings_UNI patch_embeddings_univ2

echo "Copying ResNet50 patch embeddings"
cp -r /D34H_CNSt_aizoOn/data/TCGA-GBM/patch_embeddings_resnet50 patch_embeddings_resnet50

echo "Copying Titan patch embeddings"
cp -r /D34H_CNSt_aizoOn/data/TCGA-GBM/titan_GBM/20x_512px_0px_overlap/slide_features_titan slide_embeddings_titan

echo "Copying Conch_v1 patch embeddings"
cp -r /D34H_CNSt_aizoOn/data/TCGA-GBM/titan_GBM/20x_512px_0px_overlap/features_conch_v15 patch_embeddings_conch_v15