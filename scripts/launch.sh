#git clone -b frignanese https://gitlab.fbk.eu/dsh/dsh_research/d34h/d34h-fbk-aizoon_cnst.git 
#git clone -b frignanese git@gitlab.fbk.eu:dsh/dsh_research/d34h/d34h-fbk-aizoon_cnst.git

cd d34h-fbk-aizoon_cnst

pip install virtualenv
virtualenv surv-prototype 
source surv-prototype/bin/activate

pip install -r requirement.txt

mkdir -p ./data/TCGA-GBM/patch_embeddings_UNI/UNI2_features
mkdir -p ./outputs/models

mv TCGA-GBM_OS_WSI-mRNA-info.csv data/
mv TCGA-GBM_clinical_patient_bcr-xml.csv data/

huggingface-cli login --token 

dataset_name=TCGA 
project_name=TCGA-GBM
local_dir=data/TCGA-GBM/patch_embeddings_UNI/UNI2_features # where to save downloaded features

huggingface-cli download MahmoodLab/UNI2-h-features ${dataset_name}/${project_name}.tar.gz --repo-type dataset --local-dir $local_dir
tar -xvzf data/TCGA-GBM/patch_embeddings_UNI/UNI2_features/TCGA/TCGA-GBM.tar.gz
mv TCGA-* data/TCGA-GBM/patch_embeddings_UNI/UNI2_features/

python3 main_wsi_bin.py

