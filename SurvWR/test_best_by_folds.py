# Script to get heldout test results loading best checkpoints by fold for each model and modality
import pandas as pd
from pathlib import Path

from _src.sweep_runner import SweepRunner

CONFIGS_DIR = Path('/D34H_CNSt_aizoOn/code/frignanese/d34h-fbk-aizoon_cnst/SurvWR/_src/config')
SWEEP_CONFIGS_DIR = Path('/D34H_CNSt_aizoOn/code/frignanese/d34h-fbk-aizoon_cnst/SurvWR/_src/config/exp02/BestConfigs_sweep')
CKPTS_BASE_PATH = Path('/D34H_CNSt_aizoOn/code/frignanese/d34h-fbk-aizoon_cnst/outputs/02_bestCV_test_byCVfolds_heldout')

MODE = 'test_heldout'

# Find all best_config dirs (excluding sweeps)
best_config_dirs = [p for p in CKPTS_BASE_PATH.rglob('best_config') if 'sweeps' not in p.parts]

# Parse into structured data
records = []
for bc_dir in best_config_dirs:
    parts = bc_dir.relative_to(CKPTS_BASE_PATH).parts
    # parts = ('cv', 'wsi', 'gigapath', 'patch_emb', 'best_config')
    
    modality = parts[1]
    model = parts[2]
    emb_type = parts[3]
    
    # Build config name based on model and emb_type
    if model == 'gigapath':
        config_suffix = 'giga_patch' if emb_type == 'patch_emb' else 'giga_slide'
    else:
        config_suffix = model

    sweep_config_prefix = 'multi_sweep_config' if modality == 'wsi_rna' else 'sweep_config'
    
    records.append({
        'modality': modality,           # wsi or wsi_rna
        'model': model,                 # resnet, gigapath, conch, titan, uni
        'emb_type': emb_type,           # patch_emb or slide_emb
        'config_path': CONFIGS_DIR / f"config_{config_suffix}.yaml",
        'sweep_config_path': SWEEP_CONFIGS_DIR / f"{sweep_config_prefix}_{config_suffix}.yaml",
        'checkpoints_dir': bc_dir / 'checkpoints',
    })

df = pd.DataFrame(records)

# Verify all paths exist
for _, row in df.iterrows():
    if not row['config_path'].exists():
        print(f"⚠️ Missing config: {row['config_path']}")
    if not row['sweep_config_path'].exists():
        print(f"⚠️ Missing sweep config: {row['sweep_config_path']}")
    if not row['checkpoints_dir'].exists():
        print(f"⚠️ Missing checkpoints: {row['checkpoints_dir']}")


# Iterate over all experiment combinations from the DataFrame
for idx, row in df.iterrows():
    print(f"\n{'='*60}")
    print(f"Running: {row['modality']} / {row['model']} / {row['emb_type']}")
    print(f"{'='*60}")
    
    # Initialize and run experiment
    sweeper = SweepRunner(
        config_path=str(row['config_path']),
        sweep_config_path=str(row['sweep_config_path']),
        mode=MODE,
        linear_probe=False,
        modality=row['modality'],
        ckpts_dir=str(row['checkpoints_dir'])
    )
    
    sweeper.run_sweep(MODE)

