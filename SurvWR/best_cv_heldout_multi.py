from pathlib import Path
import os
# from _src.sweep_runner import SweepRunner
from _src.sweep_runner import SweepRunner


CONFIGS_DIR = Path('/D34H_CNSt_aizoOn/code/frignanese/d34h-fbk-aizoon_cnst/SurvWR/_src/config')
SWEEP_CONFIGS_DIR = Path('/D34H_CNSt_aizoOn/code/frignanese/d34h-fbk-aizoon_cnst/SurvWR/_src/config/exp02/BestConfigs_sweep')

MODE = 'cv_heldout'
    
for model_suffix in ['resnet50', 'uni_v2', 'conch_v15', 'titan', 'giga_patch']: #['giga_slide','resnet50', 'uni_v2', 'conch_v15', 'titan', 'giga_patch']:
    
    config_path = CONFIGS_DIR / f"config_{model_suffix}.yaml"
    if not config_path.exists():
        print(f"❌ Missing: {config_path}")
        continue  # Skip this model if config doesn't exist
    else:
        print(f"✓ Found: {config_path.name}")
    
    for modality in ['wsi_rna']:
        # Determine sweep config prefix based on modality
        sweep_config_prefix = 'multi_sweep_config' if modality == 'wsi_rna' else 'sweep_config'
        
        # Build sweep path INSIDE the modality loop with correct prefix
        sweep_path = SWEEP_CONFIGS_DIR / f"{sweep_config_prefix}_{model_suffix}.yaml"
        
        if not sweep_path.exists():
            print(f"❌ Missing sweep config: {sweep_path}")
            continue  # Skip this combination if sweep config doesn't exist
        else:
            print(f"✓ Found sweep config: {sweep_path.name}")
        
        print(f"\n{'='*60}")
        print(f"Running: {model_suffix} | {modality} | Linear Probe: False")
        print(f"{'='*60}\n")
        
        sweeper = SweepRunner(
            config_path=str(config_path),  
            sweep_config_path=str(sweep_path),  
            mode=MODE,
            linear_probe=False,
            modality=modality,
            ckpts_dir=None  
        )

        sweeper.run_sweep(MODE)
        
        print(f"\n✅ Completed: {model_suffix} | {modality}\n")