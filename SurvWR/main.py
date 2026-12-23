import argparse
import os
from _src.sweep_runner import SweepRunner

def validate_file(f):
    if not os.path.exists(f):
        # Argparse uses the ArgumentTypeError to give a rejection message like:
        # error: argument input: x does not exist
        raise argparse.ArgumentTypeError("{0} does not exist".format(f))
    return f



def main():
    parser = argparse.ArgumentParser(description="""Run a survival analysis experiment.""")
    # Add arguments here
    parser.add_argument(
        '--config', 
        help='Path to config file', 
        required=True, 
        type=validate_file)

    parser.add_argument(
        '--sweep_config', 
        help='Path to sweep config file for wandb', 
        default=None, 
        required=True, 
        type=validate_file)

    parser.add_argument(
        '--mode', 
        help='cv, cv_heldout, test_heldout or train_test', 
        default=None, 
        required=True)

    parser.add_argument(
        '--linear_probe',
        action='store_true',  
        help='Use linear probe instead of full model architecture',
        default=False) 

    parser.add_argument(
        '--modality', 
        help='wsi, rna or wsi_rna', 
        default=None, 
        required=True)

    parser.add_argument(
        '--ckpts_dir',
        help='Path to directory with checkpoints to test. To specify if mode is test_heldout',
        default=None,
        required=False)

    args = parser.parse_args()
    
    # Print config for clarity
    print("Running with config:")
    for k, v in vars(args).items():
        print(f"  {k}: {v}")

    # Initialize and run experiment
    sweeper = SweepRunner(
        config_path = args.config, 
        sweep_config_path = args.sweep_config,
        mode = args.mode,
        linear_probe = args.linear_probe,
        modality = args.modality,
        ckpts_dir = args.ckpts_dir)

    sweeper.run_sweep(args.mode)

# Initialize and run experiment
# sweeper = CVSweeper(config_path='/D34H_CNSt_aizoOn/code/frignanese/d34h-fbk-aizoon_cnst/config/config.yaml', sweep_config_path='/D34H_CNSt_aizoOn/code/frignanese/d34h-fbk-aizoon_cnst/config/sweep_config_grid.yaml')
# sweeper.load_data()
# sweeper.run_sweep_tuning()


# sweeper = SweepRunner(
#         config_path = 'SurvWR/_src/config/config_conch_v15.yaml', 
#         sweep_config_path = 'outputs/02_bestCV_test_byCVfolds_heldout/cv/wsi/conch_v15/patch_emb/best_config/best_config.yaml',
#         mode = 'test_heldout',
#         modality = 'wsi',
#         ckpts_dir = 'outputs/02_bestCV_test_byCVfolds_heldout/cv/wsi/conch_v15/patch_emb/best_config/checkpoints ')

# sweeper.run_sweep('test_heldout')



if __name__ == "__main__":
    main()

#  USAGE EXAMPLES
# # Run linear probe
# python main.py \
#     --config config.yaml \
#     --sweep_config sweep_config.yaml \
#     --mode cv_heldout \
#     --modality wsi \
#     --linear_probe

# # Run full model (no --linear_probe flag)
# python main.py \
#     --config config.yaml \
#     --sweep_config sweep_config.yaml \
#     --mode cv_heldout \
#     --modality wsi