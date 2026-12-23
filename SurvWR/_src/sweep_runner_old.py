# general
import yaml
from types import SimpleNamespace
import os
from pathlib import Path
import psutil, time
from datetime import datetime
import threading
import pickle
import multiprocessing as mp

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import wandb
#sklearn
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
# torch
import torch
import torch.multiprocessing as tmp
from torch.optim.lr_scheduler import LinearLR
from torch.utils.data import DataLoader
#timm
from timm.scheduler.cosine_lr import CosineLRScheduler
# local modules
from _src.utils.helpers import generate_experiment_name, universal_collate, get_logger, set_seed, remove_trailing_zeros, compute_grid_combinations
from _src.utils.metrics import initialize_metrics_info, log_fold_epoch_metrics_to_wandb
from _src.utils.data import split_wsi_metadata_by_center, get_patients_by_available_modality, load_mRNA_embeddings_df, load_survival_data, load_clinical_data, load_wsi_metadata, get_preprocessor, collect_all_embeddings
from _src.utils.plotting import run_umap, plot_wsi_latent_umap

from _src.datasets import SlideWSIDataset, MultimodalSlideDataset
from _src.trainer import Trainer
from _src.models.fusion import FusionWrapper 
from _src.models.deephazard import DeepHazardPT
from _src.models.cox import LinearCoxProbe
from _src.models.amil import AttentionMIL, MILEncoder

# from utils.helpers import generate_experiment_name, universal_collate, get_logger, set_seed, remove_trailing_zeros, compute_grid_combinations
# from utils.metrics import initialize_metrics_info, log_fold_epoch_metrics_to_wandb
# from utils.data import split_wsi_metadata_by_center, get_patients_by_available_modality, load_mRNA_embeddings_df, load_survival_data, load_clinical_data, load_wsi_metadata, get_preprocessor, collect_all_embeddings
# from utils.plotting import run_umap, plot_wsi_latent_umap

# from datasets import SlideWSIDataset, MultimodalSlideDataset
# from trainer import Trainer
# from models.fusion import FusionWrapper 
# from models.deephazard import DeepHazardPT
# from models.amil import AttentionMIL, MILEncoder



sklearn.set_config(transform_output="pandas")


def _load_configs(config_path: str = "config/config.yaml", sweep_config_path: str = "config/sweep_config.yaml"):
    """Load config YAMLs; return (SimpleNamespace, dict)."""
    cfg_p = Path(config_path).expanduser().resolve()
    sweep_p = Path(sweep_config_path).expanduser().resolve()

    if not cfg_p.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_p}")
    if not sweep_p.is_file():
        raise FileNotFoundError(f"Sweep config file not found: {sweep_p}")

    with open(cfg_p, "r") as f:
        cfg = SimpleNamespace(**(yaml.safe_load(f) or {}))
    with open(sweep_p, "r") as f:
        sweep_cfg = yaml.safe_load(f) or {}

    return cfg, sweep_cfg

def _load_yaml_as_namespace(path: Path):
    with open(path, "r") as f:
        d = yaml.safe_load(f) or {}
    return SimpleNamespace(**d), d


def get_scheduler(optimizer, scheduler_name, restart=False, warmup=False):
    if scheduler_name is None:
        scheduler = None
    else:
        if scheduler_name.lower() == 'linear':
            scheduler = LinearLR(optimizer, start_factor=0.3, total_iters=30)
        elif scheduler_name.lower() == 'cosine':
            if restart:
                if warmup:
                    scheduler = CosineLRScheduler(optimizer, t_initial=30, lr_min=1e-6, warmup_t=10, warmup_lr_init=1e-7, cycle_limit=50, t_in_epochs=True)
                else:
                    scheduler = CosineLRScheduler(optimizer, t_initial=30, lr_min=1e-6, warmup_t=0, warmup_lr_init=0, cycle_limit=50, t_in_epochs=True)
            else:
                if warmup:
                    scheduler = CosineLRScheduler(optimizer, t_initial=30, lr_min=1e-6, warmup_t=10, warmup_lr_init=1e-7, cycle_limit=1, t_in_epochs=True)
                else:
                    scheduler = CosineLRScheduler(optimizer, t_initial=30, lr_min=1e-6, warmup_t=0, warmup_lr_init=0, cycle_limit=1, t_in_epochs=True)
        else:
            raise ValueError(f"Unknown scheduler: {scheduler_name}. Supported schedulers are: 'cosine', 'linear'.")
    return scheduler


def _log_usage(interval=60, logger=None):
    """ Log CPU, RAM, GPU usage at regular intervals."""
    proc = psutil.Process(os.getpid())

    while True:
        rss = proc.memory_info().rss / 1024**2  # MB
        cpu = proc.cpu_percent(interval=None)
        gpu_stats = ""
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                allocated = torch.cuda.memory_allocated(i) / 1024**2
                reserved = torch.cuda.memory_reserved(i) / 1024**2
                gpu_stats += f" | GPU{i}: {allocated:.0f}/{reserved:.0f} MB"
        message = f"[{datetime.now().strftime('%H:%M:%S')}] CPU: {cpu:.1f}% | RAM: {rss:.1f} MB{gpu_stats}"
        if logger:
            logger.info(message)
        else:
            print(message)
        time.sleep(interval)



class SweepRunner:

    def __init__(self, config_path, sweep_config_path, mode, modality, linear_probe=False, ckpts_dir=None):         
        # Load configs files
        self.gconfig, self.sweep_config = _load_configs(config_path, sweep_config_path)
        self.mode = mode                    # cv or cv_heldout or test_heldout or train_test 
        self.best_ckpts_dir = Path(ckpts_dir) if ckpts_dir else None     # only for test_heldout mode, dir with best per-fold ckpts to test
        
        # If mode CV, track best overall config across sweep
        if self.mode in ('cv', 'cv_heldout'):
            self.best_cv_config = {
                'sweep_id': None,
                'n_cfg': None,
                'config': None,
                'avg_val_c_index': -1.0,
                'std_val_c_index': None,
            }
        else:
            self.best_cv_config = None

        self.linear_probe = linear_probe
        
        self.modality = modality
        self.fusion = self.gconfig.FUSION
        
        
        self.wandb_proj_name = f"{self.gconfig.WANDB_PROJ_NAME}_{self.mode}" 
        # Set up directory for sweep results
        self.sweep_name = generate_experiment_name()  # uniquely identifies a sweep (a hyperparameter search). Before setting seed to get eah time a different name
        self._set_sweep_dir()
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # set_seed(self.gconfig.SEED)
        self._use_wandb(os.environ.get("WANDB_API_KEY"))
        # Logger for current experiment (sweep)
        self.logger = get_logger(filepath = self.sweep_dir / f'{self.sweep_name}_log.txt')


    def run_sweep(self, mode):
        '''
        Start wandb sweep. 
        Mode: 
        - cv (train/val by CV folds) 
        - cv_heldout (train/val + held-out test, by CV folds) 
        - test_heldout (load best models by CV folds + test on held-out) 
        - train_test (train on full train set, test on held-out set)
        '''
        self._load_data(validation_mode = mode)
        # Track memory usage
        threading.Thread(target=_log_usage, args=(60, self.logger), daemon=True).start()
        # Update sweep config with params from global config
        self._update_sweep_config()

        # Choose run function based on mode
        if mode in ['cv', 'cv_heldout']:
            run_f = self._CV_wandb_run 
        elif mode in ['test_heldout']:
            run_f = self._test_heldout_byfolds_wandb_run
        # elif self.mode in ['train_test']:
        #     run_f = self._train_test_wandb_run
        else:
            raise ValueError(f"Unknown mode '{mode}'. Expected 'cv' or 'train_test'.")
        
        self.sweep_id = wandb.sweep(self.sweep_config, project=self.wandb_proj_name)
        self.logger.info(f"Initializing sweep - Mode: {mode} | ID: {self.sweep_id}")

        # Start the sweep
        if self.sweep_config['method'] == 'random':
            wandb.agent(self.sweep_id, function=run_f, count=self.gconfig.N_RUNS_WANDB)
        if self.sweep_config['method'] == 'grid':
            n_runs, _ = compute_grid_combinations(self.sweep_config)
            wandb.agent(self.sweep_id, function=run_f, count=n_runs)

    def _init_metrics_and_folds_iterator(self):
        """Initialize dictionaries to store evaluation metrics across folds and epochs."""
        metrics_splits = ['train', 'val', 'test'] if self.heldout_eval else ['train', 'val']
        if not self.gconfig.BEST_FOLDS_IDX or self.gconfig.BEST_FOLDS_IDX is None:
            folds_iterator = range(self.sconfig.n_folds)
            self.epoch_metrics_cumulator, self.metrics_history = initialize_metrics_info(task=self.gconfig.TASK, n_epochs=self.sconfig.n_epochs, splits=metrics_splits, n_folds=self.sconfig.n_folds)
        else:
            folds_iterator = self.gconfig.BEST_FOLDS_IDX
            self.epoch_metrics_cumulator, self.metrics_history = initialize_metrics_info(task=self.gconfig.TASK, n_epochs=self.sconfig.n_epochs, splits=metrics_splits, n_folds=len(self.gconfig.BEST_FOLDS_IDX))
        return folds_iterator




    def _CV_wandb_run(self):
        """Run CV with single hyperparam combination from wandb sweep config."""      
        self.heldout_eval = True if self.mode == 'cv_heldout' else False                  # only cv_heldout tests every config

        # Set seed (each hyperparams combination should use same seed)
        set_seed(self.gconfig.SEED)
        torch.cuda.empty_cache() 

        # set wandb run
        jbt_prefix = 'LP' if self.linear_probe else ''
        jbp_suffix = 'CVHeldoutTest' if self.heldout_eval else 'CV'
        
        run = wandb.init(project = self.wandb_proj_name, job_type = f'{jbt_prefix}_{jbp_suffix}')
        
        run_n = run.name.split("-")[-1]
        run.name = f"{self.sweep_name}__cfg{run_n}"
        self.logger.info(f"Run id: {run.id} | Run name: {run.name}")

        # Set directories for local saving of results 
        # Set directories for local saving of results 
        if self.linear_probe:
            run_dir = self.sweep_dir / "linear_probe" / f"cfg{run_n}_{run.id}"
        else:
            run_dir = self.sweep_dir / f"cfg{run_n}_{run.id}"   # Directory for current run (single hyperparams comb)
        self._set_run_subdirs(run_dir)

        # get current sweep config
        self.sconfig = wandb.config
        
        # Initialize dictionaries storing evaluation metrics
        folds_iterator = self._init_metrics_and_folds_iterator()

        mode_str = "LINEAR PROBING" if self.linear_probe else self.mode
        self.logger.info(f" =============================== {mode_str} start for curr. hyperparams combination ===============================")
    
        self.best_models_per_fold = {'checkpoints': {}, 'epochs': {}}       # for each fold, store best model ckpt path and epoch
        test_metrics_per_fold = [] 

        for fold_idx, fold in enumerate(folds_iterator): 
            self.logger.info(f"--------------------- Fold {fold} ---------------------")
            
            self._build_fold_datasets(fold, self.heldout_eval) # build train/val/test datasets for current fold
            
            # ========== MODEL INITIALIZATION (different for linear probe) ==========
            if self.linear_probe:
                # # Simple linear probe
                # input_dim = self.wsi_dim
                # patch_emb = True if self.gconfig.EMB_GRANULARITY.lower() == 'patch' else False
                # self.model = LinearCoxProbe(input_dim=input_dim,
                #                             patch_emb=patch_emb,
                #                             use_bias=False,
                #                             optimizer=self.sconfig.optimizer,
                #                             lr=self.sconfig.lr,
                #                             l2=self.sconfig.l2).to(self.device)
                
                # self.logger.info(f"Using LINEAR PROBE: {input_dim} -> 1")

                self.model = self.init_linear_probe_model()
                
            else:
                # Full model architecture
                self.model = self.init_model(modality = self.modality,
                                         embed_granularity = self.gconfig.EMB_GRANULARITY.lower(),
                                         repr_granularity = self.gconfig.REPR_GRANULARITY.lower(), 
                                         fusion_name = self.fusion, 
                                         fusion_dim = self.fusion_dim,
                                         rna_dim = self.rna_dim,
                                         clin_dim = None).to(self.device)
            
            
            # Save model params 
            if fold_idx==0:
                self.tot_trainable_params = self.model.get_params_summary(save=True, save_dir=self.run_configs_dir)
            
            # Set scheduler
            if self.linear_probe:
                self.lr_scheduler = None  # No scheduler needed for linear probe
                self.early_stop = False
            else:
                self.lr_scheduler = get_scheduler(
                    self.model.optimizer, 
                    scheduler_name=self.sconfig.lr_scheduler, 
                    restart=self.sconfig.lr_restart, 
                    warmup=self.sconfig.lr_warmup
                )
                self.early_stop = self.sconfig.early_stop
            # self.run.watch(self.model, log='all')
            self.training_mode = self._get_training_mode(self.model)       # BGD vs accumulated BGD (with batch_size = 1)
            self.batch_size = self._get_batch_size(self.training_mode)     # batch_size vs 1 

            # -------------- DATALOADERS -------------
            if self.heldout_eval:
                train_dl, val_dl, test_dl = self._create_dataloaders(
                    train_ds=self.train_ds, 
                    val_ds=self.val_ds, 
                    test_ds=self.test_ds, 
                    batch_size=self.batch_size, 
                    num_workers=16
                )
            else:
                train_dl, val_dl, _ = self._create_dataloaders(
                    train_ds=self.train_ds, 
                    val_ds=self.val_ds, 
                    test_ds=None, 
                    batch_size=self.batch_size, 
                    num_workers=16
                )
        
            #--------------------- Start train & test on fold i ---------------------------#
            trainer = Trainer(
                gconfig = self.gconfig, 
                sweep_config = self.sconfig, 
                # model and training params
                model = self.model, 
                training_mode = self.training_mode,
                early_stop = self.early_stop, 
                batch_size = self.batch_size,
                scheduler = self.lr_scheduler,
                device = self.device, 
                # Metrics
                epoch_metrics_cumulator = self.epoch_metrics_cumulator, 
                metrics_history = self.metrics_history, 
                # logging
                logger = self.logger)
            
            self.logger.info(f"- Training start")
            
            save_fold_ckpt = True if self.heldout_eval else False
            # Train + validate model
            self.model, self.fold_ckpt = trainer.train(train_dl = train_dl, 
                                                       val_dl = val_dl,
                                                       fold = fold_idx,
                                                       save_checkpoints = save_fold_ckpt,
                                                       ckpt_path = self.run_ckpt_dir) # save models checkpoints by fold only cv_heldout (to test on helddout each cv model)
            
            self.logger.info(f"- Training done for fold {fold_idx}.")

            # accumulate ckpts for this config over folds
            self.best_models_per_fold['checkpoints'][f"f{fold_idx}"] = self.fold_ckpt
            self.best_models_per_fold['epochs'][f"f{fold_idx}_epoch"] = trainer.save_epoch

            # Plot learning rate scheduling 
            if (fold_idx == 0) and (self.lr_scheduler is not None):
                plt.plot(trainer.lr_per_epoch['epoch'], trainer.lr_per_epoch['lr'])
                plt.title('Learning Rate scheduling')
                plt.savefig(os.path.join(self.sweep_dir, f"lr_scheduling.pdf"), dpi=300, bbox_inches='tight')
                plt.close()
            
            
            
            # ---------------HELD-OUT TESTING ---------------
            fold_test_metrics = None
            if self.heldout_eval and test_dl is not None:
                self.logger.info(f"- Testing trained model on external test set (fold {fold_idx})...")
                fold_test_metrics = trainer.test(test_dl)  
                self.logger.info(f"Test metrics (best model) for fold {fold_idx}: {fold_test_metrics}")
                test_metrics_per_fold.append(fold_test_metrics)
                
            
            
        #----------------------------------------------End training ALL folds-----------------------------------#
        cv_metrics_to_log = {'n_params': self.tot_trainable_params,
                             'wsi_dim': self.wsi_dim,
                             'n_train_WSIs': self.n_train_WSIs,
                             'n_train_pts': self.n_train_patients,
                             'n_val_WSIs': self.n_val_WSIs,
                             'n_val_pts': self.n_val_patients,
                             'linear_probe': self.linear_probe,
                             'early_stop':self.early_stop  }
        
        if self.heldout_eval:
            cv_metrics_to_log.update({'n_test_WSIs': self.n_test_WSIs, 
                                      'n_test_pts': self.n_test_patients})

        cv_metrics_to_log.update(self.best_models_per_fold['epochs'])
        

        # Compute average and std of c_index across folds for train/val ONLY
        for split_metric, values in self.metrics_history.items():
            if "c_index" not in split_metric:
                continue

            # Skip test_* here; we'll handle test separately (Option B)
            if self.heldout_eval and split_metric.startswith("test_"):
                continue

            if self.early_stop:
                last_epoch_values = [remove_trailing_zeros(fold_row)[-1] for fold_row in values]
            else:
                last_epoch_values = [fold_row[-1] for fold_row in values]

            avg_cindex = float(np.mean(last_epoch_values))
            std_cindex = float(np.std(last_epoch_values))

            cv_metrics_to_log[f"avg_{split_metric}"] = round(avg_cindex, 4)
            cv_metrics_to_log[f"std_{split_metric}"] = round(std_cindex, 4)

            for i, cindex in enumerate(last_epoch_values):
                cv_metrics_to_log[f"f{i}_{split_metric}"] = cindex

       # ----- Aggregate held-out test metrics separately -----
        if self.heldout_eval and test_metrics_per_fold:
            # Example: use test_c_index as main summary metric
            test_c_indices = [m["test_c_index"] for m in test_metrics_per_fold]
            avg_test_c = float(np.mean(test_c_indices))
            std_test_c = float(np.std(test_c_indices))

            cv_metrics_to_log["avg_test_c_index"] = round(avg_test_c, 4)
            cv_metrics_to_log["std_test_c_index"] = round(std_test_c, 4)

            for i, cindex in enumerate(test_c_indices):
                cv_metrics_to_log[f"f{i}_test_c_index"] = round(cindex, 4)
        
        # Update best config tracking (only for non-linear-probe runs or separate tracking)
        if not self.linear_probe:  # Or track separately for linear probe
            # if current config is best on val c-index, update per fold best model checkpoints  
            if cv_metrics_to_log['avg_val_c_index'] > self.best_cv_config['avg_val_c_index']:
                self.best_cv_config['avg_val_c_index'] = cv_metrics_to_log['avg_val_c_index']
                self.best_cv_config['std_val_c_index'] = cv_metrics_to_log['std_val_c_index']
                self.best_cv_config['n_cfg'] = run_n
                self.best_cv_config['config'] = self.sconfig
                self.best_cv_config['n_cfg'] = run_n
                self.logger.info(
                        f"New best avg val c-index across folds: {self.best_cv_config['avg_val_c_index']:.4f}. "
                        "Saving best models per fold."
                    )
                # Save best config info
                with open(self.best_sweep_config_dir / f"best_config.yaml", 'w') as f:
                    yaml.dump(dict(self.sconfig), f)
                
                # Save best config per fold model checkpoints 
                checkpoints_dir = self.best_sweep_config_dir / 'checkpoints'
                checkpoints_dir.mkdir(parents=True, exist_ok=True)

                for fold_idx, ckpt in self.best_models_per_fold['checkpoints'].items():
                    dest_path = checkpoints_dir / f"f{fold_idx}_model_ckpt.pth"
                    torch.save(ckpt, dest_path)
                    self.logger.info(f"Copied fold {fold_idx} best model checkpoint to {dest_path}")

        # Extract and log final avg metrics to wandb
        run.log(cv_metrics_to_log)
        log_fold_epoch_metrics_to_wandb(self.metrics_history)

        mode_label = "Linear Probe CV" if self.linear_probe else "CV"
        info_to_log = f"""{mode_label} results:
                        Train C-index: {cv_metrics_to_log['avg_train_c_index']:.4f} ± {cv_metrics_to_log['std_train_c_index']:.4f}""" 
        if val_dl is not None:
            info_to_log += f"""\n                    Val C-index: {cv_metrics_to_log['avg_val_c_index']:.4f} ± {cv_metrics_to_log['std_val_c_index']:.4f}"""
        if self.heldout_eval:
            info_to_log += f"""\n                    Test C-index: {cv_metrics_to_log['avg_test_c_index']:.4f} ± {cv_metrics_to_log['std_test_c_index']:.4f}"""

        time_str = datetime.now().strftime('%Y-%m-%d_%H.%M.%S')
        self.logger.info(info_to_log)
        self.logger.info(f"{time_str}: Ending {type(self).__name__}.")
        
        wandb.finish()


    
    # def _CV_wandb_run(self):
    #     """Run CV with single hyperparam combination from wandb sweep config."""      
    #     self.heldout_eval = True if self.mode == 'cv_heldout' else False                  # only cv_heldout tests every config
    #     self.linear_probe = True

    #     # Set seed (each hyperparams combination should use same seed)
    #     set_seed(self.gconfig.SEED)
    #     torch.cuda.empty_cache() 

    #     # set wandb run
    #     jbt_prefix = 'LP' if self.linear_probe else ''
    #     jbp_suffix = 'CVHeldoutTest' if self.heldout_eval else 'CV'
        
    #     run = wandb.init(project = self.wandb_proj_name, job_type = f'{jbt_prefix}_{jbp_suffix}')
        
    #     run_n = run.name.split("-")[-1]
    #     run.name = f"{self.sweep_name}__cfg{run_n}"
    #     self.logger.info(f"Run id: {run.id} | Run name: {run.name}")

    #     # Set directories for local saving of results 
    #     run_dir = self.sweep_dir / f"cfg{run_n}_{run.id}"      # Directory for current run (single hyperparams comb)
    #     self._set_run_subdirs(run_dir)

    #     # get current sweep config
    #     self.sconfig = wandb.config
        
    #     # Initialize dictionaries storing evaluation metrics
    #     folds_iterator = self._init_metrics_and_folds_iterator()

    #     self.logger.info(f" =============================== {self.mode} start for curr. hyperparams combination ===============================")
        
    #     self.best_models_per_fold = {'checkpoints': {}, 'epochs': {}}       # for each fold, store best model ckpt path and epoch
    #     test_metrics_per_fold = [] 

    #     for fold_idx, fold in enumerate(folds_iterator): 
    #         self.logger.info(f"--------------------- Fold {fold} ---------------------")
            
    #         self._build_fold_datasets(fold, self.heldout_eval) # build train/val/test datasets for current fold
            
    #         self.model = self.init_model(modality = self.modality,
    #                                      embed_granularity = self.gconfig.EMB_GRANULARITY.lower(),
    #                                      repr_granularity = self.gconfig.REPR_GRANULARITY.lower(), 
    #                                      fusion_name = self.fusion, 
    #                                      fusion_dim = self.fusion_dim,
    #                                      rna_dim = self.rna_dim,
    #                                      clin_dim = None).to(self.device)
            
    #         # Save model params 
    #         if fold_idx==0:
    #             self.tot_trainable_params = self.model.get_params_summary(save=True, save_dir=self.run_configs_dir)
            
    #         # Set scheduler
    #         self.lr_scheduler = get_scheduler(self.model.optimizer, scheduler_name=self.sconfig.lr_scheduler, restart=self.sconfig.lr_restart, warmup=self.sconfig.lr_warmup)
            
    #         # self.run.watch(self.model, log='all')
    #         self.training_mode = self._get_training_mode(self.model)       # BGD vs accumulated BGD (with batch_size = 1)
    #         self.batch_size = self._get_batch_size(self.training_mode)     # batch_size vs 1 

    #         # -------------- DATALOADERS -------------
    #         if self.heldout_eval:
    #             train_dl, val_dl, test_dl = self._create_dataloaders(train_ds=self.train_ds, val_ds=self.val_ds, test_ds=self.test_ds, batch_size=self.batch_size, num_workers=16)
    #         else:
    #             train_dl, val_dl, _ = self._create_dataloaders(train_ds=self.train_ds, val_ds=self.val_ds, test_ds=None, batch_size=self.batch_size, num_workers=16)
            
    #         #--------------------- Start train & test on fold i ---------------------------#
    #         trainer = Trainer(
    #             gconfig = self.gconfig, 
    #             sweep_config = self.sconfig, 
    #             # model and training params
    #             model = self.model, 
    #             training_mode = self.training_mode,
    #             early_stop = self.sconfig.early_stop, 
    #             batch_size = self.batch_size,
    #             scheduler = self.lr_scheduler,
    #             device = self.device, 
    #             # Metrics
    #             epoch_metrics_cumulator = self.epoch_metrics_cumulator, 
    #             metrics_history = self.metrics_history, 
    #             # logging
    #             logger = self.logger)
            
    #         self.logger.info(f"- Training start")
            
    #         save_fold_ckpt = True if self.heldout_eval else False
    #         # Train + validate model
    #         self.model, self.fold_ckpt = trainer.train(train_dl = train_dl, 
    #                                                    val_dl = val_dl,
    #                                                    fold = fold_idx,
    #                                                    save_checkpoints = save_fold_ckpt,
    #                                                    ckpt_path = self.run_ckpt_dir) # save models checkpoints by fold only cv_heldout (to test on helddout each cv model)
            
    #         self.logger.info(f"- Training done for fold {fold_idx}.")

    #         # accumulate ckpts for this config over folds
    #         self.best_models_per_fold['checkpoints'][f"f{fold_idx}"] = self.fold_ckpt
    #         self.best_models_per_fold['epochs'][f"f{fold_idx}_epoch"] = trainer.save_epoch

    #         # Plot learning rate scheduling 
    #         if (fold_idx == 0) and (self.lr_scheduler is not None):
    #             plt.plot(trainer.lr_per_epoch['epoch'], trainer.lr_per_epoch['lr'])
    #             plt.title('Learning Rate scheduling')
    #             plt.savefig(os.path.join(self.sweep_dir, f"lr_scheduling.pdf"), dpi=300, bbox_inches='tight')
    #             plt.close()
            
    #         # ---------------HELD-OUT TESTING ---------------
    #         fold_test_metrics = None
    #         if self.heldout_eval and test_dl is not None:
    #             self.logger.info(f"- Testing trained model on external test set (fold {fold_idx})...")
    #             fold_test_metrics = trainer.test(test_dl)  
    #             self.logger.info(f"Test metrics (best model) for fold {fold_idx}: {fold_test_metrics}")
    #             test_metrics_per_fold.append(fold_test_metrics)
                
            
            
    #     #----------------------------------------------End training ALL folds-----------------------------------#
    #     cv_metrics_to_log = {'n_params': self.tot_trainable_params,
    #                          'wsi_dim': self.wsi_dim,
    #                          'n_train_WSIs': self.n_train_WSIs,
    #                          'n_train_pts': self.n_train_patients,
    #                          'n_val_WSIs': self.n_val_WSIs,
    #                          'n_val_pts': self.n_val_patients}
        
    #     if self.heldout_eval:
    #         cv_metrics_to_log.update({'n_test_WSIs': self.n_test_WSIs, 
    #                                   'n_test_pts': self.n_test_patients})

    #     cv_metrics_to_log.update(self.best_models_per_fold['epochs'])
        

    #     # Compute average and std of c_index across folds for train/val ONLY
    #     for split_metric, values in self.metrics_history.items():
    #         if "c_index" not in split_metric:
    #             continue

    #         # Skip test_* here; we'll handle test separately (Option B)
    #         if self.heldout_eval and split_metric.startswith("test_"):
    #             continue

    #         if self.sconfig.early_stop:
    #             last_epoch_values = [remove_trailing_zeros(fold_row)[-1] for fold_row in values]
    #         else:
    #             last_epoch_values = [fold_row[-1] for fold_row in values]

    #         avg_cindex = float(np.mean(last_epoch_values))
    #         std_cindex = float(np.std(last_epoch_values))

    #         cv_metrics_to_log[f"avg_{split_metric}"] = round(avg_cindex, 4)
    #         cv_metrics_to_log[f"std_{split_metric}"] = round(std_cindex, 4)

    #         for i, cindex in enumerate(last_epoch_values):
    #             cv_metrics_to_log[f"f{i}_{split_metric}"] = cindex

    #    # ----- Aggregate held-out test metrics separately -----
    #     if self.heldout_eval and test_metrics_per_fold:
    #         # Example: use test_c_index as main summary metric
    #         test_c_indices = [m["test_c_index"] for m in test_metrics_per_fold]
    #         avg_test_c = float(np.mean(test_c_indices))
    #         std_test_c = float(np.std(test_c_indices))

    #         cv_metrics_to_log["avg_test_c_index"] = round(avg_test_c, 4)
    #         cv_metrics_to_log["std_test_c_index"] = round(std_test_c, 4)

    #         for i, cindex in enumerate(test_c_indices):
    #             cv_metrics_to_log[f"f{i}_test_c_index"] = round(cindex, 4)
        
    #     # if current config is best on val c-index, update per fold best model checkpoints  
    #     if cv_metrics_to_log['avg_val_c_index'] > self.best_cv_config['avg_val_c_index']:
    #         self.best_cv_config['avg_val_c_index'] = cv_metrics_to_log['avg_val_c_index']
    #         self.best_cv_config['std_val_c_index'] = cv_metrics_to_log['std_val_c_index']
    #         self.best_cv_config['n_cfg'] = run_n
    #         self.best_cv_config['config'] = self.sconfig
    #         self.best_cv_config['n_cfg'] = run_n
    #         self.logger.info(
    #                 f"New best avg val c-index across folds: {self.best_cv_config['avg_val_c_index']:.4f}. "
    #                 "Saving best models per fold."
    #             )
    #         # Save best config info
    #         with open(self.best_sweep_config_dir / f"best_config.yaml", 'w') as f:
    #             yaml.dump(dict(self.sconfig), f)
            
    #         # Save best config per fold model checkpoints 
    #         checkpoints_dir = self.best_sweep_config_dir / 'checkpoints'
    #         checkpoints_dir.mkdir(parents=True, exist_ok=True)

    #         for fold_idx, ckpt in self.best_models_per_fold['checkpoints'].items():
    #             dest_path = checkpoints_dir / f"f{fold_idx}_model_ckpt.pth"
    #             torch.save(ckpt, dest_path)
    #             self.logger.info(f"Copied fold {fold_idx} best model checkpoint to {dest_path}")

    #     # Extract and log final avg metrics to wandb
    #     run.log(cv_metrics_to_log)
    #     log_fold_epoch_metrics_to_wandb(self.metrics_history)

    #     info_to_log = f"""CV results:
    #                     Train C-index: {cv_metrics_to_log['avg_train_c_index']:.4f} ± {cv_metrics_to_log['std_train_c_index']:.4f}""" 
    #     if val_dl is not None:
    #         info_to_log += f"""\n                        Val C-index: {cv_metrics_to_log['avg_val_c_index']:.4f} ± {cv_metrics_to_log['std_val_c_index']:.4f}"""
    #     if self.heldout_eval:
    #         info_to_log += f"""\n                        Test C-index: {cv_metrics_to_log['avg_test_c_index']:.4f} ± {cv_metrics_to_log['std_test_c_index']:.4f}"""

    #     time_str = datetime.now().strftime('%Y-%m-%d_%H.%M.%S') # we will use the timestamp to help identify training runs
    #     self.logger.info(info_to_log)
    #     self.logger.info(f"{time_str}: Ending {type(self).__name__}.")
        
    #     wandb.finish()
    


    def _test_heldout_byfolds_wandb_run(self):
        """
        Load best_config.yaml and per-fold checkpoints from `best_config_dir`,
        run ONLY held-out test evaluation (no training), and return mean/std metrics.
        """

        # Set seed (each hyperparams combination should use same seed)
        set_seed(self.gconfig.SEED)
        torch.cuda.empty_cache() 

        # set wandb run
        run = wandb.init(project = self.wandb_proj_name, job_type = 'HeldoutTest', reinit = True)
        
        self.sconfig = wandb.config

        # Set directories for local saving of results 
        self._set_run_subdirs(self.sweep_dir)

        # Build held-out test dataset ONCE (not fold-dependent)
        test_ds = self._build_heldout_dataset()
        
        using_mil = getattr(self.sconfig, "mil_encoder", None) is not None
        self.training_mode = "accumulated_bgd" if using_mil else "bgd"
        self.batch_size = self._get_batch_size(self.training_mode)                 # batch_size vs 1 

        # Build held-out test dataloader ONCE
        _, _, test_dl = self._create_dataloaders(test_ds=test_ds, batch_size=self.batch_size, num_workers=16)

        # 5) Evaluate each fold checkpoint
        ckpt_glob = "*_model_ckpt.pth"
        ckpt_paths = sorted(self.best_ckpts_dir.glob(ckpt_glob))
        if not ckpt_paths:
            raise FileNotFoundError(f"No checkpoints found in {self.best_ckpts_dir}")

        fold_rows = []
        for fold, ckpt_path in enumerate(ckpt_paths):
            self.logger.info(f"--- Fold: {fold} - Checkpoint: {ckpt_path.name} ---")
            
            # Re-init model (must match training)
            model = self.init_model(modality=self.modality,
                                    embed_granularity=self.gconfig.EMB_GRANULARITY.lower(),
                                    repr_granularity=self.gconfig.REPR_GRANULARITY.lower(),
                                    fusion_name=self.fusion,
                                    fusion_dim=self.fusion_dim,
                                    rna_dim=getattr(self, "rna_dim", self.gconfig.MRNA_EMB_DIM),
                                    clin_dim=None).to(self.device)

            # Load checkpoint dict 
            ckpt = torch.load(ckpt_path, map_location=self.device)
            if not (isinstance(ckpt, dict) and "model_state_dict" in ckpt):
                raise ValueError(f"Unexpected ckpt format in {ckpt_path}")
            
            model.load_state_dict(ckpt["model_state_dict"])

            # Instantiate Trainer just to use test()
            trainer = Trainer(
                gconfig=self.gconfig, 
                sweep_config=self.sconfig,     
                model=model,
                training_mode=self.training_mode,
                batch_size=self.batch_size,
                scheduler=None,
                early_stop=False,
                epoch_metrics_cumulator=None,
                metrics_history=None,
                device=self.device,
                logger=self.logger)

            res = trainer.test(test_dl)

            fold_rows.append({
                "ckpt": ckpt_path.name,
                "epoch": int(ckpt.get("epoch", -1)),
                "test_c_index": res["test_c_index"],
                "test_loss": res["test_loss"],
            })

            self.logger.info(f"[{ckpt_path.name}] epoch={fold_rows[-1]['epoch']} "
                             f"test_c_index={fold_rows[-1]['test_c_index']} test_loss={fold_rows[-1]['test_loss']}")

        # Aggregate held-out statistics
        cindex_by_fold = np.array([r["test_c_index"] for r in fold_rows], dtype=float)
        loss_by_fold = np.array([r["test_loss"] for r in fold_rows if r["test_loss"] is not None], dtype=float)

        summary = {
            "n_folds": len(fold_rows),
            "avg_test_c_index": float(np.mean(cindex_by_fold)),
            "std_test_c_index": float(np.std(cindex_by_fold)),
            "avg_test_loss": float(np.mean(loss_by_fold)) if len(loss_by_fold) else None,
            "std_test_loss": float(np.std(loss_by_fold)) if len(loss_by_fold) else None,
            "per_fold": fold_rows,
        }

        self.logger.info(
            f"Held-out summary (n={summary['n_folds']}): "
            f"c-index={summary['avg_test_c_index']:.4f} ± {summary['std_test_c_index']:.4f}"
        )
        if summary["avg_test_loss"] is not None:
            self.logger.info(
                f"Held-out loss: {summary['avg_test_loss']:.4f} ± {summary['std_test_loss']:.4f}"
            )
        # Log to wandb
        metrics_to_log = {'n_folds': summary['n_folds'],
                          'avg_test_c_index': summary['avg_test_c_index'],
                          'std_test_c_index': summary['std_test_c_index']} 

        for i, c in enumerate(cindex_by_fold):
            metrics_to_log[f"f{i}_test_c_index"] = round(c, 4)
        for i, l in enumerate(loss_by_fold):
            metrics_to_log[f"f{i}_test_loss"] = round(l, 4)

        run.log(metrics_to_log)

        return summary

    # -------------------------------------------------------- Helpers -------------------------------------------------------- #
    
    # -------------- Directories 
    def _set_sweep_dir(self):
        base = Path(self.gconfig.OUTPATH)
        base_mode = base / self.mode

        # modality / repr_gran / wsi_source / patch_emb /  
        if self.modality in ("clinical", "rna"):
            outpath = base_mode / self.modality
        elif self.modality in ("wsi", "wsi_rna"):
            outpath = base_mode / self.modality / self.gconfig.WSI_SOURCE.lower() / f"{self.gconfig.EMB_GRANULARITY.lower()}_emb"
        else:
            raise ValueError(f"Unknown modality '{self.modality}'. Expected: clinical, rna, wsi, wsi_rna.")
        
        self.sweep_dir = outpath / f"sweeps" / self.sweep_name
        self.sweep_dir.mkdir(parents=True, exist_ok=True)
        
        if self.mode in ['cv', 'cv_heldout']:
            # Directory to save best config across all sweeps (hyperparameter combinations)
            self.best_sweep_config_dir = self.sweep_dir / 'best_config'
            self.best_sweep_config_dir.mkdir(parents=True, exist_ok=True)
                 
    def _set_run_subdirs(self, basepath):
        # Create subdirectories
        make_dir = lambda p: Path(p).mkdir(parents=True, exist_ok=True) or Path(p)

        self.run_ckpt_dir   = make_dir(basepath / "checkpoints")
        self.run_results_dir = make_dir(basepath / "results")
        self.run_configs_dir = make_dir(basepath / "configs")

    # --------------- WandB 

    def _use_wandb(self, wandb_api_key:str = None):
        self.use_wandb = True if wandb_api_key is not None else False
        if self.use_wandb:
            print("WandB API Key found. Logging into WandB...")
            wandb.login(key=wandb_api_key)
        else:
            print("No WandB API Key found. Skipping WandB integration.")

    
    def _update_sweep_config(self):
        """Update global sweep_config.parameters with global config info."""
        params = self.sweep_config.setdefault("parameters", {})

        # Always present
        params["mode"] = {"values": [self.mode]}
        params["seed"] = {"values": [self.gconfig.SEED]}
        params["modality"] = {"values": [self.modality]}
        params["wsi_source"] = {"values": [self.gconfig.WSI_SOURCE]}
        params["emb_granularity"] = {"values": [self.gconfig.EMB_GRANULARITY]}
        params["repr_granularity"] = {"values": [self.gconfig.REPR_GRANULARITY]}
        params["fusion"] = {"values": [self.gconfig.FUSION]}
        params["val_cadence"] = {"values": [self.gconfig.VALIDATION_CADENCE]}

        # Optional extras
        if self.modality in ["rna", "wsi_rna"] and hasattr(self, "rna_dim"):
            params["rna_dim"] = {"values": [self.rna_dim]}

        if self.mode in ["cv", "cv_heldout", "test_heldout"]:
            params["n_folds"] = {"values": [self.gconfig.N_FOLDS_CV]}

        if self.mode in ["train_test", "cv_heldout", "test_heldout"]:
            params["test_centers"] = {"values": [self.gconfig.TEST_CENTERS]}

        # The sweep name (top-level)
        self.sweep_config["name"] = self.sweep_name

    # ---------------- Datasets and Dataloaders helpers 

    def _get_wsi_dataset(self, dataframe, wsi_source:str='giga',  emb_granularity:str='slide', repr_granularity:str='slide',):
        repr_granularity = repr_granularity.lower() # REPR_GRANULARITY == slide vs patient
        if repr_granularity == 'slide':
            return SlideWSIDataset(wsi_paths_df=dataframe, wsi_source=wsi_source, emb_granularity=emb_granularity)
        # if repr_granularity == 'patient':
        #     return PatientWSIDataset(wsi_paths_df=dataframe, wsi_source=wsi_source, emb_granularity=emb_granularity)
        

    def _build_heldout_dataset(self):
        """
        Creates self.test_ds and sets:
        - self.wsi_dim, self.rna_dim (if applicable),
        - self.clin_rna_proj_dim / self.fusion_dim (if applicable),
        - self.training_mode and self.batch_size (MIL vs non-MIL)
        """
        # self.clin_rna_proj_dim = None

        if self.modality == "wsi":
            test_ds = self._get_wsi_dataset(self.test_multimodal_df,
                                                 self.gconfig.WSI_SOURCE,
                                                 self.gconfig.EMB_GRANULARITY,
                                                 self.gconfig.REPR_GRANULARITY)
            self.wsi_dim = test_ds.embed_dim
            self.fusion_dim = None

        elif self.modality == "wsi_rna":
            test_ds = MultimodalSlideDataset(
                targets_df=self.os_metadata_df,
                rna_df=self.rna_emb_df_test.drop(columns=["set", "index"], errors="ignore"),
                wsi_paths_df=self.os_wsi_metadata_df,
                clinical_df=self.clinical_df_proc,
                use_modalities=["rna", "wsi"],
                wsi_source=self.gconfig.WSI_SOURCE.lower(),
                emb_granularity=self.gconfig.EMB_GRANULARITY.lower(),
                patients_subset_ids=self.multimodal_test_pts,
            )

            self.wsi_dim = test_ds[0]["wsi"].shape[0] if test_ds[0]["wsi"].dim() < 2 else test_ds[0]["wsi"].shape[1]
            self.rna_dim = test_ds[0]["rna"].shape[0]

            self.fusion_dim = self.sconfig.wsi_proj_dim + self.rna_dim
            # if self.fusion == "concat":
            #     self.fusion_dim = self.sconfig.wsi_proj_dim + self.rna_dim
            # elif self.fusion == "concat_proj":
            #     self.clin_rna_proj_dim = self.sconfig.clin_rna_proj_dim
            #     self.fusion_dim = self.sconfig.wsi_proj_dim + self.clin_rna_proj_dim
            # else:
            #     raise ValueError(f"Unsupported fusion: {self.fusion}")
        else:
            raise ValueError(f"Unsupported modality: {self.modality}")
        
        return test_ds

    def _build_fold_datasets(self, fold: int, heldout_eval:bool=False):
        """
        Build train/val datasets for a given fold, based on modality and mode + test dataset (common to all folds) if heldout_eval is True.
        Sets self.train_ds, self.val_ds, self.test_ds, self.wsi_dim, self.rna_dim, self.fusion_dim as needed.
        """
        # Subset of train patients (bimodal, from rna-based splitting) for current split
        fold_train_pts_multimodal = self.splits_df[(self.splits_df['fold'] == fold) & (self.splits_df['set'] == 'Train')]['bcr_patient_barcode'].unique().tolist()
        # Subset of test patients (bimodal, from rna-based splitting) for current split
        fold_val_pts_multimodal = self.splits_df[(self.splits_df['fold'] == fold) & (self.splits_df['set'] == 'Test')]['bcr_patient_barcode'].unique().tolist()
        
        if self.modality == 'wsi':
            # Full training set patients (all wsi-only + train subset from bimodal patients for current fold)
            
            train_pts = fold_train_pts_multimodal + self.train_pts_wsi       # Big training on unimodal + multimodal of current fold
            #train_pts = fold_train_pts_multimodal                           # Small training only on 64/80 multimodal patients of current fold

            train_df = self.os_wsi_metadata_df[self.os_wsi_metadata_df['bcr_patient_barcode'].isin(train_pts)]
            val_df = self.os_wsi_metadata_df[self.os_wsi_metadata_df['bcr_patient_barcode'].isin(fold_val_pts_multimodal)]

            self.train_ds = self._get_wsi_dataset(train_df, self.gconfig.WSI_SOURCE, self.gconfig.EMB_GRANULARITY, self.gconfig.REPR_GRANULARITY)
            self.val_ds = self._get_wsi_dataset(val_df, self.gconfig.WSI_SOURCE, self.gconfig.EMB_GRANULARITY, self.gconfig.REPR_GRANULARITY)
            
            if heldout_eval:
                self.test_ds = self._get_wsi_dataset(self.test_multimodal_df, self.gconfig.WSI_SOURCE, self.gconfig.EMB_GRANULARITY, self.gconfig.REPR_GRANULARITY)
            else:
                self.test_ds = None

            self.logger.info('')
            # self.logger.info("N training patients: %d (unimodal wsi: %d + multimodal: %d)" % (len(train_pts), len(self.train_pts_wsi), len(fold_train_pts_multimodal)))
            # self.logger.info("N validation patients: %d (multimodal only)" % len(fold_val_pts_multimodal))
            
            # Input dimension for unimodal case
            self.wsi_dim = self.train_ds.embed_dim
            self.fusion_dim = None

        elif self.modality == 'wsi_rna':
            self.logger.info('')
            self.logger.info(f"N training patients: {len(fold_train_pts_multimodal)}")
            self.logger.info(f"N validation patients: {len(fold_val_pts_multimodal)}")
            
            trainval_fold_rna_df = self.rna_emb_df[(self.splits_df['fold'] == fold)].drop(columns=['fold', 'set'])
            
            self.train_ds = MultimodalSlideDataset(targets_df = self.os_metadata_df,
                                                    rna_df = trainval_fold_rna_df,
                                                    wsi_paths_df = self.os_wsi_metadata_df,
                                                    clinical_df = self.clinical_df_proc,
                                                    use_modalities = ['rna', 'wsi'],  # target is always included
                                                    wsi_source = self.gconfig.WSI_SOURCE.lower(),
                                                    emb_granularity = self.gconfig.EMB_GRANULARITY.lower(),
                                                    patients_subset_ids = fold_train_pts_multimodal)

            self.val_ds = MultimodalSlideDataset(targets_df = self.os_metadata_df,
                                                rna_df = trainval_fold_rna_df,
                                                wsi_paths_df = self.os_wsi_metadata_df,
                                                clinical_df = self.clinical_df_proc,
                                                use_modalities = ['rna', 'wsi'],  # target is always included
                                                wsi_source = self.gconfig.WSI_SOURCE.lower(),
                                                emb_granularity = self.gconfig.EMB_GRANULARITY.lower(),
                                                patients_subset_ids = fold_val_pts_multimodal)
            if heldout_eval:
                self.test_ds = MultimodalSlideDataset(targets_df = self.os_metadata_df,
                                                    rna_df = self.rna_emb_df_test.drop(columns=['set', 'index']),
                                                    wsi_paths_df = self.os_wsi_metadata_df,
                                                    clinical_df = self.clinical_df_proc,
                                                    use_modalities = ['rna', 'wsi'],  # target is always included
                                                    wsi_source = self.gconfig.WSI_SOURCE.lower(),
                                                    emb_granularity = self.gconfig.EMB_GRANULARITY.lower(),
                                                    patients_subset_ids = self.multimodal_test_pts)
            else:
                self.test_ds = None

            # Get dimensions of each modality embedding
            # Modality-specific embedding dimensions
            self.wsi_dim = self.train_ds[0]['wsi'].shape[0] if self.train_ds[0]['wsi'].dim() < 2 else self.train_ds[0]['wsi'].shape[1] # To adapt to both slide-level & ptch-level embeddings
            self.rna_dim = self.train_ds[0]['rna'].shape[0]
            #self.clin_dim =  self.train_ds[0]['clinical'].shape[0]

            # self.clin_rna_proj_dim = None
            # Fusion input dimension
            # if self.fusion == 'concat':
            #     self.fusion_dim = self.sconfig.wsi_proj_dim + self.rna_dim #+ self.clin_dim
            # elif self.fusion == 'concat_proj':
            #     self.clin_rna_proj_dim = self.sconfig.clin_rna_proj_dim 
            #     self.fusion_dim = self.sconfig.wsi_proj_dim + self.clin_rna_proj_dim * 1 #(*2 if also using clinical) 
            # else:
            #     raise ValueError(f"Fusion method {self.fusion} not recognized. Please use 'concat' or 'concat_proj'.")
            self.fusion_dim = self.sconfig.wsi_proj_dim + self.rna_dim #+ self.clin_dim
        else:
            raise ValueError(f"Unsupported modality {self.modality}")
        
        # Train/val/test dataset sizes
        self.n_train_WSIs = len(self.train_ds)
        self.n_train_patients = self.train_ds.wsi_paths_df['bcr_patient_barcode'].nunique()
        self.logger.info(f"Train dataset size: {self.n_train_WSIs} WSIs (from {self.n_train_patients} patients)")

        self.n_val_WSIs = len(self.val_ds)
        self.n_val_patients = self.val_ds.wsi_paths_df['bcr_patient_barcode'].nunique()
        self.logger.info(f"Val dataset size: {self.n_val_WSIs} WSIs (from {self.n_val_patients} patients)")
        
        if heldout_eval and self.test_ds is not None:
            self.n_test_WSIs = len(self.test_ds)
            self.n_test_patients = self.test_ds.wsi_paths_df['bcr_patient_barcode'].nunique()
            self.logger.info(f"Test dataset size: {self.n_test_WSIs} WSIs (from {self.n_test_patients} patients)")


    def _create_dataloaders(self, train_ds=None, val_ds=None, test_ds=None, batch_size=16, num_workers=4):
        train_dl = None
        val_dl = None
        test_dl = None

        if train_ds is not None:
            train_dl = DataLoader(train_ds, shuffle=True, batch_size=batch_size, collate_fn=universal_collate, num_workers=num_workers, pin_memory=False)
        
        if val_ds is not None:
            val_dl = DataLoader(val_ds, shuffle=False, batch_size=batch_size, collate_fn=universal_collate, num_workers=num_workers, pin_memory=False)

        if test_ds is not None:
            test_dl = DataLoader(test_ds, shuffle=False, batch_size=batch_size, collate_fn=universal_collate, num_workers=num_workers, pin_memory=False)

        return train_dl, val_dl, test_dl

    # ---------------------------------- Training mode and batch size helpers ---------------------------------- #

    def _get_training_mode(self, model):
        """Set training mode depending on whether model uses a MIL encoder or patch-level embeddings."""
        needs_single_sample = False

        # Case 1: plain DeepHazardPT
        if hasattr(model, "mil_encoder") and model.mil_encoder is not None:
            needs_single_sample = True
        # Case 2: FusionWrapper(base_model=DeepHazardPT(...))
        elif hasattr(model, "base_model") and hasattr(model.base_model, "mil_encoder"):
            if model.base_model.mil_encoder is not None:
                needs_single_sample = True
        # Case 3: Patch-level embeddings (variable-length, can't be stacked)
        elif self.gconfig.EMB_GRANULARITY.lower() == 'patch':
            needs_single_sample = True

        training_mode = "accumulated_bgd" if needs_single_sample else "bgd"
        self.logger.info(f"Training mode: {training_mode}")
        return training_mode


    def _get_batch_size(self, training_mode):
        # mini_batch and full_batch only works without attentionMIL, which requires a batch size of 1
        # (works with slide-level embeddings for slide-level predictions)
        if training_mode == 'bgd':
            return self.sconfig.batch_size 
        # when using attentionMIL
        # Batch size = 1, accumulate predictions for accum_batch_size number of observations, compute loss at end
        elif training_mode == 'accumulated_bgd':
            return 1    # batch_size 1 required by attentionMIL, self.sconfig.acc_batch_size is used internally to accumulate predictions
        else:
            raise ValueError(f"Unknown training mode: {training_mode}.")



    # ---------------------------------- Model helpers ---------------------------------- #
    
    def _init_survival_model(self, modality, embed_granularity: str, repr_granularity: str = 'slide'):
        if modality == 'wsi':
            pred_input_dim = self.sconfig.wsi_proj_dim
        elif modality == 'wsi_rna':
            pred_input_dim = self.fusion_dim
        else:
            raise ValueError(f"Modality {modality} not supported.")

        # MIL encoder init 
        if self.sconfig.mil_encoder is None:
            # No MIL at all
            mil_module = None

        else:
            # Using a MIL encoder: enforce patch-level embeddings
            if embed_granularity != 'patch':
                raise ValueError("MIL encoder is only supported with patch-level embeddings.")

            if self.sconfig.mil_encoder == 'amil':
                mil_module = AttentionMIL(self.wsi_dim, attention_branches=1)

            elif self.sconfig.mil_encoder in ['abmil', 'transmil', 'transformer', 'wikg', 'dftd', 'dsmil', 'ilra', 'rrt', 'clam']:
                mil_module = MILEncoder(
                    mil_name=f"{self.sconfig.mil_encoder}.base.{self.gconfig.WSI_SOURCE.lower()}.none",
                    num_classes=self.sconfig.mil_num_classes,
                    mil_pretrained=self.sconfig.mil_pretrained,
                    freeze_backbone=self.sconfig.mil_freeze_backbone,
                    gate=self.sconfig.mil_gate,
                    embed_dim=self.sconfig.mil_embed_dim,
                    attn_dim=self.sconfig.mil_attn_dim,
                    num_fc_layers=self.sconfig.mil_num_fc_layers,
                    dropout=self.sconfig.mil_dropout)
            else:
                raise ValueError(f"MIL encoder {self.sconfig.mil_encoder} not recognized.")

        return DeepHazardPT(
            mil_encoder=mil_module,
            enc_input_dim=self.wsi_dim,
            pred_input_dim=pred_input_dim,
            layer_sizes=self.sconfig.hidden_layers_units,
            wsi_proj_dim=self.sconfig.wsi_proj_dim,
            lr=self.sconfig.lr,
            l1=self.sconfig.l1,
            l2=self.sconfig.l2,
            optimizer=self.sconfig.optimizer,
            activation=self.sconfig.activation,
            layer_norm=self.sconfig.layer_norm,
            weights_init=self.sconfig.weights_init)    
       
    def init_model(self, modality:str, embed_granularity:str, repr_granularity:str, fusion_name:str, fusion_dim:int, rna_dim:int, clin_dim:int=None):
        """Depending on modality (wsi, i.e. unimodal vs wsi_rna, i.e. multimodal), either build unimodal 
        survival model or wrap in FusionWrapper module to deal with multimodal fusion 
        and then survival prediction"""
        # DeepHazardPT model
        surv_model = self._init_survival_model(modality, embed_granularity, repr_granularity)  # input_dim will be set later depending on modality

        # If multimodal, wrap into fusion module
        if modality == 'wsi_rna':
            return FusionWrapper(base_model = surv_model, 
                                 rna_dim = rna_dim, 
                                 clin_dim = clin_dim, 
                                 shared_hidden = fusion_dim, #self.clin_rna_proj_dim
                                 fusion = fusion_name)
        else:
            return surv_model

    def init_linear_probe_model(self):
        # Determine input dimension based on modality
        patch_emb = True if self.gconfig.EMB_GRANULARITY.lower() == 'patch' else False
        
        if self.modality == 'wsi':
            # UNIMODAL: Use LinearCoxProbe directly
            input_dim = self.wsi_dim
            
            model = LinearCoxProbe(
                input_dim=input_dim,
                patch_emb=patch_emb,
                use_bias=False,
                optimizer=self.sconfig.optimizer,
                lr=self.sconfig.lr,
                l2=self.sconfig.l2
            ).to(self.device)
            
            self.logger.info(f"Using LINEAR PROBE (unimodal): {input_dim} -> 1")
            
        elif self.modality == 'wsi_rna':
            # MULTIMODAL: Wrap LinearCoxProbe in FusionWrapper
            # Linear layer will be (wsi_dim + rna_dim) -> 1 after concat
            input_dim = self.wsi_dim + self.rna_dim
            
            base_probe = LinearCoxProbe(
                input_dim=input_dim,
                patch_emb=patch_emb,
                use_bias=False,
                optimizer=self.sconfig.optimizer,
                lr=self.sconfig.lr,
                l2=self.sconfig.l2
            )
            
            model = FusionWrapper(
                base_model=base_probe, 
                rna_dim=self.rna_dim, 
                clin_dim=None,
                shared_hidden=None,  # Not used with 'concat' fusion
                fusion='concat'
            ).to(self.device)
            
            self.logger.info(
                f"Using LINEAR PROBE with FusionWrapper: "
                f"WSI({self.wsi_dim}) + RNA({self.rna_dim}) -> {input_dim} -> 1"
            )
        else:
            raise ValueError(f"Unsupported modality for linear probe: {self.modality}")
        
        return model

    # ----------------------- Data loading ------------------------- #

    def _load_data(self, validation_mode='cv'):
        ############    OS + modality availability (metadata)
        self.os_metadata_df, self.os_patients_by_modality = load_survival_data(self.gconfig.OS_METADATA_PATH, verbose=1)
        # Encode target
        self.os_metadata_df['event'] = self.os_metadata_df['event'].apply(lambda e: 1 if e == 'Dead' else 0)        

        ############    CLINICAL
        self.clinical_df_full = load_clinical_data(self.gconfig.CLIN_PATH)  
        self.clinical_df = self.clinical_df_full[['bcr_patient_barcode', 'gender', 'prior_glioma', 'histological_type', 'age_at_initial_pathologic_diagnosis']]
        #self.clinical_df_proc = encode_clinical_features(self.clinical_df, numerical_f=['age_at_initial_pathologic_diagnosis'], categorical_f=['gender', 'prior_glioma', 'histological_type'])
        
        #self.os_bimodal_pts = self.os_metadata_df[(self.os_metadata_df['WSI_available'] == 'Yes') & (self.os_metadata_df['mRNA_available'] == 'Yes')]['bcr_patient_barcode'].tolist()
        #patients_by_modality = get_patients_by_available_modality(self.os_metadata_df, self.clinical_df_full)
        ############################################################################################################    
        #
        #                           DATA LEAKAGE!!!!! MOVE INTO CV 
        #
        ############################################################################################################ 
        self.clinical_df_proc = get_preprocessor(numerical_features=['age_at_initial_pathologic_diagnosis'], 
                                        categorical_features=['gender', 'prior_glioma', 'histological_type'], 
                                        numerical_steps_to_include = ['scaler'], 
                                        categorical_steps_to_include = ['onehot_dropbin'],
                                        verbose_feature_names_out = False).fit_transform(self.clinical_df) 

        # ###################   mRNA EMBEDDINGS 
        self.rna_dim = self.gconfig.MRNA_EMB_DIM
        self.rna_emb_path = Path(self.gconfig.MRNA_EMB_PATH)
        
        if validation_mode in ['cv', 'cv_heldout', 'test_heldout']:
            # Load file of RNA embeddings used for CV (contains only the 80 multimodal patients)
            rna_emb_df = load_mRNA_embeddings_df(self.rna_emb_path/'5FoldCV_embeddings', embedding_dim=self.rna_dim, mode=validation_mode) 
            # Multimodal subset of patients from trainval (80 patients)
            self.multimodal_trainval_pts = rna_emb_df['bcr_patient_barcode'].unique().tolist() # len=80
            self.splits_df = rna_emb_df.copy()[['bcr_patient_barcode', 'fold', 'set']]
            self.rna_emb_df = rna_emb_df 
            
            # Used for held-out testing 
            self.rna_emb_df_test = load_mRNA_embeddings_df(self.rna_emb_path/'train_test', embedding_dim=self.rna_dim, mode='train_test', split='test')   # 17 test held-out multimodal patients

        elif validation_mode == 'train_test':
            # Load whichever embed file used for CV, only to extract the 80 unique multimodal patients  
            # because here you have 137 train patients (all used for RNA training), not only the 80 multimodal ones
            rna_emb_df_cv = load_mRNA_embeddings_df(self.rna_emb_path/'5FoldCV_embeddings', embedding_dim=self.rna_dim, mode='cv') 
            self.multimodal_trainval_pts = rna_emb_df_cv['bcr_patient_barcode'].unique().tolist() # len=80
            
            self.rna_emb_df_train = load_mRNA_embeddings_df(self.rna_emb_path/'train_test', embedding_dim=self.rna_dim, mode=validation_mode, split='train') # 137 patients with RNA, 80 multimodal (i.e.self.multimodal_trainval_pts)
            self.rna_emb_df_test = load_mRNA_embeddings_df(self.rna_emb_path/'train_test', embedding_dim=self.rna_dim, mode=validation_mode, split='test')   # 17 test held-out multimodal patients
            self.rna_emb_df = pd.concat([self.rna_emb_df_train, self.rna_emb_df_test]).drop(columns=['index'])
        
        else:
            raise ValueError(f"Unknown mode '{validation_mode}'. Expected 'cv' or 'train_test'.")
    
        # Patients which should have both modalities but are not present in df of mrna embeddings provided (no CV, so from test centers)
        self.multimodal_test_pts = np.setdiff1d(self.os_patients_by_modality['bimodal'], self.multimodal_trainval_pts).tolist()   # 17 patients
        # Check train and test sets of patients obtained from the mrna_emb_file are valid bimodal patients with os available (present in original os_df)
        assert set(self.multimodal_trainval_pts + self.multimodal_test_pts) == set(self.os_patients_by_modality['bimodal'])

        print('\nN patients multimodal from rna_emb_df (trainval): ', len(self.multimodal_trainval_pts))
        print('N patients multimodal test: ', len(self.multimodal_test_pts))

        if validation_mode == 'cv_heldout':
            assert set(self.rna_emb_df_test['bcr_patient_barcode'].unique()) == set(self.multimodal_test_pts)
        
        # ####################   WSI EMBEDDINGS      
        # Get WSI embedding path ----- depending on wsi embedding model source (GIGA vs UNI) and grandularity (slide vs patch)
        self.wsi_metadata_path = Path(self.gconfig.WSI_EMB_PATHS[self.gconfig.WSI_SOURCE][self.gconfig.EMB_GRANULARITY])
        print(f"\nLoading WSI embeddings from: {self.wsi_metadata_path}")
        self.wsi_metadata_df = load_wsi_metadata(embedding_dir_path=self.wsi_metadata_path)
        # ------- Filter WSI metadata -------
        # Keep slides from patients with available OS info
        os_wsi_metadata_df = self.os_metadata_df.merge(self.wsi_metadata_df, how='inner', on="bcr_patient_barcode")
        # Keep wsi of patients with available clinical info (382 out of 387)
        self.os_wsi_metadata_df = os_wsi_metadata_df[os_wsi_metadata_df['bcr_patient_barcode'].isin(self.clinical_df['bcr_patient_barcode'].unique())].reset_index(drop=True)
       
        # ------- Split trainval/test by center of origin -------
        self.trainval_df, self.test_df, self.trainval_patients, self.test_patients = split_wsi_metadata_by_center(self.os_wsi_metadata_df, test_centers=self.gconfig.TEST_CENTERS, verbose=1)
        self.test_multimodal_df = self.test_df[self.test_df['bcr_patient_barcode'].isin(self.multimodal_test_pts)].reset_index(drop=True)
        # For CV: Keep separate all unimodal patients (are always in training set) 
        self.train_pts_wsi = np.setdiff1d(self.trainval_patients, self.multimodal_trainval_pts).tolist()




    


    def run_EDA(self):
        """
        Runs exploratory data analysis (EDA) on the loaded data. This method generates and saves various plots and statistics to help understand the dataset.
        It includes:
        - Distribution of survival times
        - Distribution of events (censored vs. uncensored)
        - Correlation heatmaps for clinical features
        - UMAP projections for mRNA and WSI embeddings """
        EDA_outpath = os.path.join(self.exp_outpath, "EDA")
        os.makedirs(EDA_outpath, exist_ok=True)

        if self.modality == 'wsi':       
            # Dataset of all WSI embeddings 
            dset = self._get_wsi_dataset(self.os_wsi_metadata_df, wsi_source=self.gconfig.WSI_SOURCE, emb_granularity=self.gconfig.EMB_GRANULARITY, repr_granularity=self.gconfig.REPR_GRANULARITY)
            # Collect all embeddings and labels
            embeddings, labels = collect_all_embeddings(dset)
            # Run UMAP 2D + save
            umap_2d_df, umap_2d_fig = run_umap(embeddings, labels[:, 1], n_components=2, title="UMAP Projection (WSI 2D)")
            umap_2d_fig.savefig(os.path.join(EDA_outpath, "UMAP_2D.pdf"), dpi=300, bbox_inches='tight')
            # Run UMAP 3D + save
            umap_3d_df, umap_3d_fig = run_umap(embeddings, labels[:, 1], n_components=3, title="UMAP Projection (WSI 3D)")
            umap_3d_fig.savefig(os.path.join(EDA_outpath, "UMAP_3D.pdf"), dpi=300, bbox_inches='tight')
        
        elif self.modality == 'rna':
            # mrna_features = [col for col in mrna_df.columns if col != "bcr_patient_barcode"]
            # processor = get_preprocessor(numerical_features = mrna_features, remainder='drop')
            # mrna_df_proc = processor.fit_transform(self.mrna_df)
            pass
        else:
            pass



    # def _get_traintest_datasets(self):
    #     """Initializes datasets for train_test modality and set dimensions of embeddings for modalities used"""
    #     self.clin_rna_proj_dim = None
        
    #     # ------------ DATASETS -------------
    #     if self.modality == 'wsi':
    #         # -------------------UNIMODAL 
    #         # Big unimodal training (356 patients)
    #         self.train_ds = self._get_wsi_dataset(self.trainval_df, self.gconfig.WSI_SOURCE, self.gconfig.EMB_GRANULARITY, self.gconfig.REPR_GRANULARITY)
    #         # Test on multimodal patients only (17 patients)
    #         self.test_ds = self._get_wsi_dataset(self.test_multimodal_df, self.gconfig.WSI_SOURCE, self.gconfig.EMB_GRANULARITY, self.gconfig.REPR_GRANULARITY)
            
    #         # # Small unimodal training (only on 80 multimodal patients)
    #         # trainval_multimodal_df = self.trainval_df[self.trainval_df['bcr_patient_barcode'].isin(self.multimodal_trainval_pts)].reset_index(drop=True)
    #         # self.train_ds = self._get_wsi_dataset(trainval_multimodal_df, self.gconfig.WSI_SOURCE, self.gconfig.EMB_GRANULARITY, self.gconfig.REPR_GRANULARITY)
    #         # self.test_ds = self._get_wsi_dataset(self.test_multimodal_df, self.gconfig.WSI_SOURCE, self.gconfig.EMB_GRANULARITY, self.gconfig.REPR_GRANULARITY)
            
    #         self.wsi_dim = self.train_ds.embed_dim
    #         self.clin_rna_proj_dim = None
            
    #     elif self.modality == 'wsi_rna':
    #         # -------------------MULTIMODAL
    #         self.train_ds = MultimodalSlideDataset(targets_df = self.os_metadata_df,
    #                                                 rna_df = self.rna_emb_df.drop(columns=['set']),
    #                                                 wsi_paths_df = self.os_wsi_metadata_df,
    #                                                 clinical_df = self.clinical_df_proc,
    #                                                 use_modalities = ['rna', 'wsi'],  # target is always included
    #                                                 wsi_source = self.gconfig.WSI_SOURCE.lower(),
    #                                                 emb_granularity = self.gconfig.EMB_GRANULARITY.lower(),
    #                                                 patients_subset_ids = self.multimodal_trainval_pts)

    #         self.test_ds = MultimodalSlideDataset(targets_df = self.os_metadata_df,
    #                                                 rna_df = self.rna_emb_df.drop(columns=['set']),
    #                                                 wsi_paths_df = self.os_wsi_metadata_df,
    #                                                 clinical_df = self.clinical_df_proc,
    #                                                 use_modalities = ['rna', 'wsi'],  # target is always included
    #                                                 wsi_source = self.gconfig.WSI_SOURCE.lower(),
    #                                                 emb_granularity = self.gconfig.EMB_GRANULARITY.lower(),
    #                                                 patients_subset_ids = self.multimodal_test_pts)
                
    #         # Modality-specific embeddings dimensions
    #         self.wsi_dim = self.train_ds[0]['wsi'].shape[0] if self.train_ds[0]['wsi'].dim() < 2 else self.train_ds[0]['wsi'].shape[1] # To adapt to both slide-level & ptch-level embeddings
    #         if self.rna_dim != self.train_ds[0]['rna'].shape[0]:
    #             raise ValueError('RNA embedding dimensions from dataset is different from the specified number') 
    #         #self.clin_dim =  self.test_ds[0]['clinical'].shape[0]

    #         # fusion strategy
    #         if self.fusion == 'concat':
    #             self.fusion_dim = self.sconfig.wsi_proj_dim + self.rna_dim #+ self.clin_dim
    #         elif self.fusion == 'concat_proj':
    #             self.clin_rna_proj_dim = self.sconfig.clin_rna_proj_dim 
    #             self.fusion_dim = self.sconfig.wsi_proj_dim + self.clin_rna_proj_dim * 1 #(*2 if also using clinical) 
    #         else:
    #             raise ValueError(f"Fusion method {self.fusion} not recognized. Please use 'concat' or 'concat_proj'.")
        
    #     else:
    #         raise ValueError(f"Unsupported modality {self.modality}")
        
    #     # Train/test dataset sizes
    #     self.n_train_WSIs = len(self.train_ds)
    #     self.n_test_WSIs = len(self.test_ds)
    #     self.n_train_patients = self.train_ds.wsi_paths_df['bcr_patient_barcode'].nunique()
    #     self.n_test_patients = self.test_ds.wsi_paths_df['bcr_patient_barcode'].nunique()
    #     self.logger.info(f"Train dataset size: {self.n_train_WSIs} WSIs (from {self.n_train_patients} patients)")
    #     self.logger.info(f"Test dataset size: {self.n_test_WSIs} WSIs (from {self.n_test_patients} patients)")



    # def _train_test_wandb_run(self):
    #     '''1 sweep = 1 run = 1 provided config to use to train the model on trainval and test on 
    #     test set (patients) from test centers (not by folds, just a single model)'''
    #     self.run = wandb.init(project = self.wandb_proj_name,
    #                           job_type = 'TrainTest')
    #     self.run.name = self.sweep_name 
    #     self.run_dir = self.sweep_dir
        
    #     self._set_run_tree_directory(self.run_dir)
    #     # get current sweep config
    #     self.sconfig = wandb.config
    #     self.logger.info(f"Run id: {self.run.id} | Run name: {self.run.name}")
    #     # Initialize dictionaries storing metrics
    #     self.epoch_metrics_cumulator, self.metrics_history = initialize_metrics_info(task=self.gconfig.TASK, n_epochs=self.sconfig.n_epochs, splits=['train', 'test'])
        
    #     self.logger.info(f" =============================== Train-Test start for provided config =============================== ")
    #     self.logger.info(f"wandb config: \n{dict(self.sconfig)}\n")
        
    #     self._get_traintest_datasets()
    

    #     #---------- MODEL INITIALIZATION -------------#
    #     self.model = self.init_model(modality = self.modality,
    #                                 embed_granularity = self.gconfig.EMB_GRANULARITY.lower(),
    #                                 repr_granularity = self.gconfig.REPR_GRANULARITY.lower(), 
    #                                 fusion_name = self.fusion, 
    #                                 fusion_dim = self.clin_rna_proj_dim,
    #                                 rna_dim = self.rna_dim,
    #                                 clin_dim = None)
    #     self.model.to(self.device)
    #     # Save model params 
    #     self.tot_trainable_params = self.model.get_params_summary(save=True, save_dir=self.run_configs_dir)
    #     # Set scheduler
    #     self.lr_scheduler = self.get_scheduler(self.model.optimizer, scheduler_name=self.sconfig.lr_scheduler, restart=self.sconfig.lr_restart, warmup=self.sconfig.lr_warmup)
        
    #     # ---------------- Training mode ------------------
    #     # self.run.watch(self.model, log='all')
    #     self.set_training_mode(self.model)                              # BGD vs accumulated BGD (with batch_size = 1)
    #     self.batch_size = self.get_batch_size(self.training_mode)       # batch_size vs 1 

    #     # -------------- DATALOADERS -------------
    #     self.train_dl, _, self.test_dl = self._create_dataloaders(train_ds=self.train_ds, val_ds=None, test_ds=self.test_ds)

    #     #---------------------Start train & test on fold i---------------------------#
    #     trainer = Trainer(gconfig = self.gconfig, sweep_config = self.sconfig, 
    #                         # Datasets
    #                         train_dl = self.train_dl, val_dl = None, test_dl = None, 
    #                         #model and training params
    #                         model = self.model, 
    #                         early_stop = self.sconfig.early_stop, 
    #                         fold = None,
    #                         batch_size = self.batch_size,
    #                         scheduler = self.lr_scheduler,
    #                         training_mode = self.training_mode,
    #                         device = self.device, 
    #                         # Metrics
    #                         epoch_metrics_cumulator = self.epoch_metrics_cumulator, 
    #                         metrics_history = self.metrics_history, 
    #                         # logging
    #                         logger = self.logger,
    #                         save_checkpoints=True,
    #                         exp_path=self.run_dir)
        
    #     self.logger.info(f"- Training start")
    #     self.trained_model, self.ckpt = trainer.train(validate=False)
    #     self.logger.info(f"- Training done.\n")
        
    #     # test
    #     self.logger.info(f"Start testing...")
    #     test_res = trainer.test(self.test_dl)
    #     self.logger.info(f"Test results: {test_res}")   # {'test_loss': ..., 'test_c_index': ...}
        
    #     self.logger.info(f"... Logging final results.")
    #     # Log epoch-by-epoch curves for train-test
    #     log_fold_epoch_metrics_to_wandb(self.metrics_history)
    #     other_metrics_to_log = {'n_params': self.tot_trainable_params,
    #                             'n_train_WSIs': self.n_train_WSIs,
    #                             'n_train_pts': self.n_train_patients,
    #                             'n_test_WSIs': self.n_test_WSIs,
    #                             'n_test_pts': self.n_test_patients,
    #                             'train_loss': self.metrics_history['train_loss'][-1],
    #                             'train_c_index': self.metrics_history['train_c_index'][-1],
    #                             'test_c_index': round(test_res['test_c_index'], 3)}
    #     self.run.log(other_metrics_to_log)


    #     # --------- Latent Space Visualization -------------------
    #     wsi_latent_train_df = trainer.extract_wsi_latents(self.train_ds, self.trained_model, self.device, "trainval")
    #     wsi_latent_test_df  = trainer.extract_wsi_latents(self.test_ds,  self.trained_model, self.device, "test")

    #     wsi_latent_df = pd.concat([wsi_latent_train_df, wsi_latent_test_df], ignore_index=True)
    #     out_path = self.run_results_dir / "wsi_latent_embeddings.csv"
    #     wsi_latent_df.to_csv(out_path, index=False)
    #     self.logger.info(f"Saved WSI-only encoded embeddings to {out_path}")

    #     self.logger.info(f"Plotting UMAP of WSI latent embeddings...")
    #     # Color by medical center + event
    #     plot_wsi_latent_umap(wsi_latent_df, self.run_results_dir / "umap_center_event_WSI.pdf", color_by="center_event", id_col="bcr_patient_barcode")


    #     # --------- Train/Test completed -------------------
    #     time_str = datetime.now().strftime('%Y-%m-%d_%H.%M.%S') # we will use the timestamp to help identify training runs
    #     self.logger.info(f"{time_str}: Ending {type(self).__name__}.")
    #     wandb.finish()




if __name__ == '__main__':
    #mp.set_sharing_strategy("file_system")
    
    app = SweepRunner(
        config_path='/D34H_CNSt_aizoOn/code/frignanese/d34h-fbk-aizoon_cnst/SurvWR/_src/config/config_giga_slide.yaml', 
        sweep_config_path='/D34H_CNSt_aizoOn/code/frignanese/d34h-fbk-aizoon_cnst/SurvWR/_src/config/exp02/BestConfigs_sweep/multi_sweep_config_giga_slide.yaml',
        mode='cv_heldout')

    # app.run_EDA()
    app.run_sweep('cv_heldout')


    

