import os
import sys
import glob
import torch
import wandb
import argparse
import logging
import datetime
import numpy as np
import pandas as pd
from types import SimpleNamespace
from pathlib import Path
import copy

#sklearn
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
# torch
from torch.utils.data import DataLoader
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import Subset
# torchsurv
from torchsurv.metrics.cindex import ConcordanceIndex
from torchsurv.metrics.brier_score import BrierScore

# local modules
from models.classifiers import FCNet, AMILFCNet
from models.survival_net import DeepHazardPT
from dataset.dset import SlideWSIDataset, PatientWSIDataset
from utils.helpers import generate_experiment_name, get_loss, get_optimizer, my_collate, my_collate_survival, save_checkpoint, load_checkpoint, \
    build_wandb_sweep_config, reset_wandb_env, get_logger, set_seed, format_sweep_config
from utils.metrics import initialize_metrics_info, compute_batch_metrics, get_wandb_log_dict, \
    compute_and_update_epoch_metrics
from utils.earlystop import EarlyStopping
from utils.data_processing import get_scaler, build_wsi_metadata_df_from_paths, get_patients_by_available_modality, encode_clinical_features, \
    split_wsi_metadata_by_center, load_mRNA_embeddings_df, load_survival_data, load_clinical_data, load_wsi_metadata

import config.global_config as gconfig
from config.sweep_config import sweep_config


sklearn.set_config(transform_output="pandas")


class CVSweeper:
    
    def __init__(self, gconfig):         
        self.gconfig = gconfig 
        
        self.time_str = datetime.datetime.now().strftime('%Y-%m-%d_%H.%M.%S') # we will use the timestamp to help identify training runs
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        set_seed(self.gconfig.SEED)
        
        #self.logger = get_logger()
        # wandb.login(relogin=True, key=WANDB_API_KEY)
        self.use_wandb = True if os.environ.get("WANDB_API_KEY") is not None else False
        if self.use_wandb:
            print("WandB API Key found. Logging into WandB...")
            wandb.login(key=os.environ.get("WANDB_API_KEY"))
        else:
            print("No WandB API Key found. Skipping WandB integration.")


        self.exp_name = generate_experiment_name()
        self.exp_outpath = os.path.join(self.gconfig.OUTPATH, f"{self.gconfig.WSI_SOURCE.lower()}_{self.gconfig.EMB_GRANULARITY.lower()}_{self.gconfig.REPR_GRANULARITY.lower()}", self.exp_name)
        os.makedirs(self.exp_outpath, exist_ok=True)

        self.logger = get_logger(filepath=os.path.join(self.exp_outpath, f'{self.exp_name}_log.txt'))

    def run_experiment(self):
        ###########################################################     DATA LOADING & PROCESSING     ################################################################################################################
        self.scaler = None
        
        ############ OS
        self.os_df, self.os_patients_by_modality = load_survival_data(self.gconfig.OS_PATH, verbose=1)
        # Encode target
        self.os_df['event'] = self.os_df['event'].apply(lambda e: 1 if e == 'Dead' else 0)

        ############ CLINICAL
        self.clinical_df = load_clinical_data(self.gconfig.CLIN_PATH, valid_patients=self.os_patients_by_modality['all'])
        self.clinical_df = encode_clinical_features(self.clinical_df, numerical_f=['age_at_initial_pathologic_diagnosis'], categorical_f=['gender', 'prior_glioma', 'histological_type'])

        ####################       mRNA EMBEDDINGS
        self.mrna_emb_df = load_mRNA_embeddings_df(self.gconfig.MRNA_EMB_PATH, embedding_dim=10, patients_by_modality=None, verbose=1)    
        self.shuffle_splits_df = self.mrna_emb_df.copy()[['bcr_patient_barcode', 'split', 'set']]
        self.bimodal_trainval_pts_mrna = self.shuffle_splits_df['bcr_patient_barcode'].unique().tolist()

        ############  WSI EMBEDDINGS 
        # Get path of embedding depending on wsi embedding model source (GIGA vs UNI) and grandularity (slide vs patch)
        self.wsi_embeddings_dir_path = Path(self.gconfig.WSI_EMB_PATHS[self.gconfig.WSI_SOURCE][self.gconfig.EMB_GRANULARITY])
        self.wsi_metadata_df = load_wsi_metadata(self.gconfig.EMB_GRANULARITY, self.wsi_embeddings_dir_path, valid_patients=self.os_patients_by_modality['all'])
        self.os_wsi_metadata_df = self.os_df.merge(self.wsi_metadata_df, how='inner', on="bcr_patient_barcode")
        # Split into train and test set according to center of origin
        self.trainval_df, self.test_df, self.trainval_patients, self.test_patients = split_wsi_metadata_by_center(self.os_wsi_metadata_df, self.os_patients_by_modality, test_centers=self.gconfig.TEST_CENTERS, verbose=1)
        # Datasets
        # self.trainval_ds = self.get_dataset(self.trainval_df, self.gconfig.REPR_GRANULARITY, self.gconfig.WSI_SOURCE, self.gconfig.EMB_GRANULARITY, scaler=None)
        # self.test_ds = self.get_dataset(self.test_df, self.gconfig.REPR_GRANULARITY, self.gconfig.WSI_SOURCE, self.gconfig.EMB_GRANULARITY, scaler=None)
        # self.emb_dim = self.trainval_ds[0][0].shape[-1]
        
        # Separate unimodal patients that are always in training set from bimodal patients to separate according to folds of shuffle split
        self.train_patients_wsi_only = np.setdiff1d(self.trainval_patients, self.bimodal_trainval_pts_mrna).tolist()
        self.train_df_wsi = self.os_wsi_metadata_df[self.os_wsi_metadata_df['bcr_patient_barcode'].isin(self.train_patients_wsi_only)]
       

        for fold in range(self.gconfig.N_FOLDS_CV): 
            #sweep_config = build_wandb_sweep_config(self.gconfig.parameters)
            sconfig = copy.deepcopy(sweep_config)
            # Update sweep config file
            sconfig['name']=f"{self.exp_name}_fold{fold}"
            sconfig['parameters'].update(
                {   
                    'fold':{'values': [fold]},
                    'n_folds': {'values': [self.gconfig.N_FOLDS_CV]},
                    'seed': {'values':[self.gconfig.SEED]},
                    'wsi_source':{'values':[self.gconfig.WSI_SOURCE]},
                    'emb_granularity':{'values':[self.gconfig.EMB_GRANULARITY]},
                    'repr_granularity':{'values':[self.gconfig.REPR_GRANULARITY]},
                    'start_epoch': {'values':[self.gconfig.START_EPOCH]},
                    'log_cadence': {'values':[self.gconfig.LOG_CADENCE]},
                    'val_cadence': {'values':[self.gconfig.VALIDATION_CADENCE]},
                    'checkpoint_cadence':{'values':[self.gconfig.CHECKPOINT_CADENCE]}
                    }
                )
            sweep_id = wandb.sweep(sconfig, project=self.gconfig.WANDB_PROJ_NAME)
            print(f"Sweep of fold {fold} initialized with ID: {sweep_id}")
            # Start the sweep
            wandb.agent(sweep_id, function=self.run_sweep, count=self.gconfig.N_RUNS_WANDB)


    def run_sweep(self):
        # get current sweep config
        self.run = wandb.init(project = gconfig.WANDB_PROJ_NAME)
        # self.run = wandb.init(#project = gconfig.WANDB_PROJ_NAME, 
        #                     #name = datetime.datetime.now().strftime('%Y-%m-%d_%H.%M.%S'),
        #                     job_type = 'Train')
        # get current sweep config
        self.sconfig = wandb.config
        
        # Set output directory for current run for current fold
        fold_run_dir = os.path.join(self.exp_outpath, f"fold_{self.sconfig.fold}")
        run_results_dir = os.path.join(fold_run_dir, 'results')
        os.makedirs(run_results_dir, exist_ok=True)
        run_checkpoints_dir = os.path.join(fold_run_dir, 'checkpoints')
        os.makedirs(run_checkpoints_dir, exist_ok=True)

        # Dataloaders full (not divided by folds) 
        # self.trainval_dl = self.get_dataloader(self.trainval_ds, batch_size=self.sconfig.batch_size)
        # self.test_dl = self.get_dataloader(self.test_ds, batch_size=self.sconfig.batch_size)
            
        self.logger.info(f"- Building train/val datasets and dataloaders for current fold")
        # Subset of train patients (bimodal) for current fold
        fold_train_patients_bimodal = self.shuffle_splits_df[(self.shuffle_splits_df['split'] == self.sconfig.fold) & (self.shuffle_splits_df['set'] == 'Train')]['bcr_patient_barcode'].unique().tolist()
        # Subset of test patients (bimodal) for current fold
        fold_val_patients_bimodal = self.shuffle_splits_df[(self.shuffle_splits_df['split'] == self.sconfig.fold) & (self.shuffle_splits_df['set'] == 'Test')]['bcr_patient_barcode'].unique().tolist()
        #print(f'From mrna_emb_df (bimodal, n={len(self.bimodal_trainval_pts)}): \n- Train pts: {len(split_train_pts_bi)} | Val pts: {len(split_val_pts_bi)}')
        # Full training set patients for current fold
        train_pts = self.train_patients_wsi_only + fold_train_patients_bimodal
        
        # Dataframes
        train_df = self.os_wsi_metadata_df[self.os_wsi_metadata_df['bcr_patient_barcode'].isin(train_pts)]
        #train_df = train_df.iloc[:50]
        val_df = self.os_wsi_metadata_df[self.os_wsi_metadata_df['bcr_patient_barcode'].isin(fold_val_patients_bimodal)]

        # Datasets
        self.train_ds = self.get_dataset(train_df, self.gconfig.REPR_GRANULARITY, self.gconfig.WSI_SOURCE, self.gconfig.EMB_GRANULARITY, scaler=None)
        self.val_ds = self.get_dataset(val_df, self.gconfig.REPR_GRANULARITY, self.gconfig.WSI_SOURCE, self.gconfig.EMB_GRANULARITY, scaler=None)
        self.emb_dim = self.train_ds[0][0].shape[-1]
        # Dataloaders
        self.train_dl = self.get_dataloader(self.train_ds, batch_size=self.sconfig.batch_size)
        self.val_dl = self.get_dataloader(self.val_ds, batch_size=self.sconfig.batch_size)
        
        # Initialize dictionaries storing metrics
        self.epoch_metrics_cumulator, self.metrics_history = initialize_metrics_info(task='survival', n_epochs=self.sconfig.n_epochs)

        # initialize model 
        self.model = self.initialize_model()
        self.model.to(self.device)
        self.run.watch(self.model, log='all')
        #self.logger.info(f"Model initialized")


        self.logger.info(f"- Training start")
        # Train and validate model on train/val test
        self.train(self.train_dl, self.val_dl, fold=self.sconfig.fold, output_dir=fold_run_dir)
        self.logger.info(f"- Training done.")
        self.logger.info(f"{self.time_str}: Ending {type(self).__name__}.")
        
        wandb.finish()    




    def initialize_model(self):
        if self.gconfig.EMB_GRANULARITY.lower() == 'slide' and self.gconfig.REPR_GRANULARITY.lower() == 'slide':
            return DeepHazardPT(input_dimension=self.emb_dim, layer_sizes=self.sconfig.hidden_layers_units, lr=self.sconfig.lr, l1=self.sconfig.l1, l2=self.sconfig.l2, optimizer=self.sconfig.optimizer, activation=self.sconfig.activation, attention=False)
        else:
            return DeepHazardPT(input_dimension=self.emb_dim, layer_sizes=self.sconfig.hidden_layers_units, lr=self.sconfig.lr, l1=self.sconfig.l1, l2=self.sconfig.l2, optimizer=self.sconfig.optimizer, activation=self.sconfig.activation, attention=True)





    def get_dataset(self, dataframe, repr_granularity:str='slide', wsi_source:str='giga', emb_granularity:'str'='slide', scaler=None):
        repr_granularity = repr_granularity.lower() # REPR_GRANULARITY == slide vs patient
        # if repr_granularity == 'slide':
        #     setattr(self, f'{split}_ds', SlideWSIDataset(df=getattr(self, f'df_{split}'), scaler=self.scaler, wsi_source=gconfig.WSI_SOURCE, emb_granularity=gconfig.EMB_GRANULARITY))
        # elif repr_granularity == 'patient':
        #     setattr(self, f'{split}_ds', PatientWSIDataset(df=getattr(self, f'df_{split}'), scaler=self.scaler, wsi_source=gconfig.WSI_SOURCE, emb_granularity=gconfig.EMB_GRANULARITY))
        if repr_granularity == 'slide':
            ds = SlideWSIDataset(df=dataframe, scaler=scaler, wsi_source=wsi_source, emb_granularity=emb_granularity)
        if repr_granularity == 'patient':
            ds = PatientWSIDataset(df=dataframe, scaler=scaler, wsi_source=wsi_source, emb_granularity=emb_granularity)
        return ds

    def get_dataloader(self, dataset, batch_size):
        # if batch_size is None:
        #     try:
        #         batch_size = self.sconfig['batch_size']
        #     except:
        #         try:
        #             batch_size = self.sconfig.batch_size
        #         except:
        #             raise ValueError('Batch size not an attribute of sconfig')
        #setattr(self, f'{split}_dl', DataLoader(getattr(self, f'{split}_ds'), shuffle=True, batch_size=batch_size, collate_fn = my_collate))
        dl = DataLoader(dataset, shuffle=True, batch_size=batch_size, collate_fn = my_collate_survival)
        return dl

    def train_epoch(self, dataloader, epoch_idx=0, step=0):
        self.model.train()
        # all_preds = []
        # all_times = []
        # all_events = []
        
        for batch_n, (x, y) in enumerate(dataloader):  
            x = x.to(self.device)
            y = y.to(self.device)
            
            if x.size(0) == 1:
                x = x.squeeze(0)
            if x.dim() == 1:
                x = x.unsqueeze(0)
            self.model.optimizer.zero_grad()
            y_pred = self.model(x)
            loss = self.model.compute_loss(y, y_pred)

            #torch.autograd.set_detect_anomaly(True)
            loss.backward()
            self.model.optimizer.step()

            # Accumulate batch loss
            self.epoch_metrics_cumulator['loss'] += loss.item()
        #     # Accumulate predictions and ground truth
        #     all_preds.append(y_pred.detach().cpu())
        #     all_times.append(y[:, 0].detach().cpu())
        #     all_events.append(y[:, 1].detach().cpu())

        # # Stack all predictions and targets after all batches
        # preds = torch.cat(all_preds).squeeze()   # shape [N]
        # times = torch.cat(all_times)             # shape [N]
        # events = torch.cat(all_events).bool()    # shape [N]

        # # ---- Compute C-index ----
        # c_index = ConcordanceIndex()
        # c_idx = float(c_index(preds, events, times))
        # self.epoch_metrics_cumulator['c_index'] = c_idx


    def eval_epoch(self, test_dataloader, train_dataloader=None, epoch_idx=0, step=0):
        self.model.eval()

        def run_eval(dataloader, split_name):
            all_preds, all_times, all_events = [], [], []
            with torch.no_grad():
                for batch_n, (x, y) in enumerate(dataloader):
                    x = x.to(self.device)
                    y = y.to(self.device)
                    if x.size(0) == 1:
                        x = x.squeeze(0)
                    if x.dim() == 1:
                        x = x.unsqueeze(0)
                    
                    y_pred = self.model(x)
                    # Compute loss on for evaluation set, for training is already computed in train
                    if split_name in ['val', 'test']:
                        loss = self.model.compute_loss(y, y_pred)
                        self.epoch_metrics_cumulator['loss'] += loss.item()
                    
                    all_preds.append(y_pred.detach().cpu())
                    all_times.append(y[:, 0].detach().cpu())
                    all_events.append(y[:, 1].detach().cpu())
            
            preds = torch.cat(all_preds).squeeze()
            times = torch.cat(all_times)
            events = torch.cat(all_events).bool()

            c_index = ConcordanceIndex()
            c_idx = float(c_index(preds, events, times))
            self.epoch_metrics_cumulator['c_index'] = c_idx

            compute_and_update_epoch_metrics(metrics_history=self.metrics_history, 
                                            metrics_storer=self.epoch_metrics_cumulator,
                                            split_name=split_name,
                                            epoch_idx=epoch_idx, 
                                            length_dl=len(dataloader))
            if split_name == 'train':                                
                print(f"[Epoch {epoch_idx}] {split_name.capitalize()} | C-Index: {c_idx:.4f}")
            if split_name in ['val', 'test']:
                print(f"[Epoch {epoch_idx}] {split_name.capitalize()} | Loss: {loss:.4f}  ,  C-Index: {c_idx:.4f}")

        # Evaluate on test (val) set
        run_eval(test_dataloader, 'val')

        # Optional: evaluate C-index on train set in eval mode
        if train_dataloader is not None:
            run_eval(train_dataloader, 'train')

    # def eval_epoch(self, test_dataloader, train_dataloader=None, epoch_idx=0, step=0):
    #     self.model.eval()
    #     all_preds = []
    #     all_times = []
    #     all_events = []

    #     with torch.no_grad():
    #         for batch_n, (x, y) in enumerate(test_dataloader):
    #             x = x.to(self.device)
    #             y = y.to(self.device)
    #             if x.size(0) == 1:      # If batch size == 1
    #                 x = x.squeeze(0)    # Remove batch size dimension
    #             if x.dim() == 1:        # if 1 single value 
    #                 x = x.unsqueeze(0)  # Add a dimension to behave always in the same way  
    #             y_pred = self.model(x)
    #             print(f'y_pred shape: {y_pred.shape}')
    #             loss = self.model.compute_loss(y, y_pred)

    #             all_preds.append(y_pred.detach().cpu())
    #             all_times.append(y[:,0].detach().cpu())
    #             all_events.append(y[:,1].detach().cpu())

    #             self.epoch_metrics_cumulator['loss'] += loss.item()

    #     # After all batches, stack the predictions and targets
    #     preds = torch.cat(all_preds)           # shape [N]
    #     times = torch.cat(all_times)           # shape [N]
    #     events = torch.cat(all_events).bool()  # shape [N]

    #     # ---- C-INDEX ----
    #     c_index = ConcordanceIndex()
    #     #c_idx = c_index(preds, events, times).item()
    #     c_idx = float(c_index(preds, events, times))
    #     self.epoch_metrics_cumulator['c_index'] = c_idx

    #     print(f"[Epoch {epoch_idx}] C-Index: {c_idx:.4f}")

        # # ---- BRIER SCORE ----
        # # Choose evaluation times (e.g. quartiles of observed time)
        # evaluation_times = torch.quantile(times[events], torch.tensor([0.25, 0.5, 0.75])).unique()
        # # Compute IPCW
        # ipcw_weights = get_ipcw(events, times, evaluation_times)
        # # Convert risk predictions to pseudo survival probabilities:
        # # For Cox-like models, lower risk = longer survival
        # survival_probs = torch.sigmoid(-preds.unsqueeze(1).expand(-1, len(evaluation_times)))
        
        # brier_score = BrierScore()
        # bs = brier_score(survival_probs, events, times, evaluation_times, ipcw_weights)
        # ibs = bs.integral()          # Integrated Brier Score
        # # brier = ConcordanceIndex(survival_probs, events, times, evaluation_times, ipcw_weights)
        # # ibs = brier.integral().item()

        # #self.epoch_metrics_cumulator['brier_score'] = brier.tolist()
        # self.epoch_metrics_cumulator['ibs'] = ibs

        
        

    def train(self, train_dataloader, test_dataloader=None, fold=None, output_dir=''):

        self.model.train()

        # Initialize EarlyStop object 
        if self.sconfig.early_stop:
            early_stopper = EarlyStopping(patience=self.sconfig.patience, 
                                        metrics=[self.sconfig.es_metric],
                                        directions=[self.sconfig.es_metric_dir],
                                        verbose=True)
        

        # training loop
        for epoch_idx in range(0, self.sconfig.n_epochs):
            self.logger.info(f"{datetime.datetime.now().strftime('%Y-%m-%d_%H.%M.%S')}: Epoch {epoch_idx + 1} of {self.sconfig.n_epochs} -------")
            # Path were model checpoint will be saved
            # checkpoint_dir = os.path.join(self.fold_checkpoints_dir, f'epoch_{epoch_idx+1}')
            # os.makedirs(checkpoint_dir, exist_ok=True)
            
    
            #model_outpath = os.path.join(output_dir, 'checkpoints', f'fold_{self.sconfig.fold}', f'epoch_{epoch_idx+1}', 'model_state_dict.pth')
            model_outpath = os.path.join(output_dir, 'checkpoints', f'epoch_{epoch_idx+1}', 'model_state_dict.pth')

            # Train epoch, compute metrics and update self.epoch_metrics_cumulator
            self.train_epoch(train_dataloader, epoch_idx=epoch_idx, step=epoch_idx+self.gconfig.START_EPOCH) # metrics get reset at the end of each epoch, so you should be able to overwrite instances of each metric when going from training to validation to test
            compute_and_update_epoch_metrics(metrics_history = self.metrics_history, metrics_storer = self.epoch_metrics_cumulator, split_name='train', epoch_idx=epoch_idx, length_dl=len(train_dataloader))
            epoch_train_loss = self.metrics_history['train_loss'][epoch_idx]
            print(f'Train_loss: {epoch_train_loss}')
            
            # Validate model at current epoch on validation set 
            if test_dataloader is not None:        
                if (epoch_idx + 1) % self.gconfig.VALIDATION_CADENCE == 0 or (epoch_idx + 1) == self.sconfig.n_epochs:
                    print('Validating epoch')
                    self.eval_epoch(test_dataloader, train_dataloader, epoch_idx=epoch_idx//self.gconfig.VALIDATION_CADENCE, step=epoch_idx+self.gconfig.START_EPOCH)
                    #compute_and_update_epoch_metrics(metrics_history = self.metrics_history, metrics_storer = self.epoch_metrics_cumulator, split_name='val', epoch_idx=epoch_idx, length_dl=len(test_dataloader))
                    epoch_val_loss = self.metrics_history['val_loss'][epoch_idx]
                    print(f'Val_loss: {epoch_val_loss}')
                else:
                    epoch_val_loss = None

            # Log epoch metrics to wandb
            if ((epoch_idx + 1) % self.gconfig.LOG_CADENCE == 0) or ((epoch_idx + 1) == self.sconfig.n_epochs):
                self.logger.info(f"- Logging to wandb...")
                wandb_log_dict = get_wandb_log_dict(self.metrics_history, epoch_idx)
                self.run.log(wandb_log_dict)
            
            #####   EARLY STOPPING
             # If test set was evaluated at least once, check if there was improvement to trigger earlystop
            if epoch_val_loss is not None and self.sconfig.early_stop:
                # Check if there was improvement in evaluation loss
                early_stopper(val_metrics={'val_loss': epoch_val_loss}, model=self.model)   
                # If no improvement and patient reached
                if early_stopper.stop_training:
                    self.logger.info(f"Early stopping triggered at epoch {epoch_idx+1}")
                    self.best_epoch = epoch_idx+1
                    # Log to wandb
                    wandb_log_dict = get_wandb_log_dict(self.metrics_history, epoch_idx)
                    self.run.log(wandb_log_dict)
                    # Load in self.model the last best model stored in early_stop object
                    self.model.load_state_dict(early_stopper.best_model)
                    break

            
            # If earlystop not triggered (loss improved), save model each n epochs or if it is the last epoch
            # if (epoch_idx + 1) % self.gconfig.CHECKPOINT_CADENCE == 0 or (epoch_idx + 1) == self.sconfig.n_epochs:
            #     print(f'Saving model to: {model_outpath}')
            #     save_checkpoint(epoch_idx, self.model, self.model.optimizer, filepath=model_outpath)

            # print info on epoch for loss and c_index 
            curr_train_loss = self.metrics_history['train_loss'][epoch_idx]
            curr_val_loss = self.metrics_history['val_loss'][epoch_idx]
            curr_train_cindex = self.metrics_history['train_c_index'][epoch_idx]
            curr_val_cindex = self.metrics_history['val_c_index'][epoch_idx]
            # curr_train_ibs = self.metrics_history['train_ibs'][fold, epoch_idx]
            # curr_val_ibs = self.metrics_history['val_ibs'][fold, epoch_idx] 
            self.logger.info(f"\n{datetime.datetime.now().strftime('%Y-%m-%d_%H.%M.%S')}: Epoch {epoch_idx + 1} of {self.sconfig.n_epochs}, Fold: {self.sconfig.fold} | \
                LOSS: train: {epoch_train_loss:.3f}, val: {curr_val_loss:.3f}; C-INDEX: train: {curr_train_cindex:.3f}, val: {curr_val_cindex:.3f}")

    
        # Save checkpoint of the last improved epoch 
        print(f'Saving model to: {model_outpath}')
        save_checkpoint(epoch_idx, self.model, self.model.optimizer, filepath=model_outpath)
        print("Training and evaluation completed.")



        # average_metrics_per_fold = {
        #     key: values.mean(dim=1)  # shape: (n_folds,)
        #     for key, values in self.metrics_history.items()
        # }
        # #df_avg_metrics = pd.DataFrame(average_metrics_per_fold)
        # n_folds = next(iter(average_metrics_per_fold.values())).shape[0]
        # # initialize DataFrame with 'split' column
        # df_avg_metrics = pd.DataFrame({
        #     'split': list(range(n_folds)),
        #     **average_metrics_per_fold
        # })
        # df_avg_metrics.to_csv(os.path.join(self.run_results_dir,'results.csv'), index=False)

        
        
        


        
        

# if __name__ == '__main__':
    
#     cv_sweeper = CVSweeper(gconfig)
#     cv_sweeper.run_experiment()
    

