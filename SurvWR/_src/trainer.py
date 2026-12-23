import datetime
import numpy as np
import pandas as pd
from pathlib import Path
import math
# PyTorch
import torch
# torchsurv
from torchsurv.metrics.cindex import ConcordanceIndex
from torchsurv.metrics.brier_score import BrierScore

# Local modules
# from _src.models.fusion import FusionWrapper
# from _src.utils.metrics import compute_and_update_epoch_metrics
# from _src.utils.earlystop import EarlyStopping

# Local modules
from models.fusion import FusionWrapper
from utils.metrics import compute_and_update_epoch_metrics
from utils.earlystop import EarlyStopping

class Trainer:

    def __init__(self, gconfig, sweep_config, model, early_stop, device, epoch_metrics_cumulator, metrics_history, logger, batch_size=1, scheduler=None, training_mode='bgd'):
        self.gconfig = gconfig
        self.sconfig = sweep_config
        self.model = model
        self.device = device
        self.epoch_metrics_cumulator = epoch_metrics_cumulator
        self.metrics_history = metrics_history
        self.logger = logger
        self.batch_size = batch_size
        self.scheduler = scheduler
        self.training_mode = training_mode
                
        if early_stop:
            self.early_stopper = EarlyStopping(
                patience=sweep_config['patience'],
                metrics=sweep_config['es_metric'],
                directions=sweep_config['es_metric_dir'],
                logger=logger
            )
        else:
            self.early_stopper = None


    def train(self, train_dl, val_dl=None, fold=None, save_checkpoints=False, ckpt_path=None):
        """
        Trains the model for a specified number of epochs, optionally validating on a test set and supporting early stopping.
        Args:
            train_dl (DataLoader): DataLoader for the training dataset.
            fold (int, optional): Fold index for cross-validation. Used for organizing checkpoints and metrics. Defaults to None.
        """
        self.model.train()
        
        if self.scheduler is not None:
            self.lr_per_epoch = {'lr':[], 'epoch':[]}

        # training loop
        for epoch_idx in range(0, self.sconfig.n_epochs):
            self.logger.info(f"{datetime.datetime.now().strftime('%Y-%m-%d_%H.%M.%S')}: ------- Epoch {epoch_idx + 1} of {self.sconfig.n_epochs} -------")

            # Train epoch, compute metrics and update self.epoch_metrics_cumulator
            self.train_epoch(train_dl, epoch_idx=epoch_idx, fold=fold) # metrics get reset at the end of each epoch, so you should be able to overwrite instances of each metric when going from training to validation to test
            
            # Compute train C-index (no full c-index evaluation)
            self.eval(train_dl, split_name='train', epoch_idx=epoch_idx, fold=fold, metrics=['c_index'], update_history=True)

            
            # Extract training metrics for current epoch
            if fold is not None:
                epoch_train_loss = self.metrics_history['train_loss'][fold, epoch_idx]
                epoch_train_cindex = self.metrics_history['train_c_index'][fold, epoch_idx]
            else:
                epoch_train_loss = self.metrics_history['train_loss'][epoch_idx]
                epoch_train_cindex = self.metrics_history['train_c_index'][epoch_idx]
            
            
            # --------------- VALIDATION ---------------
            if val_dl is not None:
                ran_validation = False
                # Validate model at current epoch on validation set 
                if (((epoch_idx + 1) % self.gconfig.VALIDATION_CADENCE == 0) or ((epoch_idx + 1) == self.sconfig.n_epochs)):
                    ran_validation = True
                    self.logger.info(f"- Validating epoch...")
                    self.eval(val_dl, split_name='val', epoch_idx=epoch_idx, fold=fold, metrics=['loss','c_index'],  update_history=True)
                    
                    # Extract validation metrics for current epoch
                    if fold is not None:
                        epoch_val_loss = self.metrics_history['val_loss'][fold, epoch_idx]
                        epoch_val_c_index = self.metrics_history['val_c_index'][fold, epoch_idx]
                    else:
                        epoch_val_loss = self.metrics_history['val_loss'][epoch_idx]
                        epoch_val_c_index = self.metrics_history['val_c_index'][epoch_idx]

                    if fold is not None:
                        self.logger.info(f"{datetime.datetime.now().strftime('%Y-%m-%d_%H.%M.%S')}: Epoch {epoch_idx + 1}/{self.sconfig.n_epochs}, Fold: {fold} | LOSS: train: {epoch_train_loss:.3f}, val: {epoch_val_loss:.3f}; C-INDEX: train: {epoch_train_cindex:.3f}, val: {epoch_val_c_index:.3f}")
                    else:
                        self.logger.info(f"{datetime.datetime.now().strftime('%Y-%m-%d_%H.%M.%S')}: Epoch {epoch_idx + 1}/{self.sconfig.n_epochs} | LOSS: train: {epoch_train_loss:.3f}, val: {epoch_val_loss:.3f}; C-INDEX: train: {epoch_train_cindex:.3f}, val: {epoch_val_c_index:.3f}")
            
                #---   EARLY STOPPING
                # If test set was evaluated at least once, check if there was improvement to trigger earlystop
                if self.early_stopper is not None and ran_validation:

                    early_stop_metrics_dict = {
                        metric_name: (
                            self.metrics_history[metric_name][fold, epoch_idx]
                            if fold is not None
                            else self.metrics_history[metric_name][epoch_idx])
                        for metric_name in self.early_stopper.metrics_and_directions.keys()}
                    
                    # Check if there was improvement in chosen metrics
                    self.early_stopper(val_metrics=early_stop_metrics_dict, model=self.model)   
                    # If no improvement and patient reached
                    if self.early_stopper.stop_training:
                        self.logger.info(f"Early stopping triggered at epoch {epoch_idx+1}")
                        self.best_epoch = epoch_idx+1
                        break
            else:
                # Only log training metrics for current epoch if no validation performed
                if fold is not None:
                    self.logger.info(f"{datetime.datetime.now().strftime('%Y-%m-%d_%H.%M.%S')}: Epoch {epoch_idx + 1}/{self.sconfig.n_epochs}, Fold: {fold} | LOSS: train: {epoch_train_loss:.3f}; C-INDEX: train: {epoch_train_cindex:.3f}")
                else:
                    self.logger.info(f"{datetime.datetime.now().strftime('%Y-%m-%d_%H.%M.%S')}: Epoch {epoch_idx + 1}/{self.sconfig.n_epochs} | LOSS: train: {epoch_train_loss:.3f}; C-INDEX: train: {epoch_train_cindex:.3f}")

            # # If earlystop not triggered (loss improved), save model each n epochs or if it is the last epoch
            # if (epoch_idx + 1) % self.gconfig.CHECKPOINT_CADENCE == 0 or (epoch_idx + 1) == self.sconfig.n_epochs:
            #     print(f'Saving model to: {model_outpath}')
            #     save_checkpoint(epoch_idx, self.model, self.model.optimizer, filepath=model_outpath)
            

        # Load best model from EarlyStopping, if used
        if self.early_stopper is not None and self.early_stopper.best_model is not None:
            self.model.load_state_dict(self.early_stopper.best_model)
            self.logger.info("Restored best model weights from EarlyStopping.")

        # Decide which epoch we want to save
        self.save_epoch = self.best_epoch if hasattr(self, "best_epoch") else epoch_idx + 1
        # # Build in-memory checkpoint dict
        ckpt = self.get_ckpt(self.model, self.model.optimizer, self.save_epoch-1)

        if save_checkpoints:
            # Save checkpoint of the last epoch (if not early stopped) or best epoch (if early stopped)
            if fold is not None:
                ckpt_filepath = ckpt_path / f'ckpt_fold{fold}_ep{self.save_epoch}.pth'
            else:
                ckpt_filepath = ckpt_path / f'ckpt_ep{self.save_epoch}.pth'
            self.save_ckpt(self.model, self.model.optimizer, self.save_epoch-1, ckpt_filepath, self.logger)
            self.logger.info(f"Checkpoint of trained model saved at: {ckpt_filepath}")      

        return self.model, ckpt



    def _prepare_batch(self, x, y):
        """Move batch to device and handle input shapes."""
        y = y.to(self.device)
        
        if isinstance(x, dict):
            for k, v in x.items():
                if torch.is_tensor(v):
                    x[k] = v.to(self.device)
        else:
            x = x.to(self.device)
            if x.size(0) == 1:
                x = x.squeeze(0)
            if x.dim() == 1:
                x = x.unsqueeze(0)
        return x, y

    # def _forward(self, x):
    #     """Encode and predict."""
    #     x_enc = self.model.encode(**x) if isinstance(x, dict) else self.model.encode(x)
    #     return self.model.predict(x_enc)

    def _forward(self, x):
        if isinstance(x, dict):
            for k, v in x.items():
                if torch.is_tensor(v) and (torch.isnan(v).any() or torch.isinf(v).any()):
                    self.logger.warning(f"NaN/Inf in INPUT '{k}': nan={torch.isnan(v).sum()}, inf={torch.isinf(v).sum()}")
        
        x_enc = self.model.encode(**x) if isinstance(x, dict) else self.model.encode(x)
    
        if torch.isnan(x_enc).any():
            self.logger.warning(f"NaN appeared AFTER encode (LayerNorm/projection?)")
        
        return self.model.predict(x_enc)

    def _backward_step(self, loss):
        """Backward pass with optional anomaly detection."""
        if self.gconfig.DEBUG_MODE:
            torch.autograd.set_detect_anomaly(True)
        loss.backward()
        # torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)  #  NEW
        self.model.optimizer.step()

    # def _backward_step(self, loss):
    #     if self.gconfig.DEBUG_MODE:
    #         torch.autograd.set_detect_anomaly(True)

    #     loss.backward()

    #     total_norm = torch.nn.utils.clip_grad_norm_(
    #         self.model.parameters(),
    #         max_norm=1.0,
    #         error_if_nonfinite=False,
    #     )

    #     if not torch.isfinite(total_norm):
    #         self.logger.warning(f"Non-finite grad norm: {total_norm}. Skipping optimizer step.")
    #         self.model.optimizer.zero_grad(set_to_none=True)
    #         return False

    #     self.model.optimizer.step()

    #     for name, p in self.model.named_parameters():
    #         if p.requires_grad and not torch.isfinite(p).all():
    #             raise RuntimeError(f"Non-finite parameter after optimizer.step(): {name}")

    #     return True


    def train_epoch(self, dataloader, epoch_idx=0, fold=None):
        self.model.train()
        
        if self.training_mode == 'accumulated_bgd':
            preds_accum, y_accum = [], []
            
            for batch_n, (x, y) in enumerate(dataloader):
                x, y = self._prepare_batch(x, y)
                self.model.optimizer.zero_grad()
                
                preds = self._forward(x)
                preds_accum.append(preds)
                y_accum.append(y)
                
                if ((batch_n + 1) % self.sconfig.accum_batch_size == 0) or ((batch_n + 1) == len(dataloader)):
                    preds = torch.cat(preds_accum, dim=0)
                    ys = torch.cat(y_accum, dim=0)
                    
                    if (ys[:, 1] == 1).sum().item() == 0:
                        preds_accum, y_accum = [], []
                        continue
                    
                    loss = self.model.compute_loss(ys, preds)
                    # NEW
                    if torch.isnan(loss) or torch.isinf(loss):
                        self.logger.warning(f"NaN/Inf loss at batch {batch_n}, fold {fold}. Skipping backward.")
                        preds_accum, y_accum = [], []
                        continue
                    self._backward_step(loss)
                    self.epoch_metrics_cumulator['loss'] += loss.item()
                    preds_accum, y_accum = [], []
                    
            n_batches = math.ceil(len(dataloader.dataset) / self.sconfig.accum_batch_size)
        else:  # bgd
            for batch_n, (x, y) in enumerate(dataloader):
                x, y = self._prepare_batch(x, y)
                self.model.optimizer.zero_grad()
                
                y_pred = self._forward(x)
                loss = self.model.compute_loss(y, y_pred)
                # NEW
                if torch.isnan(loss) or torch.isinf(loss):
                    self.logger.warning(f"NaN/Inf loss at batch {batch_n}, fold {fold}. Skipping backward.")
                    preds_accum, y_accum = [], []
                    continue
                self._backward_step(loss)
                self.epoch_metrics_cumulator['loss'] += loss.item()
                
            n_batches = len(dataloader)
        
        compute_and_update_epoch_metrics(
            metrics_history=self.metrics_history,
            metrics_storer=self.epoch_metrics_cumulator,
            split_name='train', epoch_idx=epoch_idx,
            length_dl=n_batches, fold=fold, metrics=['loss'])
        
        if self.scheduler is not None:
            self.lr_per_epoch['lr'].append(self.model.optimizer.param_groups[0]['lr'])
            self.lr_per_epoch['epoch'].append(epoch_idx)
            self.scheduler.step(epoch_idx)


    def eval(self, dataloader, split_name, epoch_idx=None, fold=None, metrics=None, update_history=False):
        self.model.eval()
        metrics = metrics or ["loss", "c_index"]
        
        if dataloader is None:
            return {"loss": None, "c_index": None}
        
        all_preds, all_y = [], []
        with torch.no_grad():
            for x, y in dataloader:
                x, y = self._prepare_batch(x, y)
                y_pred = self._forward(x)
                
                all_preds.append(y_pred.detach().cpu())
                all_y.append(y.detach().cpu())
        
        if not all_preds:
            raise ValueError(f"_eval(): dataloader for split '{split_name}' is empty.")
        
        all_preds = torch.cat(all_preds, dim=0).to(self.device)
        all_y = torch.cat(all_y, dim=0).to(self.device)
        
        loss, c_idx = None, None
        has_events = (all_y[:, 1] == 1).sum().item() > 0

        if torch.isnan(all_preds).any() or torch.isinf(all_preds).any():
            self.logger.warning(
                f"[{split_name}] NaN/Inf in predictions! "
                f"nan={torch.isnan(all_preds).sum()}, inf={torch.isinf(all_preds).sum()}"
            )
            return {"loss": None, "c_index": None}
        
        if not has_events:
            if self.logger:
                self.logger.info(f"No events in split '{split_name}', skipping metrics.")
        else:
            if "loss" in metrics:
                loss = float(self.model.compute_loss(all_y, all_preds).item())
                if update_history:
                    self.epoch_metrics_cumulator["loss"] += loss
            if "c_index" in metrics:
                c_idx = float(ConcordanceIndex()(all_preds.squeeze(), all_y[:, 1].bool(), all_y[:, 0].float()))
                if update_history:
                    self.epoch_metrics_cumulator["c_index"] = c_idx
        
        if update_history and epoch_idx is not None:
            compute_and_update_epoch_metrics(metrics_history=self.metrics_history, 
                                             metrics_storer=self.epoch_metrics_cumulator,
                                             split_name=split_name, 
                                             epoch_idx=epoch_idx, 
                                             length_dl=1, # only 1 batch, because all data evaluated at once
                                             fold=fold, 
                                             metrics=metrics)
        
        return {"loss": loss, "c_index": c_idx}


    
    def test(self, test_dl, metrics:list[str] = None):
        """
        Evaluate a trained model on an external test DataLoader and return metrics.
        Does NOT update metrics_history.
        """
        metrics = ["loss", "c_index"] if metrics is None else metrics

        res = self.eval(dataloader=test_dl, split_name="test", epoch_idx=None, fold=None, metrics=metrics, update_history=False)   # external test -> no history

        loss = res["loss"]
        c_idx = res["c_index"]

        if self.logger:
            self.logger.info(f"[External test] loss: {loss if loss is not None else 'NA'} | "
                             f"c-index: {c_idx if c_idx is not None else 'NA'}")
    
        return {"test_loss": loss, "test_c_index": c_idx}


    def save_ckpt(self, model, optimizer, epoch, filepath, logger=None):
        """Saves the full model checkpoint including epoch, model state dict, and optimizer state dict."""
        # Convert to Path object
        filepath = Path(filepath)
        # Ensure parent directory exists
        filepath.parent.mkdir(parents=True, exist_ok=True)

        # Prepare checkpoint dict
        model_config = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict()}

        # Save model
        torch.save(model_config, filepath)

        if logger:
            logger.info(f"Full model saved to {filepath}")


    def get_ckpt(self, model, optimizer, epoch):
        """Returns the full model checkpoint including epoch, model state dict, and optimizer state dict."""
        # Prepare checkpoint dict
        model_config = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict()}

        return model_config


    def extract_wsi_latents(self, dataset, model, device, split_name=""):
        """
        Extract WSI encoder embeddings + survival targets + patient id
        from a Dataset (not from a DataLoader).

        Works for:
        - MultimodalSlideDataset (dict with 'patient_id', 'wsi', 'target')
        - SlideWSIDataset (tuple (wsi, target); patient_id taken from wsi_paths_df)
        """

        model.eval()

        all_z, all_times, all_events, all_pids = [], [], [], []

        with torch.no_grad():
            for idx in range(len(dataset)):
                sample = dataset[idx]

                # ----------------- MultimodalSlideDataset case -----------------
                if isinstance(sample, dict):
                    # from your MultimodalSlideDataset.__getitem__
                    pid = sample["patient_id"]                 # == bcr_patient_barcode
                    x_wsi = sample["wsi"].to(device)          # WSI embeddings
                    y = sample["target"].to(device)           # [time, event]

                # ----------------- SlideWSIDataset case -------------------------
                else:
                    # sample is (embedding, time_event)
                    x_wsi, y = sample
                    x_wsi = x_wsi.to(device)
                    y = y.to(device)

                    # read patient id from SlideWSIDataset.wsi_paths_df
                    if hasattr(dataset, "wsi_paths_df"):
                        pid = dataset.wsi_paths_df.iloc[idx]["bcr_patient_barcode"]
                    else:
                        pid = str(idx)  # fallback if no metadata

                # ensure batch dimension
                if x_wsi.dim() == 1:
                    x_wsi = x_wsi.unsqueeze(0)

                # ----------------- Get WSI encoder latent ----------------------
                # For FusionWrapper: use base_model.encode(wsi)
                if isinstance(model, FusionWrapper):
                    z = model.base_model.encode(x_wsi)
                else:
                    z = model.encode(x_wsi)

                all_z.append(z.squeeze(0).cpu())
                all_times.append(y[0].cpu())
                all_events.append(y[1].cpu())
                all_pids.append(pid)

        Z = torch.stack(all_z).numpy()
        times = torch.stack(all_times).numpy()
        events = torch.stack(all_events).numpy()

        df = pd.DataFrame(Z)
        df["time"] = times
        df["event"] = events
        df["bcr_patient_barcode"] = all_pids
        df["split"] = split_name

        return df


    