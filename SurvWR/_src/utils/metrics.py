import pandas as pd
import torch 
import wandb

from torcheval.metrics import Metric
from torcheval.metrics import BinaryAccuracy, BinaryPrecision, BinaryRecall, BinaryF1Score, BinaryAUROC


def initialize_metrics_info(task, n_epochs, splits=['train', 'val'], n_folds=None):
    # create metrics dictionary and tensors
    if task == 'classification':
        metrics = { # metrics used during training per each epoch, then stored in self.train_metrics_all, self.val_metrics_all, self.test_metrics_all, then reset at the epoch end
            'loss': 0.0,
            'accuracy': BinaryAccuracy(),
            'precision': BinaryPrecision(),
            'recall': BinaryRecall(),
            'f1score': BinaryF1Score(),
            'auroc': BinaryAUROC()}
    
    elif task == 'survival':
        metrics = { # metrics used during training per each epoch, then stored in self.train_metrics_all, self.val_metrics_all, self.test_metrics_all, then reset at the epoch end
                'loss': 0.0,
                'c_index': 0.0} 
    else:
        raise ValueError(f'Allowed tasks: classification/survival. Got {task} instead.')

    # For each split, for each metric, you have a list containg metric values for each single epoch
    if n_folds:
        metrics_history = {f'{split}_{metric}': torch.zeros(n_folds, n_epochs) for metric in metrics for split in splits}
    else:
        metrics_history = {f'{split}_{metric}': torch.zeros(n_epochs) for metric in metrics for split in splits}

    return metrics, metrics_history




def compute_batch_metrics(metrics_dict:dict, target, pred, loss): # computes metrics for this batch
    """Compute metrics for single batch and updates the provided dictionary containing all initialized metrics """
    for met_name, metric in metrics_dict.items():
        if met_name=='loss' and isinstance(metric, (float, int)):
            metrics_dict[met_name] += loss.item()
        elif isinstance(metric, Metric):
            pred = pred.to(torch.long)
            if pred.ndim > 1 and pred.shape[1] == 1:
                pred = pred.squeeze(1)
            if target.ndim > 1 and target.shape[1] == 1:
                target = target.squeeze(1)
            metrics_dict[met_name].update(pred, target)
        else:
            print(f'Ignoring metric {met_name}')
    return metrics_dict




def compute_and_update_epoch_metrics(metrics_history, metrics_storer, split_name, epoch_idx, length_dl, metrics=[], fold=None):
    """Compute epoch metrics and log into wandb."""
    
    # if metrics:
    #     metrics_storer = {k:v for k,v in metrics_storer.items() if k in metrics}

    for met_name in (metrics if metrics else metrics_storer.keys()):
        metric = metrics_storer[met_name]

        if isinstance(metric, (float, int)) and met_name != 'c_index':
            # Average scalar metric over the epoch
            epoch_metric = metric / length_dl
            metrics_storer[met_name] = 0  # Reset for next epoch
        elif hasattr(metric, "compute") and hasattr(metric, "reset"):
            # Proper torchmetrics.Metric or similar object
            epoch_metric = metric.compute()
            metric.reset()
        else:
            #print(f"[WARN] Ignoring metric '{met_name}': unsupported type {type(metric)}")
            epoch_metric = metric
            metrics_storer[met_name] = 0
        
        # if fold is not None:
        #     current_value = metrics_history[f'{split_name}_{met_name}'][fold, epoch_idx].item()
        #     if current_value == 0 and epoch_metric != 0:    # Only update if current value is 0 (empty slot) and new metric is non-zero (valid)
        #         metrics_history[f'{split_name}_{met_name}'][fold, epoch_idx] = epoch_metric
        # else:
        #     current_value = metrics_history[f'{split_name}_{met_name}'][epoch_idx].item()
        #     if current_value == 0 and epoch_metric != 0:
        #         metrics_history[f'{split_name}_{met_name}'][epoch_idx] = epoch_metric
        if fold is not None:
            metrics_history[f'{split_name}_{met_name}'][fold, epoch_idx] = epoch_metric
        else:
            metrics_history[f'{split_name}_{met_name}'][epoch_idx] = epoch_metric



# def _extract_fold_epoch_metrics(metrics_history, epoch_idx, fold=None):
#     if fold is not None:
#         # Create the epoch metrics dictionary
#         epoch_metrics_dict = {
#             metric.replace('_', '/'): metrics_history[metric][fold, epoch_idx]
#             for metric in list(metrics_history.keys())
#         }
#     else:
#         epoch_metrics_dict = {
#         metric.replace('_', '/'): metrics_history[metric][epoch_idx]
#         for metric in list(metrics_history.keys())
#     }

#     # Convert all values to float (in case they're tensors)
#     converted_metrics_dict = {
#         key: value.numpy(force=True) if isinstance(value, torch.Tensor) else float(value)
#         for key, value in epoch_metrics_dict.items()
#     }

#     return converted_metrics_dict



# def get_wandb_log_dict(metric_history, epoch, fold=None):
#     if fold is not None:
#         metrics_log_dict = {'fold': fold,
#                             'epoch': epoch+1}
#     else:
#          metrics_log_dict = {'epoch': epoch+1}
#     # Get metrics dict only for current epoch to load in wandb
#     epoch_metrics_dict = _extract_fold_epoch_metrics(metric_history, epoch_idx=epoch, fold=fold)
#     metrics_log_dict.update(epoch_metrics_dict)
#     return metrics_log_dict
#     # Log epoch metrics to wandb
#     # self.run.log(metrics_log_dict)



def log_fold_epoch_metrics_to_wandb(metrics_history):
    """
    Logs line plots and raw tables to wandb for each metric.

    Works for:
      - CV:   values_tensor shape (n_folds, n_epochs)
      - TT:   values_tensor shape (n_epochs,)  -> treated as single fold_0
    """
    for metric_name, values_tensor in metrics_history.items():
        # Move to CPU / numpy if needed
        if hasattr(values_tensor, "detach"):
            values_tensor = values_tensor.detach().cpu()

        # Handle 1D (train-test) vs 2D (CV)
        if values_tensor.ndim == 1:
            # Train-test: single “fold_0”
            n_folds, n_epochs = 1, values_tensor.shape[0]
            values_tensor = values_tensor.unsqueeze(0)  # shape -> (1, n_epochs)
        elif values_tensor.ndim == 2:
            n_folds, n_epochs = values_tensor.shape
        else:
            raise ValueError(
                f"Expected 1D or 2D tensor for metric '{metric_name}', got shape {values_tensor.shape}"
            )

        data = []
        for fold in range(n_folds):
            for epoch in range(n_epochs):
                value = values_tensor[fold, epoch].item()
                if value != 0:
                    data.append([epoch + 1, value, f"fold_{fold}"])

        if not data:
            continue

        table = wandb.Table(data=data, columns=["epoch", "value", "fold"])

        wandb.log({f"{metric_name}_table": table})
        wandb.log({
            f"{metric_name}_plot": wandb.plot.line(
                table, x="epoch", y="value", stroke="fold", title=f"{metric_name}"
            )
        })




# def log_fold_epoch_metrics_to_wandb(metrics_history):
#     """
#     Logs line plots and raw tables to wandb for each metric.
    
#     Each plot shows metric values per epoch for each fold.
#     """
#     for metric_name, values_tensor in metrics_history.items():
#         n_folds, n_epochs = values_tensor.shape
#         data = []

#         for fold in range(n_folds):
#             for epoch in range(n_epochs):
#                 if values_tensor[fold, epoch].item() != 0:
#                     data.append([epoch, values_tensor[fold, epoch].item(), f"fold_{fold}"])

#         table = wandb.Table(data=data, columns=["epoch", "value", "fold"])

#         # Log the table (raw)
#         wandb.log({f"{metric_name}_table": table})

#         # Log the line plot (per fold)
#         wandb.log({
#             f"{metric_name}_plot": wandb.plot.line(
#                 table, x="epoch", y="value", stroke="fold", title=f"{metric_name}"
#             )
#         })
