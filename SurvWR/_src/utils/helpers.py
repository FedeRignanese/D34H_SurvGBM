import os
import logging
import random
import numpy as np
import string
import yaml

import torch
import torch.nn as nn
from torch import optim


# def remove_trailing_zeros(lst):
#     i = len(lst)
#     while i > 0 and lst[i - 1] == 0:
#         i -= 1
#     return lst[:i]

def remove_trailing_zeros(seq, eps=1e-12):
    """
    Removes trailing values that are (close to) zero.
    Keeps legitimate early zeros if they exist, but strips padding.
    """
    i = len(seq)
    while i > 0 and abs(seq[i - 1]) < eps:
        i -= 1
    return seq[:i]


def generate_experiment_name(length=8):
    """
    Generate a random experiment name consisting of lowercase letters and digits.
    
    Parameters:
        length (int): Desired length of the experiment name.
        
    Returns:
        str: A random experiment name.
    """
    if length <= 0:
        raise ValueError("Length must be a positive integer.")
    
    chars = string.ascii_lowercase + string.digits
    name = ''.join(random.choices(chars, k=length))
    return name



def compute_grid_combinations(sweep_config):
    """
    Takes in a W&B sweep config as a dictionary or YAML string and computes the total number of combinations
    for a grid search.

    :param sweep_config: dict or YAML string representing the sweep configuration
    :return: int, total number of grid combinations
    """
    params = sweep_config.get("parameters", {})
    total_combinations = 1
    detail = {}

    for param_name, param_values in params.items():
        values = param_values.get("values", [])
        count = len(values)
        if count == 0:
            continue
        detail[param_name] = count
        total_combinations *= count

    return total_combinations, detail



def format_sweep_config(params):
    formatted_params = {}
    for key, value in params.items():
        # Extract the 'values' key and assign it directly
        formatted_params[key] = value['values'][0]
    return formatted_params

def build_wandb_sweep_config(params):
    sweep_config = {
        'method': 'grid',
        'metric': {
            'name': params['early_stop_metric'][0],
            'goal': params['early_stop_metric'][1]
        },
        'parameters': {}
    }

    for k, v in params.items():
        if isinstance(v, list) and k != 'hidden_layers_units':  # treat as multiple options
            sweep_config['parameters'][k] = {'values': v}
        else:
            sweep_config['parameters'][k] = {'values': [v]}  # treat as constant

    return sweep_config

def reset_wandb_env():
    # https://github.com/wandb/wandb/issues/5119
    exclude = {
        "WANDB_PROJECT",
        "WANDB_ENTITY",
        "WANDB_API_KEY",
    }
    for key in os.environ.keys():
        if key.startswith("WANDB_") and key not in exclude:
            del os.environ[key]



def get_logger(filepath:str='experiment_log.txt'):
    logger = logging.getLogger('pipeline_logger')
    logger.setLevel(logging.DEBUG)
    # Console handler for info and error logging
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s  |  ')
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    # File handler for detailed logs
    file_handler = logging.FileHandler(filepath)
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger

# def get_logger(run_id: str, log_dir: str = "logs"):
#     logger = logging.getLogger('pipeline_logger')
#     logger.setLevel(logging.DEBUG)

#     # Clear old file handlers (keep console if already added)
#     logger.handlers = [h for h in logger.handlers if not isinstance(h, logging.FileHandler)]

#     formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s  |  ')

#     # Add or keep console handler
#     if not any(isinstance(h, logging.StreamHandler) for h in logger.handlers):
#         console_handler = logging.StreamHandler()
#         console_handler.setLevel(logging.INFO)
#         console_handler.setFormatter(formatter)
#         logger.addHandler(console_handler)

#     # Add new file handler per run
#     log_path = os.path.join(log_dir, run_id, "run.log")
#     os.makedirs(os.path.dirname(log_path), exist_ok=True)
#     file_handler = logging.FileHandler(log_path)
#     file_handler.setLevel(logging.DEBUG)
#     file_handler.setFormatter(formatter)
#     logger.addHandler(file_handler)

#     return logger


def set_seed(seed:int=0):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.cuda.manual_seed(seed)
    # Certain operations in Cudnn are not deterministic, and this line will force them to behave!
    torch.backends.cudnn.deterministic = True
    # Disable the inbuilt cudnn auto-tuner that finds the best algorithm to use for your hardware.
    torch.backends.cudnn.benchmark = False




def flatten_dict(nested_dict, parent_key='', sep='/'):
    items = []
    for k, v in nested_dict.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)




def universal_collate_old(batch):
    """
    Works both for:
      - Unimodal: each sample is (data_tensor, target_tensor)
      - Multimodal: each sample is a dict with keys
          'patient_id','slide_id','target', plus modality tensors
    Returns:
      x, y
      - x: tensor (unimodal) or dict of tensors (multimodal)
      - y: tensor of shape (batch,2)
    """
    first = batch[0]
    # ——— Unimodal case ———
    if isinstance(first, (list, tuple)) and len(first) == 2 and torch.is_tensor(first[0]):
        data, target = zip(*batch)
        data   = torch.stack(data,   dim=0)  # (B, feat_dim)
        target = torch.stack(target, dim=0)  # (B, 2)
        return data, target

    # ——— Multimodal case ———
    # Collect every key across samples
    # We expect every sample to have at least 'target'
    # and possibly other keys: 'wsi','mrna','clinical','patient_id','slide_id',...
    all_keys = set().union(*(sample.keys() for sample in batch))
    # target is special
    assert 'target' in all_keys, "Multimodal samples must have 'target'"

    # Build x (the inputs) and y (the targets)
    x = {}
    # first, extract target separately
    y_list = [sample['target'] for sample in batch]
    y = torch.stack(y_list, dim=0)

    # for every other key, stack if tensor, or keep list otherwise
    for key in all_keys - {'target'}:
        vals = [sample[key] for sample in batch]
        if torch.is_tensor(vals[0]):
            x[key] = torch.stack(vals, dim=0)
        else:
            # e.g. patient_id or slide_id lists
            x[key] = vals

    return x, y

def universal_collate(batch):
    first = batch[0]
    # unimodal case stays the same …
    if isinstance(first, (list, tuple)) and torch.is_tensor(first[0]):
        data, target = zip(*batch)
        return torch.stack(data,0), torch.stack(target,0)

    # multimodal: collect only modalities + target
    y = torch.stack([sample['target'] for sample in batch], dim=0)

    # pick only tensor-valued keys other than 'target'
    modality_keys = [k for k in first.keys() if k != 'target' and torch.is_tensor(first[k])]

    x = {
        k: torch.stack([sample[k] for sample in batch], dim=0)
        for k in modality_keys
    }

    return x, y




def my_collate_survival(batch):
    data, target = zip(*batch)
    # Convert data (input features) to tensor
    data = torch.stack(data, dim=0)
    # Separate and format time and event
    times, events = zip(*target)
    times = torch.tensor(times, dtype=torch.float32).view(-1, 1)
    events = torch.tensor(events, dtype=torch.float32).view(-1, 1)
    # Concatenate into a [batch_size, 2] tensor: [time, event]
    target = torch.cat([times, events], dim=1)

    return [data, target]




def compute_class_loss(loss_name: str, y_true, y_pred, reduction: str = 'mean') -> nn.Module:
    """
    Computes the classification loss based on the specified loss function.

    Args:
    - loss_name (str): Name of the loss function ('BCE' for Binary Cross-Entropy, 'CE' for Cross Entropy).
    - y_true (tensor): True labels.
    - y_pred (tensor): Predicted scores/logits.
    - reduction (str, optional): Specifies the reduction to apply to the loss. Default is 'mean'.

    Returns:
    - tensor: Calculated classification loss based on the specified loss function.
    
    Raises:
    - NotImplementedError: If the provided loss function is not supported.
    """
    loss_name = loss_name.lower()
    # Dictionary mapping loss names to PyTorch loss functions
    loss_dict = {
        'bce': nn.BCELoss,  # Binary Cross-Entropy Loss
        'mse': nn.MSELoss,  # Mean Squared Error Loss
        'ce': nn.CrossEntropyLoss,  # Cross-Entropy Loss
        'mae': nn.L1Loss,  # Mean Absolute Error Loss (L1 Loss)
        'huber': nn.SmoothL1Loss,  # Huber Loss
        'nll': nn.NLLLoss,  # Negative Log-Likelihood Loss
        # Add more loss functions here if needed.
    }

    # Check if the given loss name is valid
    if loss_name not in loss_dict:
        raise NotImplementedError(f"Loss name '{loss_name}' not supported. Available options: {', '.join(loss_dict.keys())}")
    else:
        # Return the loss function corresponding to the specified name
        loss = loss_dict[loss_name](reduction=reduction)(y_true, y_pred)
        return loss


def get_loss(loss_name: str):
    """
    Returns the loss function based on the specified loss name.

    Parameters:
    - loss_name (str): The name of the loss function to return.
                        Supported values: 'bce', 'mse', 'ce', 'mae', 'huber', 'nll', etc.
    - reduction (str): Specifies the reduction to apply to the output: 'none', 'mean', or 'sum'.
                        Default is 'mean'.
    
    Returns:
    - torch.nn.Module: The corresponding PyTorch loss function.
    """
    loss_name = loss_name.lower()
    # Dictionary mapping loss names to PyTorch loss functions
    loss_dict = {
        'bce': nn.BCELoss(),  # Binary Cross-Entropy Loss
        'mse': nn.MSELoss(),  # Mean Squared Error Loss
        'ce': nn.CrossEntropyLoss(),  # Cross-Entropy Loss
        'mae': nn.L1Loss(),  # Mean Absolute Error Loss (L1 Loss)
        'huber': nn.SmoothL1Loss(),  # Huber Loss
        'nll': nn.NLLLoss(),  # Negative Log-Likelihood Loss
        'surv': surv_loss(),  # Survival Loss (Cox partial likelihood loss)
        # Add more loss functions here if needed.
    }

    # Check if the given loss name is valid
    if loss_name not in loss_dict:
        raise ValueError(f"Loss name '{loss_name}' not supported. Available options: {', '.join(loss_dict.keys())}")

    # Return the loss function corresponding to the specified name
    return loss_dict[loss_name]


def get_optimizer(optimizer_name:str, model_parameters, lr: float = 0.001, **kwargs):
    """
    Returns the optimizer based on the specified optimizer name.

    Parameters:
    - optimizer_name (str): The name of the optimizer to return.
                            Supported values: 'sgd', 'adam', 'rmsprop', 'adagrad', etc.
    - model_parameters (iterable): The parameters of the model that the optimizer will optimize.
    - lr (float, optional): The learning rate. Default is 0.001.
    - **kwargs: Additional keyword arguments to pass to the optimizer (e.g., momentum, weight_decay).
    
    Returns:
    - torch.optim.Optimizer: The corresponding PyTorch optimizer.
    """
    # Dictionary mapping optimizer names to PyTorch optimizers
    optimizer_dict = {
        'sgd': optim.SGD(model_parameters, lr=lr, **kwargs),  # Stochastic Gradient Descent
        'adam': optim.Adam(model_parameters, lr=lr, **kwargs),  # Adam Optimizer
        'rmsprop': optim.RMSprop(model_parameters, lr=lr, **kwargs),  # RMSprop Optimizer
        'adagrad': optim.Adagrad(model_parameters, lr=lr, **kwargs),  # Adagrad Optimizer
        'adamw': optim.AdamW(model_parameters, lr=lr, **kwargs),  # AdamW Optimizer
        'sgdw': optim.SGD(model_parameters, lr=lr, weight_decay=1e-4, **kwargs),  # SGD with Weight Decay
        # You can add more optimizers here as needed.
    }

    # Check if the given optimizer name is valid
    if optimizer_name.lower() not in optimizer_dict:
        raise ValueError(f"Optimizer name '{optimizer_name}' not supported. Available options: {', '.join(optimizer_dict.keys())}")

    # Return the optimizer corresponding to the specified name
    return optimizer_dict.get(optimizer_name.lower())


def save_checkpoint(model, optimizer, epoch, filepath):
    # Use os.path to handle paths
    filepath = os.path.join(filepath)
    # Create the directory if it doesn't exist
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    model_config = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict()
    }
    # Save the model checkpoint
    torch.save(model_config, filepath)
    print(f"Full model saved to {filepath}")


    
def load_checkpoint(model, optimizer, filepath, filename="survnet.pth"):
    log.info(f"{datetime.datetime.now().strftime('%Y-%m-%d_%H.%M.%S')}: loading checkpoint from file: {filepath}")

    checkpoint = torch.load(filepath)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch_start = checkpoint['epoch']

    log.info(f"{datetime.datetime.now().strftime('%Y-%m-%d_%H.%M.%S')}: checkpoint loaded, resuming from epoch: {epoch_start}")

    return epoch_start