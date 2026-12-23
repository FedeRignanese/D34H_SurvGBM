import math
import os
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

#from _src.models.amil import AttentionMIL, MILEncoder
from models.amil import AttentionMIL, MILEncoder


class DeepHazardPT(nn.Module):
    def __init__(self, 
                 mil_encoder:nn.Module,
                 enc_input_dim:int, 
                 pred_input_dim:int, 
                 layer_sizes:int, 
                 wsi_proj_dim:int=128, 
                 lr:float=0.001, 
                 l1:float=0, 
                 l2:float=0, 
                 optimizer:str='adam', 
                 activation:str='selu', 
                 layer_norm:bool=True, 
                 dropout:float=0.1, 
                 weights_init:str=None, 
                 load_from=None,
                 logger=None):
        """
        Initializes the DeepCox model, a deep neural network for survival analysis.

        Parameters:
        - enc_input_dim (int): Input dimension to the encoder (e.g., AMIL).
        - pred_input_dim (int): Input dimension to the final predictor MLP. If None, defaults to enc_input_dim.
        - layer_sizes (list): List defining the sizes of hidden layers.
        - l1 (float): L1 regularization coefficient.
        - l2 (float): L2 regularization coefficient.
        - optimizer (str): Optimization algorithm ('adam' or 'rmsprop').
        - activation (str): Activation function to use in hidden layers.
        - load_from (str): Path to a saved model file (optional).
        - mil_encoder: none or mil module to use as encoder before DeepHazardPT predictor MLP
        """
        super(DeepHazardPT, self).__init__()
        
        if load_from:
            self.load(load_from)  # Load a pre-trained model if a file path is provided
        else:
            self.mil_encoder = mil_encoder
            # Input params
            self.wsi_proj_dim = wsi_proj_dim
            self.enc_input_dim = enc_input_dim
            self.pred_input_dim = pred_input_dim if pred_input_dim is not None else enc_input_dim
            self.layer_sizes = layer_sizes
            # Architecture params
            self.layer_norm = nn.LayerNorm(self.wsi_proj_dim) if (layer_norm and activation != 'selu') else None # layer norm for wsi projection
            self.activation = activation
            self.dropout = dropout
            self.weights_init = weights_init
            self.lr = float(lr)            
            # Projection layer
            self.wsi_proj = nn.Linear(self.enc_input_dim, self.wsi_proj_dim)
            # DeepHazardPT model
            self._build_predictor()  # set self.predictor 
            self.logger = logger
            
            # weights init
            if self.weights_init is not None:
                self.predictor.apply(lambda m: self.init_weights(m, method=self.weights_init))
                if self.mil_encoder is not None:
                    self.mil_encoder.apply(lambda m: self.init_weights(m, method=self.weights_init))
                self.init_weights(self.wsi_proj, method=self.weights_init)

            params = list(self.parameters())
            
            self.optimizer = self._get_optimizer(optimizer, params, lr=self.lr)
            self.l1 = float(l1)
            self.l2 = float(l2)
    
    def _build_predictor(self):
        """
        Builds the neural network architecture based on the provided layer sizes.
        """
        layers = []
        in_dim = self.pred_input_dim

        for size in self.layer_sizes:
            layers.append(nn.Linear(in_dim, size))  # FC layer
            layers.append(self._get_activation())   # activation function
            layers.append(nn.Dropout(self.dropout))
            in_dim = size
        # Output layer with a single neuron for risk prediction
        layers.append(nn.Linear(in_dim, 1))  
        
        self.predictor = nn.Sequential(*layers)  # Combine layers into a sequential model

    def encode(self, x):
        # 1. Run MIL encoder if present
        if self.mil_encoder is not None:
            if isinstance(self.mil_encoder, AttentionMIL):
                x = self.mil_encoder(x)
            elif isinstance(self.mil_encoder, MILEncoder):
                wsi_res_dict, wsi_log_dict = self.mil_encoder(x, 
                                                            loss_fn=None, 
                                                            label=None, 
                                                            attn_mask=None, 
                                                            return_attn=True, 
                                                            return_slide_feats=True)
                x = wsi_log_dict['slide_feats']
            else:
                raise ValueError(f"Unsupported mil_encoder: {self.mil_encoder}")
        
         # Check pesi
        if torch.isnan(self.wsi_proj.weight).any() or torch.isinf(self.wsi_proj.weight).any():
            self.logger.warning(f"NaN/Inf nei PESI di wsi_proj!")
        
        # Check input prima della proiezione
        # self.logger.warning(
        #     f"Input wsi_proj: min={x.min():.4f}, max={x.max():.4f}, "
        #     f"nan={torch.isnan(x).sum()}, inf={torch.isinf(x).sum()}"
        # )
        
        
        # 2. Project to wsi_proj_dim
        x = self.wsi_proj(x)

        if torch.isnan(x).any() or torch.isinf(x).any():
            self.logger.warning(f"NaN/Inf AFTER wsi_proj, BEFORE LayerNorm | "
                            f"input stats: min={x.min():.2f} max={x.max():.2f}")
            
        # 3. Apply layer norm if enabled
        if self.layer_norm is not None:
            x = self.layer_norm(x)

        return x


        

    def predict(self, x):
        # x is expected to be a fused embedding (or direct input if unimodal)
        return self.predictor(x)

    def forward(self, x, mode='predict'):
        """Two modes:
         - mode='encode': run AMIL/encoder only and return embeddings
         - mode='predict': treat `x` as either already-fused embedding (tensor) OR as raw input"""
        if mode == 'encode':
            return self.encode(x)
        return self.predict(x)
    
    def forward(self, x):
        """Two modes:
         - mode='encode': run AMIL/encoder only and return embeddings
         - mode='predict': treat `x` as either already-fused embedding (tensor) OR as raw input"""
        x = self.encode(x)
        return self.predict(x)



    def __lecun_init(self, module):
        """
        Applies LeCun normal initialization to weights of Linear or Conv layers.
        Typically used with SELU activation.
        """
        if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
            fan_in = module.weight.data.size(1) if isinstance(module, nn.Linear) else nn.init._calculate_correct_fan(module.weight, 'fan_in')
            std = math.sqrt(1. / fan_in)
            nn.init.normal_(module.weight, mean=0.0, std=std)
            # if module.bias is not None:
            #     nn.init.zeros_(module.bias)

    def init_weights(self, m, method="xavier_uniform"):
        if isinstance(m, nn.Linear):
            if method == "xavier_uniform":
                torch.nn.init.xavier_uniform_(m.weight)
            elif method == "xavier_normal":
                torch.nn.init.xavier_normal_(m.weight)
            elif method == "kaiming_uniform":
                torch.nn.init.kaiming_uniform_(m.weight, nonlinearity="leaky_relu")
            elif method == "kaiming_normal":
                torch.nn.init.kaiming_normal_(m.weight, nonlinearity="leaky_relu")
            elif method == "orthogonal":
                torch.nn.init.orthogonal_(m.weight)
            elif method == "uniform":
                torch.nn.init.uniform_(m.weight, -0.1, 0.1)
            elif method == "normal":
                torch.nn.init.normal_(m.weight, mean=0.0, std=0.02)
            elif method == "lecun":
                self.__lecun_init(m)
            else:
                raise ValueError(f"Unknown initialization method: {method}")
            if m.bias is not None:
                m.bias.data.fill_(0.01)

    

    
    

    def _get_activation(self):
        """
        Returns the activation function corresponding to the user's choice.
        """
        if self.activation == 'selu':
            return nn.SELU()
        elif self.activation == 'relu':
            return nn.ReLU()
        elif self.activation == 'tanh':
            return nn.Tanh()
        elif self.activation == 'silu':
            return nn.SiLU()
        elif self.activation == 'gelu':
            return nn.GELU()

        else:
            return nn.Identity()  # No activation function if none is specified

    # def _get_optimizer(self, optimizer_name:str, model_parameters, lr: float = 0.001, **kwargs):
    #     """
    #     Returns the optimizer based on the specified optimizer name.

    #     Parameters:
    #     - optimizer_name (str): The name of the optimizer to return.
    #                             Supported values: 'sgd', 'adam', 'rmsprop', 'adagrad', etc.
    #     - model_parameters (iterable): The parameters of the model that the optimizer will optimize.
    #     - lr (float, optional): The learning rate. Default is 0.001.
    #     - **kwargs: Additional keyword arguments to pass to the optimizer (e.g., momentum, weight_decay).
        
    #     Returns:
    #     - torch.optim.Optimizer: The corresponding PyTorch optimizer.
    #     """
    #     # Dictionary mapping optimizer names to PyTorch optimizers
    #     optimizer_dict = {
    #         'sgd': optim.SGD(model_parameters, lr=lr,  weight_decay=1e-4, **kwargs),  # Stochastic Gradient Descent
    #         'adam': optim.Adam(model_parameters, lr=lr, **kwargs),  # Adam Optimizer
    #         'rmsprop': optim.RMSprop(model_parameters, lr=lr, **kwargs),  # RMSprop Optimizer
    #         'adagrad': optim.Adagrad(model_parameters, lr=lr, **kwargs),  # Adagrad Optimizer
    #         'adamw': optim.AdamW(model_parameters, lr=lr, weight_decay=1e-4, **kwargs),  # AdamW Optimizer
    #         'sgdw': optim.SGD(model_parameters, lr=lr, weight_decay=1e-4, momentum=0.9, **kwargs),  # SGD with Weight Decay
    #         # You can add more optimizers here as needed.
    #     }

    #     # Check if the given optimizer name is valid
    #     if optimizer_name.lower() not in optimizer_dict:
    #         raise ValueError(f"Optimizer name '{optimizer_name}' not supported. Available options: {', '.join(optimizer_dict.keys())}")

    #     # Return the optimizer corresponding to the specified name
    #     return optimizer_dict.get(optimizer_name.lower())
   
    def _get_optimizer(self, optimizer_name, model_parameters, lr=0.001, **kwargs):
        name = optimizer_name.lower()
        if name == 'sgd':
            return optim.SGD(model_parameters, lr=lr, weight_decay=1e-4, **kwargs)
        elif name == 'adam':
            return optim.Adam(model_parameters, lr=lr, **kwargs)
        elif name == 'adamw':
            return optim.AdamW(model_parameters, lr=lr, weight_decay=1e-4, **kwargs)
        elif name == 'rmsprop':
            return optim.RMSprop(model_parameters, lr=lr, **kwargs)
        elif name == 'adagrad':
            return optim.Adagrad(model_parameters, lr=lr, **kwargs)
        elif name == 'sgdw':
            return optim.SGD(model_parameters, lr=lr, weight_decay=1e-4, momentum=0.9, **kwargs)
        else:
            raise ValueError(f"Optimizer '{optimizer_name}' not supported.")


    def predict_proba(self, lt, ht, samples):
        """
        Predicts probability categories based on thresholds.

        Parameters:
        - lt (float): Lower threshold.
        - ht (float): Higher threshold.
        - samples (Tensor): Input data.

        Returns:
        - np.array: Probabilities assigned to three categories: [low, medium, high].
        """
        samples = self.forward(samples).detach().cpu().numpy()
        proba_output = []
        for value in samples:
            if value < lt:
                proba_output.append([1, 0, 0])  # Low-risk category
            elif value > ht:
                proba_output.append([0, 0, 1])  # High-risk category
            else:
                proba_output.append([0, 1, 0])  # Medium-risk category
        
        return np.array(proba_output)
    
    def compute_loss(self, y_true, y_pred):
        """
        old name: coxph_neg_log_part_like_l1_l2
        Computes the Cox partial likelihood loss with L1 and L2 regularization.

        y_true: must be torch tensor with 1st column: survival_time and 2nd columm: event_idicator

        """
        event_indicator = y_true[:, 1] == 1  # Identify samples where an event (death) occurred
        number_of_events = event_indicator.sum()

        if number_of_events == 0:
            return torch.tensor(0.0, requires_grad=True).to(y_pred.device)  # Return 0 if no events exist
        
        # Create a risk set mask where time_j < time_i
        mask = y_true[event_indicator, 0].view(-1, 1) < y_true[:, 0].view(1, -1)
        # Compute exponentiated predictions
        y_pred_exp = torch.exp(y_pred[:, 0])
        # Expand to (num_events, N) to compute sum over risk set for each event
        y_pred_matrix = y_pred_exp.expand(number_of_events.item(), -1)
        # Apply the risk set mask
        # For each patient with event (rows) true, if event occurred earlier than patient in the column index (all patients)
        # keep the expanentiated prediction, else 0 
        exp_val = torch.sum(torch.where(mask, y_pred_matrix, torch.zeros_like(y_pred_matrix)), dim=1)       # sum of patients died before 
        # Avoid issues with log(0) by ensuring valid values
        valid_mask = (exp_val > 0) & (~torch.isnan(exp_val)) & (~torch.isinf(exp_val))
        
        if valid_mask.sum().item() == 0:
            return torch.tensor(0.0, requires_grad=True, device=y_pred.device)
        
        # Compute negative log-likelihood loss for valid events
        loss = -torch.sum(y_pred[event_indicator][valid_mask] - torch.log(exp_val[valid_mask] + 1e-8))
        
        # Add L1 regularization
        l1_loss = self.l1 * sum(p.abs().sum() for p in self.parameters() if p.requires_grad)
        loss += l1_loss
        # Add L2 regularization
        l2_loss = self.l2 * sum((p ** 2).sum() for p in self.parameters() if p.requires_grad)
        loss += l2_loss
    
        return loss


    def set_trainable_layers(self, num_layers_to_retrain: int):
        """
        Freeze all parameters except the last `num_layers_to_retrain` layers
        of the predictor MLP.
        """
        if not isinstance(self.predictor, nn.Sequential):
            raise ValueError("set_trainable_layers currently assumes predictor is nn.Sequential.")

        # First freeze everything
        for p in self.parameters():
            p.requires_grad = False

        # Collect all linear layers in predictor
        linear_layers = [m for m in self.predictor if isinstance(m, nn.Linear)]
        if num_layers_to_retrain > len(linear_layers):
            raise ValueError(
                f"num_layers_to_retrain={num_layers_to_retrain} > number of linear layers={len(linear_layers)}"
            )

        # Unfreeze last k linear layers
        for layer in linear_layers[-num_layers_to_retrain:]:
            for p in layer.parameters():
                p.requires_grad = True

        return self

    

    def get_params_summary(self, save=False, save_dir="experiments", model_name=None):
        """
        Optionally save the model architecture and trainable parameters summary to a file.
        Always returns the total number of trainable parameters.

        Args:
            save (bool): Whether to save the summary to a file.
            save_dir (str): Directory where the summary will be saved.
            model_name (str or None): Custom name for the saved file. Defaults to class name.

        Returns:
            int: Total number of trainable parameters.
        """
        total_params = 0
        lines = []

        if model_name is None:
            model_name = self.__class__.__name__

        lines.append(f"MODEL SUMMARY: {model_name}")
        lines.append("=" * 80 + "\n")
        lines.append(str(self) + "\n")
        lines.append("=" * 80)
        lines.append(f"{'Layer':50s} | {'Trainable Params':>15s}")
        lines.append("-" * 70)

        for name, param in self.named_parameters():
            if param.requires_grad:
                n = param.numel()
                total_params += n
                lines.append(f"{name:50s} | {n:15,d}")

        lines.append("-" * 70)
        lines.append(f"{'Total Trainable Parameters:':50s} | {total_params:15,d}")

        if save:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            file_path = save_dir / f"{model_name}_params_summary.txt"
            with open(file_path, "w") as f:
                f.write("\n".join(lines))
            print(f"[✓] Saved model summary to {file_path}")
        else:
            print("\n".join(lines))

        return total_params


    # def save(self, file_path=None, file_name="modello.pkl"):
    #     """
    #     Saves the model's architecture and weights to a file.

    #     Parameters:
    #     - file_path (str): Path to save the model.
    #     - file_name (str): Name of the saved file.
    #     """
    #     if not file_path:
    #         file_path = os.path.join(os.getcwd(), file_name)  # Default save location

    #     obj = {
    #         "input_dim": self.input_dim,
    #         "layer_sizes": self.layer_sizes,
    #         "l1": self.l1,
    #         "l2": self.l2,
    #         "activation": self.activation,
    #         "weights": self.state_dict()  # Store model parameters
    #     }

    #     with open(file_path, "wb") as f:
    #         dill.dump(obj, f)  # Serialize and save the model

    # def load(self, file_path=None, file_name="modello.pkl"):
    #     """
    #     Loads a saved model from a file.

    #     Parameters:
    #     - file_path (str): Path to the saved model file.
    #     - file_name (str): Name of the saved file.
    #     """
    #     if not file_path:
    #         file_path = os.path.join(os.getcwd(), file_name)  # Default load location

    #     with open(file_path, "rb") as f:
    #         obj = dill.load(f)  # Load serialized object
    #         self.input_dim = obj["input_dim"]
    #         self.layer_sizes = obj["layer_sizes"]
    #         self.l1 = obj["l1"]
    #         self.l2 = obj["l2"]
    #         self.activation = obj["activation"]
    #         self._build_model()
    #         self.load_state_dict(obj["weights"])  # Load saved weights
    
    
