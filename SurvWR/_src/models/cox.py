import torch.nn as nn
import torch.optim as optim
import torch
from pathlib import Path

class LinearCoxProbe(nn.Module):
    """Simple linear probe for survival prediction with Cox loss."""
    
    def __init__(self, input_dim, patch_emb=True, use_bias=False, optimizer='adam', lr=0.001, l2=0.0):
        super().__init__()
        self.input_dim = input_dim
        self.fc = nn.Linear(input_dim, 1, bias=use_bias)
        self.lr = lr
        self.l2 = l2
        self.patch_emb = patch_emb
        self.mil_encoder = None  # Required attribute for compatibility
        
        # Initialize optimizer
        params = list(self.parameters())
        self.optimizer = self._get_optimizer(optimizer, params, lr=self.lr)
    
    def encode(self, x):
        """Aggregates patches if needed. Returns [batch, dim]."""
        if not self.patch_emb:
            if x.dim() == 1:
                x = x.unsqueeze(0)
            return x
        
        if x.dim() == 2:
            # [n_patches, dim] -> [1, dim]
            x = x.mean(dim=0, keepdim=True)
        elif x.dim() == 3:
            # [batch, n_patches, dim] -> [batch, dim]
            x = x.mean(dim=1)
        
        return x
    
    def predict(self, x_enc):
        """Apply linear layer. x_enc is already fused if multimodal."""
        return self.fc(x_enc)
    
    def forward(self, x):
        """Full pass. Only used when NOT wrapped in FusionWrapper."""
        x_enc = self.encode(x)
        return self.predict(x_enc)
    
    def compute_loss(self, y_true, y_pred):
        """Cox partial likelihood loss with L2 regularization."""
        event_indicator = y_true[:, 1] == 1
        number_of_events = event_indicator.sum()

        if number_of_events == 0:
            return torch.tensor(0.0, requires_grad=True).to(y_pred.device)
        
        mask = y_true[event_indicator, 0].view(-1, 1) < y_true[:, 0].view(1, -1)
        y_pred_exp = torch.exp(y_pred[:, 0])
        y_pred_matrix = y_pred_exp.expand(number_of_events.item(), -1)
        exp_val = torch.sum(
            torch.where(mask, y_pred_matrix, torch.zeros_like(y_pred_matrix)), 
            dim=1
        )
        
        valid_mask = (exp_val > 0) & (~torch.isnan(exp_val)) & (~torch.isinf(exp_val))
        
        if valid_mask.sum().item() == 0:
            return torch.tensor(0.0, requires_grad=True, device=y_pred.device)
        
        loss = -torch.sum(
            y_pred[event_indicator][valid_mask] - torch.log(exp_val[valid_mask] + 1e-8)
        )
        
        if self.l2 > 0:
            l2_loss = self.l2 * sum((p ** 2).sum() for p in self.parameters() if p.requires_grad)
            loss += l2_loss
        
        return loss
    
    def get_params_summary(self, save=False, save_dir=None):
        """Get trainable parameters count."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        lines = [
            f"MODEL SUMMARY: {self.__class__.__name__}",
            "=" * 80,
            f"Patch embeddings: {self.patch_emb}",
            f"Linear layer: {self.fc.in_features} -> {self.fc.out_features}",
            f"Use bias: {self.fc.bias is not None}",
            f"Total parameters: {total_params:,}",
            f"Trainable parameters: {trainable_params:,}",
            "=" * 80
        ]
        
        if save and save_dir:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            save_path = save_dir / f"{self.__class__.__name__}_params_summary.txt"
            with open(save_path, 'w') as f:
                f.write('\n'.join(lines))
            print(f"[✓] Saved model summary to {save_path}")
        else:
            print('\n'.join(lines))
        
        return trainable_params
    
    def _get_optimizer(self, optimizer_name, model_parameters, lr=0.001, **kwargs):
        optimizer_dict = {
            'sgd': optim.SGD(model_parameters, lr=lr, weight_decay=1e-4, **kwargs),
            'adam': optim.Adam(model_parameters, lr=lr, **kwargs),
            'rmsprop': optim.RMSprop(model_parameters, lr=lr, **kwargs),
            'adagrad': optim.Adagrad(model_parameters, lr=lr, **kwargs),
            'adamw': optim.AdamW(model_parameters, lr=lr, weight_decay=1e-4, **kwargs),
        }
        
        if optimizer_name.lower() not in optimizer_dict:
            raise ValueError(f"Optimizer '{optimizer_name}' not supported.")
        
        return optimizer_dict[optimizer_name.lower()]

