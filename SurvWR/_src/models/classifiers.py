import torch
import torch.nn as nn
import torch.nn.functional as F
from models.amil import AttentionMIL

class FCNet(nn.Module):
    def __init__(self, input_dim, hidden_layers_units, dropout=0.5, layer_norm=False, batch_norm=False):
        """
        Args:
            input_dim (int): Number of input features.
            hidden_layers (list of int): List specifying the number of nodes in each hidden layer.
            dropout (float, optional): Dropout probability. Defaults to 0.5.
        """
        super().__init__()
        
        
        self.layer_norm = nn.LayerNorm(input_dim) if layer_norm else False

        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_layers_units:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, 1))  # Output layer for binary classification
        layers.append(nn.Sigmoid())  # Apply Sigmoid activation for binary classification
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        
        x = self.layer_norm(x) if self.layer_norm else x
        x = self.network(x)
        return x



class AMILFCNet(nn.Module):
    
    def __init__(self, emb_dim, clf_hidden_layers_units, attention_branches=1, clf_dropout=0.5, layer_norm=False, batch_norm=False):
        super(AMILFCNet, self).__init__()
        '''
        - emb_dim = dim (len) of patch embedding (n features) in input to the attention MIL'''
        self.layer_norm = nn.LayerNorm(emb_dim) if layer_norm else False

        self.AMIL = AttentionMIL(emb_dim, attention_branches)
        self.classifier = FCNet(emb_dim, clf_hidden_layers_units, clf_dropout, layer_norm, batch_norm)
    
    def forward(self, x):
        x = self.layer_norm(x) if self.layer_norm else x
        x = self.AMIL(x)
        pred = self.classifier(x)
        return pred 