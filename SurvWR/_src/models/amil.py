import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Optional, Any, Tuple, Union


class MILEncoder(nn.Module):
    """Encoder for WSI using MIL models from MIL-Lab."""
    def __init__(self, 
                 mil_name:str = 'abmil.base.gigapath.none',
                 num_classes:int = None,
                 mil_pretrained:bool = False,       
                 freeze_backbone:bool = False,
                 gate:bool=True,
                 embed_dim:int=512,
                 attn_dim:int=384,
                 num_fc_layers:int=1,
                 dropout:int=0.25):
        super(MILEncoder, self).__init__()
        
        # MIL-Lab
        from src.builder import create_model  
        
        self.mil_model = create_model(
            mil_name, 
            num_classes=num_classes,
            gate= gate,
            embed_dim= embed_dim,
            attn_dim= attn_dim,
            num_fc_layers=num_fc_layers,
            dropout= dropout,
            from_pretrained=mil_pretrained)
        
        if freeze_backbone:
            self.freeze()

        #self.out_dim = self._infer_output_dim()
    
    @property
    def backbone(self) -> nn.Module:
        return self.mil_model
    
    @property
    def output_dim(self) -> int:
        if hasattr(self.mil_model, "model") and hasattr(self.mil_model.model, "embed_dim"):
            return self.mil_model.model.embed_dim
        if hasattr(self.mil_model, "embed_dim"):
            return self.mil_model.embed_dim
        raise AttributeError("Cannot infer embed_dim from mil_model.")
    

    def freeze(self) -> None:
        for p in self.mil_model.parameters():
            p.requires_grad = False

    def unfreeze(self) -> None:
        for p in self.mil_model.parameters():
            p.requires_grad = True

    def trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def forward(
        self,
        x: torch.Tensor,
        loss_fn: Optional[Any] = None,
        label: Optional[torch.Tensor] = None,
        attn_mask=None,
        return_attn: bool = False,              # (optional) to get patch weights
        return_slide_feats: bool = False,       # <-- this returns the slide-level representation before the head
        
    ) -> Union[torch.Tensor, Tuple]:
        
        if x.dim() == 2:
            x = x.unsqueeze(0)  # Add batch dimension if missing

        return self.mil_model(x, loss_fn, label, attn_mask, return_attn, return_slide_feats)


class AttentionMIL(nn.Module):
    
    def __init__(self, emb_dim, attention_branches=1):
        super(AttentionMIL, self).__init__()
        self.M = emb_dim # INPUT_DIM    patches embeddings dimension (embedding length)  # gconfig.LEN_FEAT_UNI or gconfig.LEN_FEAT_GIGA
        self.L = 128 # HIDDEN_LAYER_UNITS n units of FClayer
        self.ATTENTION_BRANCHES = attention_branches    


        self.attention = nn.Sequential(
            nn.Linear(self.M, self.L), # matrix V
            nn.Tanh(),
            nn.Linear(self.L, self.ATTENTION_BRANCHES) # matrix w (or vector w if self.ATTENTION_BRANCHES==1)
        )

    def forward(self, x):
        # x = matrix of patches embeddings P x M    |   # A = Attention scores
        if x.dim()>2 and x.shape[0]==1:   # (1_slide, P_patches, M_embdim)
            x = x.squeeze(0)  # (P, M)
        A = self.attention(x)  # PxATTENTION_BRANCHES (Px1)     one score for each patch
        A = torch.transpose(A, 1, 0)  # ATTENTION_BRANCHES x K  (1xP)
        #Normalized attention scores
        A = F.softmax(A, dim=1)  # softmax over K (normalize attention scores)
        # Attended embedding vector
        Z = torch.mm(A, x)  # ATTENTION_BRANCHES x M    (1xM)

        return Z
