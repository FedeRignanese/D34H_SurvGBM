import torch
import torch.nn as nn
import torch.nn.functional as F


import torch
import torch.nn as nn
import torch.nn.functional as F


class FusionWrapper(nn.Module):
    def __init__(self, 
                 base_model,  
                 rna_dim:int, 
                 clin_dim:int=None, 
                 shared_hidden=128, 
                 fusion='concat'):
        """
        base_model: your original DeepHazardPT, expecting input_dim=hidden_dim
        wsi_dim, rna_dim, clin_dim: raw feature dimensions
        hidden_dim: joint embedding dim for fusion & for base_model.input_dim
        """
        super().__init__()
        self.base_model = base_model
        self.fusion = fusion
        # Exponse some attributes of base model to use them as flags without modifying too much the main Class code
        self.mil_encoder = getattr(base_model, 'mil_encoder', None)
        self.optimizer = getattr(base_model, 'optimizer', None)
        self.compute_loss = getattr(base_model, 'compute_loss', None)
        self.get_params_summary = getattr(base_model, 'get_params_summary', None)

        # self.activation = getattr(F, activation) if hasattr(F, activation) else F.relu
        # self.dropout = dropout

        # Always use projection/encoder layers. Don't for 'concat'
        if fusion != 'concat':

            self.enc_r = nn.Sequential(
                nn.Linear(rna_dim, shared_hidden),
                #nn.ReLU() if activation == 'relu' else nn.Identity(),
                #nn.Dropout(dropout) if dropout > 0 else nn.Identity()
            )
            # self.enc_c = nn.Sequential(
            #     nn.Linear(clin_dim, shared_hidden),
            #     #nn.ReLU() if activation == 'relu' else nn.Identity(),
            #     #nn.Dropout(dropout) if dropout > 0 else nn.Identity()
            # )
            
            if fusion == 'tensor':
                self.tf = nn.Bilinear(shared_hidden, shared_hidden, shared_hidden)

    # def encode(self, wsi, rna, clinical):
        
    #     wsi_enc = self.base_model.encode(wsi) # aMIL + projection / only projection 

    #     if self.fusion == 'concat':
    #         return torch.cat([wsi_enc, rna, clinical], dim=1)
    #     else:
    #         # project each non-wsi modality (already projected by base model) into a common hidden‐space
    #         rna_enc = self.enc_r(rna)      # → (B, H)
    #         clin_enc = self.enc_c(clinical)  # → (B, H)
        
    #         if self.fusion == 'concat_proj':
    #             return torch.cat([wsi_enc, rna_enc, clin_enc], dim=1)
    #         elif self.fusion == 'tensor':
    #             return self.tf(wsi_enc, rna_enc) + clin_enc           # → (B, H)
    #         else:
    #             raise ValueError(f'Unknown fusion method {self.fusion}')
    
    def encode(self, wsi, rna):
        wsi_enc = self.base_model.encode(wsi) # aMIL + projection / only projection 

        if self.fusion == 'concat':
            return torch.cat([wsi_enc, rna], dim=1)
        else:
            # project each non-wsi modality (already projected by base model) into a common hidden‐space
            rna_enc = self.enc_r(rna)      # → (B, H)
        
            if self.fusion == 'concat_proj':
                return torch.cat([wsi_enc, rna_enc], dim=1)
            elif self.fusion == 'tensor':
                return self.tf(wsi_enc, rna_enc)            # → (B, H)
            else:
                raise ValueError(f'Unknown fusion method {self.fusion}')
        

    def predict(self, x):
        "Predict on fused multimodal features"
        return self.base_model.predict(x)
            

    def forward(self, wsi, rna):
        #fused = self.encode(wsi, rna, clinical)
        fused = self.encode(wsi, rna)
        
        pred_dim = getattr(self.base_model, 'pred_input_dim', None)
        if pred_dim is not None and fused.shape[1] != pred_dim:
            raise RuntimeError(
                f"FUSED DIM MISMATCH: fused.shape[1]={fused.shape[1]} "
                f"but base_model.pred_input_dim={pred_dim}. "
                "Check sconfig.wsi_proj_dim / clin_rna_proj_dim / fusion mode."
            )
        
        pred = self.predict(fused)
        
        return pred
        
