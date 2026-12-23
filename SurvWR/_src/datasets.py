import h5py
import pandas as pd
# pytorch
import torch
from torch.utils.data import Dataset


# class MultimodalPatientDataset(Dataset):
#     """"""
#     def __init__(
#         self,
#         targets_df,
#         rna_df=None,
#         wsi_paths_df=None,
#         clinical_df=None,
#         use_modalities=['mrna', 'wsi', 'clinical'],  # target is always included
#         col_transformer=None,
#         wsi_source='gigapath',
#         emb_granularity='slide',
#         patients_subset_ids=None
#     ):
#         self.use_modalities = use_modalities
#         self.col_transformer = col_transformer
#         self.patients_subset_ids = patients_subset_ids

#         # Store dataframes
#         self.targets_df = targets_df.copy()
#         self.targets_df.set_index('bcr_patient_barcode', inplace=True)
#         if patients_subset_ids is not None:
#             self.targets_df = self.targets_df.loc[self.targets_df.index.isin(patients_subset_ids)]
        
#         self.patients = sorted(self.targets_df.index)
#         # Filter and set other modalities
#         def filter_and_set(df, name):
#             if df is not None:
#                 df = df.set_index("bcr_patient_barcode")
#                 if patients_subset_ids is not None:
#                     df = df.loc[df.index.isin(self.patients)]
#                 return df
#             return None

#         self.rna_df = filter_and_set(rna_df, "mrna")
#         self.clinical_df = filter_and_set(clinical_df, "clinical")
#         self.wsi_paths_df = filter_and_set(wsi_paths_df, "wsi")

#         if 'wsi' in self.use_modalities and self.wsi_paths_df is not None:
#             self.wsi_dataset = PatientWSIDataset(
#                 wsi_paths_df=self.wsi_paths_df.reset_index(),  # Make sure it has bcr_patient_barcode column
#                 wsi_source=wsi_source,
#                 emb_granularity=emb_granularity
#             )
        
#     def __len__(self):
#         return len(self.patients)

#     def __getitem__(self, idx):
#         output = {}
#         patient_id = self.patients[idx]

#         # === Target (always returned) ===
#         target_row = self.targets_df.loc[patient_id]
#         output['target'] = torch.tensor([target_row['time'], target_row['event']], dtype=torch.float32)

#         # === mRNA (optional) ===
#         if 'mrna' in self.use_modalities and self.rna_df is not None:
#             mrna_embs = self.rna_df.loc[patient_id].values
#             output['rna'] = torch.tensor(mrna_embs, dtype=torch.float32)

#         # === Clinical (optional) ===
#         if 'clinical' in self.use_modalities and self.clinical_df is not None:
#             clin_features = self.clinical_df.loc[patient_id]
#             output['clinical'] = torch.tensor(clin_features, dtype=torch.float32)

#         if 'wsi' in self.use_modalities:
#             wsi_embs, _ = self.wsi_dataset[idx]
#             output['wsi'] = wsi_embs

#         return output




class MultimodalSlideDataset(Dataset):
    """"""
    def __init__(
        self,
        targets_df,
        rna_df=None,
        wsi_paths_df=None,
        clinical_df=None,
        use_modalities=['rna', 'wsi', 'clinical'],  # target is always included
        wsi_source='gigapath',
        emb_granularity='slide',
        patients_subset_ids=None
    ):
        self.use_modalities = use_modalities
        self.patients_subset_ids = patients_subset_ids
        self.wsi_source = wsi_source.lower()
        self.clinical_df=None
        self.rna_df = None
        self.wsi_paths_df = None

        # Filter and set other modalities
        def _filter_df(df, name):
            if df is not None:
                if name != 'wsi':
                    df = df.set_index("bcr_patient_barcode")
                    df = df.loc[df.index.isin(self.patients_subset_ids)] if self.patients_subset_ids is not None else df
                else:
                    df = df[df['bcr_patient_barcode'].isin(self.patients_subset_ids)] if self.patients_subset_ids is not None else df

                return df
            return None

        
        self.targets_df = _filter_df(targets_df, 'os') if self.patients_subset_ids is not None else targets_df.copy()
        if 'rna' in self.use_modalities:
            self.rna_df = _filter_df(rna_df, 'rna') if self.patients_subset_ids is not None else rna_df.copy()
        if 'clinical' in self.use_modalities:
            self.clinical_df = _filter_df(clinical_df, 'clinical') if self.patients_subset_ids is not None else clinical_df.copy()
        if 'wsi' in self.use_modalities:
            self.wsi_paths_df = _filter_df(wsi_paths_df, 'wsi') if self.patients_subset_ids is not None else wsi_paths_df.copy()

        self.wsi_dataset = SlideWSIDataset(
            wsi_paths_df=self.wsi_paths_df.reset_index(),  # Make sure it has bcr_patient_barcode column
            wsi_source=self.wsi_source,
            emb_granularity=emb_granularity
        )
        
    def __len__(self):
        return len(self.wsi_paths_df)

    def __getitem__(self, idx):     # idx: slide index
        
        patient_id = self.wsi_paths_df.iloc[idx]['bcr_patient_barcode']
        wsi_id = self.wsi_paths_df.iloc[idx]['wsi_barcode']

        output = {'patient_id': patient_id, 
                  'slide_id':wsi_id}

        wsi_embs, _ = self.wsi_dataset[idx]
        output['wsi'] = wsi_embs

        # === Target (always returned) ===
        target_row = self.targets_df.loc[patient_id]
        output['target'] = torch.tensor([target_row['time'], target_row['event']], dtype=torch.float32)

        # === mRNA (optional) ===
        if 'rna' in self.use_modalities and self.rna_df is not None:
            rna_embs = self.rna_df.loc[patient_id].values
            output['rna'] = torch.tensor(rna_embs, dtype=torch.float32)

        # === Clinical (optional) ===
        if 'clinical' in self.use_modalities and self.clinical_df is not None:
            clin_features = self.clinical_df.loc[patient_id].values
            output['clinical'] = torch.tensor(clin_features, dtype=torch.float32)

        return output



class SlideWSIDataset(Dataset):
   
    def __init__(self, wsi_paths_df, wsi_source='gigapath', emb_granularity='slide'):
        self.wsi_paths_df = wsi_paths_df.copy().reset_index(drop=True)     # df of WSI emb paths (containg ptn barcode, wsi id, etc) and survival status/OS
        self.times_events = self.wsi_paths_df[['time','event']]
        #self.df.drop(['event','bcr_patient_barcode'], axis=1, inplace=True)
        
        #self.scaler = scaler
        self.emb_granularity = emb_granularity.lower()
        self.wsi_source = wsi_source.lower()
        

    def __len__(self):
        return len(self.wsi_paths_df)
        
    def __getitem__(self, idx):
        # survival times & event indicator
        time = self.times_events.iloc[idx]['time']
        event = self.times_events.iloc[idx]['event']
        time_event = torch.tensor([time, event], dtype=torch.int64)
        # path of wsi
        wsi_path = self.wsi_paths_df['wsi_emb_path'].iloc[idx]

        if self.wsi_source not in ['gigapath', 'uni_v2', 'resnet50', 'titan', 'conch_v15']:
            raise ValueError('wsi source not valid')

        if self.wsi_source == 'gigapath' and self.emb_granularity == 'slide':
            # each item is a [1 x emb_dim] slide-level embedding
            embedding = torch.load(wsi_path, weights_only=False)['last_layer_embed'].numpy() # Embedding array [1 x emb_dim]
        
        elif self.emb_granularity == 'patch' or (self.wsi_source != 'gigapath' and self.emb_granularity == 'slide'):
            with h5py.File(wsi_path, 'r') as file:
                # You can customize what data you want to read from each .h5 file here
                # each item is a p x m matrix of p patch-level embeddings 
                embedding = file['features'][:] # 1 x num_patches x len_embedding (n features) : embedding matrix
                coords = file['coords'][:] # 1 x num_patches x 2
        else:
            raise ValueError(f"Unsupported combination: wsi_source='{self.wsi_source}', emb_granularity='{self.emb_granularity}'")
        
        # if self.scaler:
        #     self.embedding = self.scaler.transform(self.embedding)
     
        
        embedding = torch.tensor(embedding).squeeze(0).float()
        # if torch.isnan(embedding).any() or torch.isinf(embedding).any():
        #     self.logger.warning(
        #         f"NaN/Inf nel WSI embedding: {wsi_path} | "
        #         f"n_nan={torch.isnan(embedding).sum()}"
        #     )
        # mean = embedding.mean()
        # std = embedding.std()
        # if std > 1e-6:
        #     embedding = (embedding - mean) / std

        return embedding, time_event
    
    @property
    def embed_dim(self):
        return self[0][0].shape[-1]




# class PatientWSIDataset(Dataset):
#     """
#     This class handles patient-level granularity.
#     For each patient, it finds all WSIs associated with that patient, loads their embeddings,
#     concatenates them, and returns a patient-level embedding matrix.
#     """
#     def __init__(self, wsi_paths_df, wsi_source='gigapath', emb_granularity='slide'):
#         """
#         Initializes the dataset.

#         :param wsi_paths_df: DataFrame containing the WSI paths, patient barcode, survival status, and other data.
#         :param scaler: Optional scaler for normalizing embeddings.
#         :param granularity: Either 'slide' or 'patient'. In this case, should be 'patient'.
#         :param wsi_source: Source of WSI embeddings ('gigapath' or 'uni_v2').
#         """
#         self.wsi_paths_df = wsi_paths_df.copy()  # DataFrame of WSI embeddings and survival data
#         self.times_events = self.wsi_paths_df[['time','event']]
#         #self.events = self.df['event']
#         self.patients = self.wsi_paths_df['bcr_patient_barcode'].unique()  # Unique patient barcodes
#         self.wsi_source = wsi_source.lower()
#         self.emb_granularity = emb_granularity.lower()

#         self.wsi_paths_dict = self.wsi_paths_df.groupby('bcr_patient_barcode')['wsi_emb_path'].apply(list).to_dict()

#     def __len__(self):
#         # The length is based on the number of unique patient barcodes
#         return len(self.patients)

#     def __getitem__(self, idx):
#         patient_id = self.patients[idx]  # Get the patient barcode by index
#         wsi_paths = self.wsi_paths_dict[patient_id]  # List of WSI paths for this patient
#         time_event = torch.tensor(self.times_events[self.wsi_paths_df['bcr_patient_barcode'] == patient_id].iloc[0])
        
#         embeddings = []
#         # Loop over all WSI paths for this patient
#         for wsi_path in wsi_paths:
#             if self.emb_granularity == 'slide' and self.wsi_source == 'gigapath':
#                 # Load the slide-level embedding (1 x m) of gigapath 
#                 embedding = torch.load(wsi_path, weights_only=False)['last_layer_embed'].numpy() 
#                 embeddings.append(embedding)
#             elif self.emb_granularity == 'patch' and self.wsi_source == 'uni':
#                 # Load patch-level embeddings (1 x num_patches x m) from UNI source
#                 with h5py.File(wsi_path, 'r') as file:
#                     embedding = file['features'][:]  # 1 x p x m tensor of embeddings (num_patches x embedding_dim)
#                     embeddings.append(embedding)
#         # Concatenate all embeddings into a single matrix for the patient
#         patient_embedding = torch.cat([torch.tensor(embed).reshape(-1, embed.shape[-1]) for embed in embeddings], dim=0)
#         #print(f"[Dataset] Patient {patient_id} embedding shape: {patient_embedding.shape}")
        
#         return patient_embedding, time_event

            


    