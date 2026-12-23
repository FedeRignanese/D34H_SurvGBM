import os
import pandas as pd 
import numpy as np
from pathlib import Path

from tqdm import tqdm

from sklearn.compose import ColumnTransformer, make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PowerTransformer, RobustScaler, StandardScaler, OrdinalEncoder, QuantileTransformer



def get_preprocessor(numerical_features=None,
                    categorical_features=None,
                    ordinal_features=None,
                    numerical_steps_to_include=None,
                    categorical_steps_to_include=None,
                    ordinal_steps_to_include=None,
                    remainder='passthrough',
                    verbose_feature_names_out=True):
        """
        Returns a preprocessing pipeline applying chosen transformations to:
        - numerical features
        - categorical features (for one-hot encoding)
        - ordinal features (for ordinal encoding)

        Steps for each group can be selectively included.
        """
        transformers_list = []

        # Define all available steps
        available_numerical_steps = {
            'imputer': ('imputer', SimpleImputer(strategy='mean')),
            'scaler': ('scaler', StandardScaler()),
            'power_transformer': ('power_transformer', PowerTransformer(method='yeo-johnson', standardize=True)),
            'quantile_transformer': ('quantile_transformer', QuantileTransformer(output_distribution='normal', random_state=42)),
        }

        available_categorical_steps = {
            'imputer': ('imputer', SimpleImputer(strategy='most_frequent')),
            'onehot_dropbin': ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False, drop='if_binary')),
            'onehot': ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False, drop=None))
        }

        available_ordinal_steps = {
            'imputer': ('imputer', SimpleImputer(strategy='most_frequent')),
            'ordinal': ('ordinal', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=999))
        }

        # Categorical pipeline
        if categorical_features and categorical_steps_to_include:
            cat_steps = [available_categorical_steps[step] for step in categorical_steps_to_include if step in available_categorical_steps]
            transformers_list.append(('cat_processor', Pipeline(cat_steps), categorical_features))

        # Ordinal pipeline
        if ordinal_features and ordinal_steps_to_include:
            ord_steps = [available_ordinal_steps[step] for step in ordinal_steps_to_include if step in available_ordinal_steps]
            transformers_list.append(('ord_processor', Pipeline(ord_steps), ordinal_features))

        # Numerical pipeline
        if numerical_features and numerical_steps_to_include:
            num_steps = [available_numerical_steps[step] for step in numerical_steps_to_include if step in available_numerical_steps]
            transformers_list.append(('num_processor', Pipeline(num_steps), numerical_features))

        processor = ColumnTransformer(transformers=transformers_list, remainder=remainder, verbose_feature_names_out=verbose_feature_names_out)
        processor.set_output(transform="pandas")

        return processor



def collect_all_embeddings(dataset):
    """
    Collects all embeddings and their corresponding labels from a dataset.

    Iterates over the provided dataset, extracting embeddings and labels from each item,
    and aggregates them into separate NumPy arrays.

    Args:
        dataset (Iterable): A dataset where each item is a tuple (embedding, label).

    Returns:
        Tuple[np.ndarray, np.ndarray]: A tuple containing two NumPy arrays:
            - embeddings: Array of all embeddings.
            - labels: Array of all corresponding labels.
    """
    embeddings = []
    labels = []
    for i in tqdm(range(len(dataset)), desc="Loading embeddings"):
        emb, label = dataset[i]
        embeddings.append(emb)
        labels.append(label)
    return np.array(embeddings), np.array(labels)


def get_scaler(scaler:str='standard'):
    scaler_type = scaler.lower()
    # Scale the data
    if scaler_type == 'standard':
        scaler = StandardScaler()
    # elif scaler_type == 'minmax':
    #     scaler = MinMaxScaler()
    elif scaler_type == 'robust':
        scaler = RobustScaler()
    # elif scaler_type == 'maxabs':
    #     scaler = MaxAbsScaler()
    else:
        raise Exception('Unknown scaler type')
    return scaler

def load_survival_data(os_path, verbose=1):
    """
    Load and cleans survival (OS) data:
    - Removes patients with 0 days follow-up.
    - Asserts no missing data in key survival columns.
    
    Returns:
        os_df (pd.DataFrame): Cleaned dataframe with columns ['bcr_patient_barcode', 'time', 'event']
        patients_by_modality (dict): Dictionary of patient IDs per available modality
    """
    df = pd.read_csv(os_path, index_col=0)
    df = df[df['days_to_last_info'] > 0]
    
    assert df[['days_to_last_info', 'vital_status_last_info']].isnull().sum().eq(0).all(), \
        "Missing survival data in required columns"
    
    patients_by_modality = get_patients_by_available_modality(df, verbose=verbose)
    
    os_df = (
        df[['bcr_patient_barcode', 'days_to_last_info', 'vital_status_last_info']].copy()
        .rename(columns={'days_to_last_info': 'time', 'vital_status_last_info': 'event'})
        .sort_values(by='bcr_patient_barcode')
        .reset_index(drop=True)
    )
    
    return os_df, patients_by_modality

def get_patients_by_available_modality(os_meta_df, verbose=0):
    """
    This function categorizes patients based on the availability of different data modalities (WSI and mRNA).

    Parameters:
    - df (pd.DataFrame): DataFrame containing patient information with columns 'bcr_patient_barcode', 
                         'WSI_available', and 'mRNA_available'.
    - verbose (int): If set to 1, prints the count of patients in each category.

    Returns:
    - dict: A dictionary containing lists of patient barcodes categorized by data modality availability.
    """
    os_pts = os_meta_df['bcr_patient_barcode'].unique().tolist()    # all pts with valid survival info
    #only_clin_pts = os_meta_df[(os_meta_df['WSI_available'] == 'No') & (os_meta_df['mRNA_available'] == 'No')]['bcr_patient_barcode'].tolist()
    wsi_rna_pts = os_meta_df[(os_meta_df['WSI_available'] == 'Yes') & (os_meta_df['mRNA_available'] == 'Yes')]['bcr_patient_barcode'].tolist()
    only_rna_pts = os_meta_df[(os_meta_df['WSI_available'] == 'No') & (os_meta_df['mRNA_available'] == 'Yes')]['bcr_patient_barcode'].tolist()
    only_wsi_pts = os_meta_df[(os_meta_df['WSI_available'] == 'Yes') & (os_meta_df['mRNA_available'] == 'No')]['bcr_patient_barcode'].tolist()
    wsi_pts = wsi_rna_pts + only_wsi_pts

    available_pts_by_modality = {
        'os': os_pts,
        #'only_clinical': only_clin_pts,
        'wsi': wsi_pts,
        'bimodal': wsi_rna_pts,
        'only_rna': only_rna_pts,
        'only_wsi': only_wsi_pts,
        
    }
    if verbose==1:
        print('N patients by available data modality in original df:')
        for el in available_pts_by_modality:
            print(f'- Len {el}: ',len(available_pts_by_modality.get(el)))  
    return available_pts_by_modality

def load_clinical_data(clinical_path, valid_patients=None):
    """
    Load and preprocess clinical data:
    - Filters to only patients in the survival cohort.
    - Removes patients with previously treated glioma.
    
    Returns:
        clinical_df (pd.DataFrame): Preprocessed clinical features
    """
    df = pd.read_csv(clinical_path)
    if valid_patients is not None:
        df = df[df['bcr_patient_barcode'].isin(valid_patients)]
    df = df[df['histological_type'] != "Treated primary GBM"]
    
    return df

def separate_patient_wsi_barcode(file_path):
    """
    Separate patient and Whole Slide Image (WSI) barcodes from a given file path.

    This function extracts the patient barcode and WSI barcode from the basename
    of the provided file path. The patient barcode is assumed to be the first 12
    characters of the basename, while the WSI barcode is assumed to be the next
    10 characters starting from the 14th position.

    Args:
        file_path (str or Path): The file path containing the barcodes.

    Returns:
        tuple: A tuple containing two strings:
            - patient_barcode (str): The first 12 characters of the basename.
            - wsi_barcode (str): The 10 characters starting from the 14th position.
    """
    """Separate patient and WSI barcodes from the file path"""
    basename = os.path.basename(str(file_path))
    patient_barcode = basename[:12]
    wsi_barcode = basename[13:23]

    return patient_barcode, wsi_barcode


def build_wsi_metadata_df_from_paths(paths):
    """
    Constructs a pandas DataFrame containing metadata for Whole Slide Images (WSIs) 
    based on the provided file paths.
    Args:
        paths (list of str): A list of file paths to the WSI embedding files.
    Returns:
        pandas.DataFrame: A DataFrame where each row contains the following metadata:
            - 'bcr_patient_barcode': The patient barcode extracted from the file path.
            - 'center': A substring of the patient barcode indicating the center (characters 5 to 7).
            - 'wsi_barcode': The WSI barcode extracted from the file path.
            - 'wsi_emb_path': The string representation of the file path.
    Note:
        This function relies on the `separate_patient_wsi_barcode` function to extract 
        the patient barcode and WSI barcode from each file path. Ensure that this 
        function is defined and works as expected.
    """
    data = [
        {
            'bcr_patient_barcode': pb,
            'center': pb[5:7],
            'wsi_barcode': wb,
            'wsi_emb_path': str(p),
            
        }
        for p in paths
        for pb, wb in [separate_patient_wsi_barcode(p)]
    ]
    return pd.DataFrame(data)

def load_wsi_metadata(embedding_dir_path, valid_patients=None):
    """
    Load metadata from WSI embedding files:
      - Accepts BOTH .pt and .h5 files
    """
    embedding_dir_path = Path(embedding_dir_path)

    # Collect both types
    pt_paths = list(embedding_dir_path.glob("*.pt"))
    h5_paths = list(embedding_dir_path.glob("*.h5"))

    all_paths = pt_paths + h5_paths
    assert len(all_paths) > 0, f"No .pt or .h5 embedding files found in {embedding_dir_path}"

    wsi_metadata = build_wsi_metadata_df_from_paths(all_paths)
    wsi_metadata = wsi_metadata.sort_values(
        by=['bcr_patient_barcode', 'wsi_barcode']
    ).reset_index(drop=True)

    if valid_patients is not None:
        wsi_metadata = wsi_metadata[
            wsi_metadata['bcr_patient_barcode'].isin(valid_patients)
        ]

    return wsi_metadata


def split_wsi_metadata_by_center(wsi_metadata_df, test_centers, patients_by_modality=None, verbose=1):
    """
    Splits Whole Slide Image (WSI) metadata into training and testing datasets based on centers.
    Args:
        wsi_metadata_df (pd.DataFrame): DataFrame containing WSI metadata. Must include columns 
            'bcr_patient_barcode' and 'center'.
        patients_by_modality (dict): Dictionary containing patient barcodes categorized by modality. 
            Must include a key 'all' with a list of all patient barcodes.
        test_centers (list): List of center names to be used for the test dataset.
        verbose (int, optional): Verbosity level. If set to 1, prints a summary of the split. 
            Defaults to 1.
    Returns:
        tuple: A tuple containing:
            - train_wsi_metadata_df (pd.DataFrame): DataFrame with WSI metadata for training centers.
            - test_wsi_metadata_df (pd.DataFrame): DataFrame with WSI metadata for testing centers.
            - train_wsi_paths_patients (np.ndarray): Array of unique patient barcodes in the training dataset.
            - test_wsi_paths_patients (np.ndarray): Array of unique patient barcodes in the testing dataset.
    """
    # Filter out patients not in the 'all' modality list
    #wsi_metadata_df = wsi_metadata_df[wsi_metadata_df['bcr_patient_barcode'].isin(patients_by_modality['all'])]
    # Split based on centers
    train_wsi_metadata_df = wsi_metadata_df[~wsi_metadata_df['center'].isin(test_centers)].reset_index(drop=True)
    test_wsi_metadata_df = wsi_metadata_df[wsi_metadata_df['center'].isin(test_centers)].reset_index(drop=True)
    # Get unique patient barcodes
    train_wsi_paths_patients = train_wsi_metadata_df['bcr_patient_barcode'].unique()
    test_wsi_paths_patients = test_wsi_metadata_df['bcr_patient_barcode'].unique()
    # Print summary if verbose
    if verbose:
        print(f"\nTot: \tn patients: {wsi_metadata_df['bcr_patient_barcode'].nunique()} | n WSIs: {len(wsi_metadata_df)}")
        print(f"Train: \tn patients: {len(train_wsi_paths_patients)} | n WSIs: {len(train_wsi_metadata_df)}")
        print(f"Test: \tn patients:  {len(test_wsi_paths_patients)} | n WSIs: {len(test_wsi_metadata_df)}")
    
    return train_wsi_metadata_df, test_wsi_metadata_df, train_wsi_paths_patients, test_wsi_paths_patients




def encode_clinical_features(df, numerical_f: list, categorical_f: list):
    """
    Encodes clinical features by applying one-hot encoding to categorical features and retaining numerical features.

    Parameters:
    - df (pd.DataFrame): DataFrame containing clinical data.
    - numerical_f (list): List of numerical feature column names.
    - categorical_f (list): List of categorical feature column names.

    Returns:
    - pd.DataFrame: DataFrame with encoded clinical features, sorted by 'bcr_patient_barcode'.
    """
    df = df.copy()
    clinical_features_dtypes = {
        'categorical': categorical_f,
        'numerical': numerical_f
    }
    clinical_features = clinical_features_dtypes['categorical'] + clinical_features_dtypes['numerical']  # List of clinical features
    clinical_df = df[['bcr_patient_barcode'] + clinical_features].copy()
    clinical_df[clinical_features_dtypes['categorical']] = clinical_df[clinical_features_dtypes['categorical']].astype('category')  # Convert categorical features to category dtype
    # OneHot encode categorical features
    ohe = make_column_transformer((OneHotEncoder(sparse_output=False, drop='if_binary'), clinical_features_dtypes['categorical']), remainder='passthrough', verbose_feature_names_out=False)
    # Apply OneHotEncoder
    clinical_df = ohe.fit_transform(clinical_df)
    # Reorder columns
    clinical_df = clinical_df[['bcr_patient_barcode'] + [col for col in clinical_df.columns if col != 'bcr_patient_barcode']]
    clinical_df = clinical_df.sort_values(by=['bcr_patient_barcode']).reset_index(drop=True)
    return clinical_df

    
def load_mRNA(path):
    mrna_df = pd.read_csv(path, index_col=0, header=0)
    # Drop duplicated patients
    mrna_df = mrna_df[~mrna_df.index.duplicated()].reset_index(drop=False).copy()
    # Remove "-01" from ending of patients barcodes
    mrna_df['index'] = mrna_df['index'].str[:-3]
    mrna_df = mrna_df.rename(columns={'index': 'bcr_patient_barcode'})
    return mrna_df


def load_mRNA_embeddings_df_old(path, embedding_dim, mode='cv', split=None):
    """
    Args:
    - mode: cv or train_test
    - split: train or test. Required if mode==train_test
    """
    path = Path(path)
    # Check all available embeddings files (different dimensionalities)
    files = list(path.glob('embeddings_*.csv')) 
    if not files:
        raise ValueError(f"No files matching 'embeddings_*.csv' found in {path}")

    
    if mode in ['cv', 'cv_heldout', 'test_heldout']:
        filepath = path/f'embeddings_{embedding_dim}.csv'
        if filepath not in files:
            print(f'{filepath} not found. Trying 5CV embeddings instead...')
            filepath = path/f"embeddings_{embedding_dim}_5CV.csv"
            if filepath not in files:
                raise ValueError(f"{filepath} not found. Available files: {[str(f) for f in files]}")
    elif mode == 'train_test':
        if split is None:
            raise ValueError("split must be provided when mode='train_test'")
        filepath = path / f'embeddings_{embedding_dim}_{split}.csv'
        if filepath not in files:
            raise ValueError(f"{filepath} not found.")
    else:
        raise ValueError("mode not valid. Valid options: 'cv', 'cv_heldout', 'cv_best_heldout' or 'train_test'")
    
    # Safe: filepath is guaranteed to be defined here
    mrna_emb_df = pd.read_csv(filepath)
    
    if mode in ['cv', 'cv_heldout', 'test_heldout']:
        mrna_emb_df.rename(columns={'paziente': 'bcr_patient_barcode'}, inplace=True)
    else:  # train_test
        mrna_emb_df.reset_index(inplace=True)
        mrna_emb_df = mrna_emb_df.rename(columns={'Unnamed: 0':'bcr_patient_barcode'})
    # Remove the additional -01 from patients barcodes
    mrna_emb_df['bcr_patient_barcode'] = mrna_emb_df['bcr_patient_barcode'].str[:-3]
    # Patients contained in mrna_emb_df (that have BOTH modalities) and will be divided into multiple train-val
    bimodal_trainval_rna_pts = mrna_emb_df['bcr_patient_barcode'].unique().tolist()
    
    assert set(bimodal_trainval_rna_pts)
        
    
    return mrna_emb_df

def load_mRNA_embeddings_df(filepath):
    """
    Args:
    - mode: cv or train_test
    - split: train or test. Required if mode==train_test
    """
    filepath = Path(filepath)
    # # Check all available embeddings files (different dimensionalities)
    # files = list(path.glob('embeddings_*.csv')) 
    # if not files:
    #     raise ValueError(f"No files matching 'embeddings_*.csv' found in {path}")

    
    # if mode in ['cv', 'cv_heldout', 'test_heldout']:
    #     filepath = path/f'embeddings_{embedding_dim}.csv'
    #     if filepath not in files:
    #         print(f'{filepath} not found. Trying 5CV embeddings instead...')
    #         filepath = path/f"embeddings_{embedding_dim}_5CV.csv"
    #         if filepath not in files:
    #             raise ValueError(f"{filepath} not found. Available files: {[str(f) for f in files]}")
    # elif mode == 'train_test':
    #     if split is None:
    #         raise ValueError("split must be provided when mode='train_test'")
    #     filepath = path / f'embeddings_{embedding_dim}_{split}.csv'
    #     if filepath not in files:
    #         raise ValueError(f"{filepath} not found.")
    # else:
    #     raise ValueError("mode not valid. Valid options: 'cv', 'cv_heldout', 'cv_best_heldout' or 'train_test'")
    
    # Safe: filepath is guaranteed to be defined here
    mrna_emb_df = pd.read_csv(filepath)
    
    mrna_emb_df.rename(columns={'paziente': 'bcr_patient_barcode'}, inplace=True)
    
    # Remove the additional -01 from patients barcodes
    mrna_emb_df['bcr_patient_barcode'] = mrna_emb_df['bcr_patient_barcode'].str[:-3]
        
    
    return mrna_emb_df