import pandas as pd
import numpy as np
from loguru import logger
from omegaconf import DictConfig

from src.fedlegal.partitioner import LegalDataPartition as Partitioner

class PartitionAdapter:
    def __init__(self, 
                 mode: str, 
                 num_clients: int, 
                 dir_alpha: float,
                 clustering_encoder: str = None,
                 clustering_input_len: int = 1024,
                 num_clusters: int = None,
                 seed: int = 42):
        
        self.mode = mode
        self.num_clients = num_clients
        self.dir_alpha = dir_alpha
        self.clustering_encoder = clustering_encoder
        self.clustering_input_len = clustering_input_len
        self.num_clusters = num_clusters
        self.seed = seed

    def __call__(self, df: pd.DataFrame, ref_col: str) -> dict:
        """
        Args:
            df: 包含数据的 DataFrame
            ref_col: 用于划分的参考列名（例如 'niid_ref'）
        Returns:
            {client_id: [indices]}
        """
        logger.info(f"Delegating partition logic to `LegalDataPartition` partitioner (Mode: {self.mode})")
        
        targets = df[ref_col].tolist()
        unique_labels = list(set(targets))
        
        partition_mode_map = {
            'label': 'label-skew',
            'clustering': 'encode-cluster'
        }
        
        if self.mode not in partition_mode_map:
            raise ValueError(f"Unknown mode: {self.mode}")


        legacy_instance = Partitioner(
            targets=targets,
            num_clients=self.num_clients,
            num_classes=len(unique_labels) if self.mode == 'label' else None,
            label_vocab=unique_labels if self.mode == 'label' else None,
            dir_alpha=self.dir_alpha,
            partition=partition_mode_map[self.mode],
            clustering_encoder_name=self.clustering_encoder,
            clustering_encoder_input_len=self.clustering_input_len,
            num_clusters=self.num_clusters,
            verbose=False,
            seed=self.seed
        )

        client_dict = legacy_instance.client_dict
        
        clean_dict = {int(k): list(v) for k, v in client_dict.items()}
        
        logger.success(f"Legacy partition finished. {len(clean_dict)} clients partitioned.")
        return clean_dict
