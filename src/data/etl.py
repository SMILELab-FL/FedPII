import pandas as pd
import pickle
import json
import numpy as np
from pathlib import Path
from typing import Dict
import logging
from omegaconf import DictConfig

log = logging.getLogger(__name__)

class FedPIIDataProcessor:
    """
    Handles the raw-to-processed pipeline for FedPII.
    Refactored to parse task names directly from 'id' column.
    """
    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        self.seed = getattr(self.cfg, "seed", 42)
        np.random.seed(self.seed)
        
    def run(self):
        """Main execution flow."""
        # --- 1. Load PII Dictionary ---
        pii_dict_path = Path(self.cfg.files.pii_dict)
        if not pii_dict_path.exists():
            raise FileNotFoundError(f"Raw PII Dict not found at {pii_dict_path}.")
        
        log.info(f"Loading PII Dict from {pii_dict_path}...")
        with open(pii_dict_path, 'rb') as f:
            pii_lookup = pickle.load(f)
        log.info(f"PII entries found: {len(pii_lookup)}")

        # --- 2. Load Raw Data (All Sources) ---
        dfs = []
        
        # Load Train File
        log.info(f"Loading Train Source: {self.cfg.files.train}")
        dfs.append(self._load_single(Path(self.cfg.files.train)))
        
        # Load Test Files
        for path_str in self.cfg.files.test_tasks.values():
            log.info(f"Loading Test Source: {path_str}")
            dfs.append(self._load_single(Path(path_str)))

        full_df = pd.concat(dfs, ignore_index=True)
        log.info(f"Total raw samples merged: {len(full_df)}")
        
        # --- 3. Global Deduplication ---
        before_dedup = len(full_df)
        full_df["_dedup_key"] = full_df["input"] + "\n" + full_df["output"]
        full_df = full_df.drop_duplicates(subset=["_dedup_key"], keep="first").drop(columns=["_dedup_key"])
        log.info(f"Deduplication removed {before_dedup - len(full_df)} samples.")

        # --- 4. PII Injection ---
        full_df = self._inject_pii(full_df, pii_lookup)
        
        # --- 5. Train/Test Split ---
        full_df = self._apply_strategic_split(full_df)
            
        # --- 6. Save ---
        output_path = Path(self.cfg.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        save_file = output_path / self.cfg.output_name
        
        full_df.to_parquet(save_file)
        
        self._print_stats(full_df)
        log.info(f"Successfully processed dataset saved to {save_file}")

    def _load_single(self, path: Path) -> pd.DataFrame:
            """Loads JSON, parses 'task' from 'id', and normalizes task names."""
            try:
                df = pd.read_json(path)
            except ValueError:
                df = pd.read_json(path, lines=True)
                
            # 1. Parse Task from ID
            # i.e. jud_doc_sum-123abc -> jud_doc_sum
            df['task'] = df['id'].astype(str).apply(lambda x: x.rsplit('-', 1)[0])

            # 2. Clean Columns
            if 'answers' in df.columns:
                df.drop(columns=['answers'], inplace=True)
            df.drop(columns=['pii_info'], inplace=True)
            df.drop(columns=['id'], inplace=True)

            # 3. Apply Task Mapping                 
            df['task'] = df['task'].replace(self.cfg.strategy.task_mapping)

            return df

    def _inject_pii(self, df: pd.DataFrame, lookup: Dict) -> pd.DataFrame:
        log.info("Injecting PII metadata...")
        keys = df['input'].astype(str) + '\n' + df['output'].astype(str)
        # keys(Series) To PII lists
        df['pii_metadata'] = keys.map(lookup)
        return df

    def _apply_strategic_split(self, df: pd.DataFrame) -> pd.DataFrame:
            """
            Implements Standard Stratified Split.
            This ensures Test set distribution matches Train set distribution.
            """
            log.info(f"Applying Standard Stratified Split (Random {self.cfg.strategy.test_ratio*100}% per Task -> Test)...")
            
            df['split'] = 'train'
            
            # ratio
            test_ratio = self.cfg.strategy.test_ratio
            
            # Sampling
            try:
                test_indices = df.groupby('task', group_keys=False).apply(
                    lambda x: x.sample(frac=test_ratio, random_state=self.seed)
                ).index
            except ValueError as e:
                log.warning(f"Stratified sampling warning: {e}. Falling back to simple random split for small tasks.")
                test_indices = df.sample(frac=test_ratio, random_state=self.seed).index

            df.loc[test_indices, 'split'] = 'test'
            
            return df

    def _print_stats(self, df: pd.DataFrame):
            log.info("="*30)
            log.info("FINAL DATASET STATISTICS (Standard Split)")
            log.info("="*30)
            
            # Basic Counts
            log.info(f"\nSplit Counts:\n{df['split'].value_counts()}")
            
            # PII Stats
            stats = df.groupby(['split']).apply(
                lambda x: pd.Series({
                    'total': len(x),
                    'with_pii': x['pii_metadata'].notna().sum(),
                    'pii_ratio': x['pii_metadata'].notna().mean()
                })
            )
            log.info(f"\nPII Distribution Check (Should be balanced):\n{stats}")

            # Task Stats
            log.info(f"\nTask Distribution by Split:")
            dist = df.groupby(['split', 'task']).size().unstack(fill_value=0)
            log.info("\n" + str(dist))