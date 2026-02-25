import pandas as pd
from pathlib import Path
from omegaconf import DictConfig
import logging

log = logging.getLogger(__name__)

def print_dataset_stats(cfg: DictConfig):
    """
    Reads the PROCESSED parquet file and prints statistics.
    Users can run this after downloading the data.
    """
    data_path = Path(cfg.output_dir) / cfg.output_name
    
    if not data_path.exists():
        log.error(f"Dataset not found at {data_path}.")
        log.error("Please download the 'fed_pii_v1.parquet' and place it in data/processed/")
        return

    log.info(f"Loading dataset from {data_path}...")
    df = pd.read_parquet(data_path)
    
    print("\n" + "="*40)
    print(f"  DATASET STATISTICS: {cfg.output_name}")
    print("="*40)
    
    # 1. Split Distribution
    print(f"\n[Total Samples]: {len(df)}")
    print(df['split'].value_counts())
    
    # 2. PII Distribution
    pii_mask = df['pii_metadata'].notna()
    print(f"\n[Samples with PII]: {pii_mask.sum()}")

    # 3. Detailed Breakdown
    print("\n[Breakdown by Task & Split]")
    stats = df.groupby(['split', 'task']).apply(
        lambda x: pd.Series({
            'count': len(x),
            'with_pii': x['pii_metadata'].notna().sum(),
            'pii_ratio': f"{x['pii_metadata'].notna().mean():.2%}"
        })
    )
    print(stats)
    print("="*40 + "\n")