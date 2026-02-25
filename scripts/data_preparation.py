import hydra
import pandas as pd
import json
from pathlib import Path
from omegaconf import DictConfig, OmegaConf
from loguru import logger
import sys


sys.path.append(str(Path(__file__).parent.parent))

@hydra.main(version_base="1.2", config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    logger.info("⚙️ Starting ETL Pipeline...")
    logger.info(f"Dataset Config:\n{OmegaConf.to_yaml(cfg.dataset)}")

    parquet_path = Path(cfg.dataset.parquet_path)
    interim_dir = Path(cfg.dataset.interim_dir)
    interim_dir.mkdir(parents=True, exist_ok=True)

    if not parquet_path.exists():
        logger.error(f"File not found: {parquet_path}")
        return

    logger.info("Loading Parquet...")
    df = pd.read_parquet(parquet_path, engine='pyarrow')
    logger.info(f"Loaded {len(df)} rows. Columns: {list(df.columns)}")

    logger.info("🚀 Processing Global Test Sets...")
    
    if not 'split' in df.columns:
        logger.error("No 'split' column found.")
        return

    test_df_all = df[df['split'] == 'test']

    for task_cfg in cfg.dataset.eval_tasks:
        task_name = task_cfg.name
        file_name = task_name + cfg.dataset.test_file_suffix

        subset = test_df_all[test_df_all['task'] == task_name]
        
        if len(subset) == 0:
            logger.warning(f"Task {task_name} has 0 samples!")
            continue

        out_path = interim_dir / file_name
        subset.to_json(
            out_path,
            orient='records',
            force_ascii=False,
            indent=2,
        )

        logger.info(f"Saved {task_name}: {len(subset)} samples -> {file_name}")

    logger.info("🚀 Processing Training Set for Partitioning...")

    if not 'split' in df.columns:
        logger.error("No 'split' column found.")
        return

    train_df = df[df['split'] == 'train']

    if len(train_df) > 0:
        train_out_path = interim_dir / cfg.dataset.train_file
        train_df.to_json(
            train_out_path,
            orient='records',
            force_ascii=False
        )
            
        logger.success(f"Saved Training Master File: {len(train_df)} samples -> {cfg.dataset.train_file}")
    else:
        logger.error("No training samples found!")

if __name__ == "__main__":
    main()