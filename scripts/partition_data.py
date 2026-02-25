import sys
import pickle
import pandas as pd
import hydra
from pathlib import Path
from omegaconf import DictConfig, OmegaConf
from loguru import logger

sys.path.append(str(Path(__file__).parent.parent))

from hydra.utils import instantiate


def create_niid_ref_column(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    logger.info(f"Creating 'niid_ref' from columns: {cols}")
    df['niid_ref'] = df[cols].apply(lambda row: ' '.join(row.values.astype(str)), axis=1)
    return df

@hydra.main(version_base="1.2", config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    logger.info(f"Run Config:\n{OmegaConf.to_yaml(cfg)}")
    data_path = Path(cfg.dataset.interim_dir) / cfg.dataset.train_file
    output_dir = Path(cfg.dataset.interim_dir)

    logger.info(f"Loading Training Data: {data_path}")
    train_df = pd.read_json(data_path)

    train_df = create_niid_ref_column(train_df, ['input', 'output'])

    partitioner = instantiate(cfg.partitioner)

    logger.info("Executing Partitioning on Train Set...")
    train_clients_indices = partitioner(train_df, ref_col='niid_ref')


    test_clients_indices = None


    logger.info("Partition Stats:")
    for cid, indices in train_clients_indices.items():
        logger.info(f"  Client {cid}: {len(indices)} samples")


    key_name = f"num_clients_{cfg.partitioner.num_clients}_alpha_{cfg.partitioner.dir_alpha}"
    save_data = {
        key_name: {
            'train': train_clients_indices,
            'test': test_clients_indices
        }
    }

    save_filename = f"{data_path.stem}_partition.pkl"
    save_path = output_dir / save_filename

    logger.info(f"Saving partition map to: {save_path}")
    with open(save_path, 'wb') as f:
        pickle.dump(save_data, f)

    logger.success("Job Finished Successfully!")

if __name__ == "__main__":
    main()