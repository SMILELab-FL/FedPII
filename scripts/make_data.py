import hydra
from omegaconf import DictConfig
import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent.parent))
from src.data.etl import FedPIIDataProcessor

@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig):
    processor = FedPIIDataProcessor(cfg.data)
    processor.run()

if __name__ == "__main__":
    main()