import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.data.eda import DatasetEDA

eurosat = DatasetEDA(
    dataset_path="dataset/eurosat/2750",
    dataset_name="EuroSAT",
    output_dir="outputs"
)
eurosat.run()

ucmerced = DatasetEDA(
    dataset_path="dataset/UCMerced/Images",
    dataset_name="UCMerced",
    output_dir="outputs"
)
ucmerced.run()