from pathlib import Path

ASSAYS_TO_USE = ['ChIP-seq', 'DNase-seq']
SEED = 42
N_TREES = 100
MODEL_TYPES = ['logistic_regression', 'random_forest']
CLASS_WEIGHT_OPTIONS = [False, True]  # False = unweighted; True = balanced

CLASSIFIER_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CLASSIFIER_DIR.parent
WORKSPACE = PROJECT_DIR.parent

DATA_PATH = PROJECT_DIR / "Data" / "BL-8.csv"
META_PATH = PROJECT_DIR / "Data" / "fastq_samples_meta.csv"
GRAPHS_TABLES_DIR = PROJECT_DIR / "graphs_and_tables"

print("Data:", DATA_PATH)
print("Metadata:", META_PATH)
print("Graphs and Tables directory:", GRAPHS_TABLES_DIR)
