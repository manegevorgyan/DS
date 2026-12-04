import pandas as pd
from Config import *

bl = pd.read_csv(DATA_PATH)
bl = bl.loc[bl.assay.isin(ASSAYS_TO_USE)].copy().reset_index(drop=True)
meta = pd.read_csv(META_PATH, dtype=str)

mapping = meta[['Accession', 'Dataset']].rename(columns={'Accession': 'accession'})
mapping = mapping.loc[mapping.accession.isin(bl.accession)].drop_duplicates()


df = bl.merge(mapping, on='accession', how='left', validate='one_to_one')
df['experiment_id'] = df.Dataset.str.extract(r'/experiments/([^/]+)/', expand=False)
df['label'] = df.status.eq('revoked').astype(int)

ASSAYS = sorted(df.assay.unique())
FEATURES_LIST = bl.columns.tolist()
FEATURES = FEATURES_LIST[4:]

print("Dataframe name: df")
print(
    f"Dataframe shape: {df.shape}",
    f"Number of features: {len(FEATURES)}",
    f"Number of assays: {len(ASSAYS)}",
    f"Number of revoked samples: {df.label.sum()}",
    f"Number of released samples: {len(df) - df.label.sum()}",
    sep="\n"
)