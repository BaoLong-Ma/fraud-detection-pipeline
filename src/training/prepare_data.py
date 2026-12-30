from pathlib import Path
import pandas as pd

RAW_PATH = Path("data/raw/creditcard.csv")
PROCESSED_DIR = Path("data/processed")

def prepare_data() :
    if not RAW_PATH.exists() :
        raise FileNotFoundError(f"file not found in {RAW_PATH}. Please place the file creditcard.csv at data/row before starting the script")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading {RAW_PATH}...")
    df = pd.read_csv(RAW_PATH)

    df = df.sort_values("Time").reset_index(drop=True)

    n = len(df)
    train_end = int(n * 0.70)
    ref_end = int(n * 0.85)

    train_df = df.iloc[:train_end].copy()
    ref_df = df.iloc[train_end:ref_end].copy()
    prod_df = df.iloc[ref_end:].copy()

    train_df.to_parquet(PROCESSED_DIR / "train.parquet", index=False)
    ref_df.to_parquet(PROCESSED_DIR / "reference.parquet", index=False)
    prod_df.to_parquet(PROCESSED_DIR / "production.parquet", index=False)

    print(f"Train      : {len(train_df):>6} lignes | fraudes : {train_df['Class'].sum()}")
    print(f"Reference  : {len(ref_df):>6} lignes | fraudes : {ref_df['Class'].sum()}")
    print(f"Production : {len(prod_df):>6} lignes | fraudes : {prod_df['Class'].sum()}")
    print(f"Fichiers sauvegardés dans {PROCESSED_DIR}/")

if __name__ == "__main__" :
    prepare_data()