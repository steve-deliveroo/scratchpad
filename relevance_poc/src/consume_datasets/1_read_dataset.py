from utils.connection import create_session
from snowflake.ml.dataset import dataset as sds
from snowflake.snowpark.functions import random as F_random


if __name__ == "__main__":
    session = create_session()

    # Open dataset (latest/default version). Adjust name/version as needed.
    ds = sds.Dataset(session, database="SCRATCH", schema="SCARMODY", name="TRAINING_FROM_FS_POC").select_version("v1")
    df = ds.read.to_snowpark_dataframe()

    # Random sample of rows
    sample_size = 1000
    sample_df = df.sort(F_random()).limit(sample_size)

    print("Schema:")
    print(sample_df.schema)

    rows = sample_df.collect()
    print(f"Sampled {len(rows)} rows")
    # Print first 5 rows
    for r in rows[:5]:
        print(r)

    session.close()


