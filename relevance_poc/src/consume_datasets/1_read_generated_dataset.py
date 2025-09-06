from utils.connection import create_session
from snowflake.ml.dataset import dataset as sds
from snowflake.snowpark.functions import random as F_random


if __name__ == "__main__":
    session = create_session()

    # Open dataset (latest/default version). Adjust name/version as needed.
    ds = sds.Dataset(session, database="SCRATCH", schema="SCARMODY", name="TRAINING_FROM_SPINE_CR_POC").select_version("v1")
    df = ds.read.to_snowpark_dataframe()

    # Random sample of rows
    sample_size = 1000
    sample_df = df.sort(F_random()).limit(sample_size)

    print("Columns:")
    print(sample_df.columns)
    
    print("\nFirst 3 rows:")
    sample_df.limit(3).show()

    session.close()


