import time

from utils.connection import create_session
from snowflake.ml.dataset import dataset as sds
from snowflake.snowpark.functions import col, lit


DATASET_NAME = "TRAINING_FROM_SPINE_CR_POC"
DATASET_DB = "SCRATCH"
DATASET_SCHEMA = "SCARMODY"
DATASET_VERSION = "v1"

SOURCE_TABLE = "PRODUCTION.MERCH_ALGOS.TRAINING_DATA_TABLE_NAME_CV"

# Columns to compare
COMPARE_COLS = [
    "DATE_KEY", "USER_ID", "RESTAURANT_ID", "REQUEST_UUID",
    "RX_COUNT_CLICKS_28DAYS",
    "RX_COUNT_CONVERSIONS_28DAYS", 
    "RX_CLICK_RATE_28DAYS",
    "RX_CONVERSION_RATE_28DAYS",
    "USER_ORDERED_FROM_GLOBAL_BRAND"
]


if __name__ == "__main__":
    s = create_session()
    t0 = time.time()

    # Load dataset and source
    ds = sds.Dataset(s, database=DATASET_DB, schema=DATASET_SCHEMA, name=DATASET_NAME).select_version(DATASET_VERSION)
    ds_df = ds.read.to_snowpark_dataframe()
    ds_day = ds_df.select_expr("MAX(DATE_KEY)").collect()[0][0]
    src_df = s.table(SOURCE_TABLE).filter(col("DATE_KEY") == lit(ds_day))

    # Get N Samples of REQUEST_UUID + RESTAURANT_ID combinations from dataset
    N_SAMPLES = 3
    sample_keys = ds_df.select("REQUEST_UUID", "RESTAURANT_ID").distinct().limit(N_SAMPLES).collect()
    
    print(f"Comparing columns for day {ds_day}")
    print(f"Using {len(sample_keys)} REQUEST_UUID + RESTAURANT_ID combinations")
    print(f"Setup took {time.time() - t0:.2f}s\n")

    # Filter both datasets to the same REQUEST_UUID + RESTAURANT_ID combinations
    ds_filtered = ds_df.filter("FALSE")  # Start with empty
    src_filtered = src_df.filter("FALSE")  # Start with empty
    
    for row in sample_keys:
        condition = (col("REQUEST_UUID") == lit(row["REQUEST_UUID"])) & (col("RESTAURANT_ID") == lit(row["RESTAURANT_ID"]))
        ds_filtered = ds_filtered.union(ds_df.filter(condition))
        src_filtered = src_filtered.union(src_df.filter(condition))

    print("=== DATASET (same REQUEST_UUID + RESTAURANT_ID) ===")
    ds_filtered.select(*COMPARE_COLS).order_by("REQUEST_UUID", "RESTAURANT_ID").show()

    print("\n=== SOURCE (same REQUEST_UUID + RESTAURANT_ID) ===")
    src_filtered.select(*COMPARE_COLS).order_by("REQUEST_UUID", "RESTAURANT_ID").show()

    s.close()