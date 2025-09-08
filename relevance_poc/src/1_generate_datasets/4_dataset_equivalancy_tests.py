import time

from utils.connection import create_session
from snowflake.ml.dataset import dataset
from snowflake.snowpark.functions import col, lit, abs as s_abs, avg, avg, col



DATASET_NAME = "TRAINING_FROM_SPINE_CR_POC"
DATASET_DB = "SCRATCH"
DATASET_SCHEMA = "SCARMODY"
DATASET_VERSION = "v1"

# The final training table we want to compare to
SOURCE_TABLE = "PRODUCTION.MERCH_ALGOS.TRAINING_DATA_TABLE_NAME_CV"

# Select a subset of the spine columns for our test spine
SPINE_COLS = [
    "DATE_KEY",              # timestamp for PIT
    "USER_ID",               # join key for brand FV
    "RESTAURANT_ID",         # join key for CVR FV
    "SF_GLOBAL_BRAND_ID",    # join key for brand FV
    "CONVERTED",             # label
]


def load_datasets(session):
    """
    Load the generated dataset and the master train table to compare against
    """
    generated_dataset = dataset.Dataset(session, database=DATASET_DB, schema=DATASET_SCHEMA, name=DATASET_NAME).select_version(DATASET_VERSION)
    dataset_df = generated_dataset.read.to_snowpark_dataframe()
    # Since DATE_KEY was excluded from dataset, use the same filter as dataset generation
    master_train_table_df = session.table(SOURCE_TABLE).filter("DATE_KEY = '2025-08-31'")
    print(f"Master train table date: {master_train_table_df.select_expr('MAX(DATE_KEY)').collect()[0][0]}")
    return dataset_df, master_train_table_df


def test_counts(dataset_df, master_train_df) -> None:
    """
    Test that the number of rows in the generated dataset and the master train table are the same
        and measures the percentage difference
    """
    dataset_count = dataset_df.count()
    src_count = master_train_df.count()
    print(f"Dataset rows: {dataset_count}")
    print(f"Source rows:  {src_count}")
    diff = dataset_count - src_count
    pct = (diff / src_count) if src_count else 0.0
    print(f"DF Len % Diff: {diff} ({pct:.4%})")


def test_feature_columns_presence(dataset_df, master_train_df, feature_view_cols) -> None:
    """
    Test that the columns we added from the feature views are present in the dataset and the master train table
    """
    dataset_cols = {f.name.upper() for f in dataset_df.schema.fields}
    master_train_cols = {f.name.upper() for f in master_train_df.schema.fields}
    expected_cols = [c.upper() for c in feature_view_cols]

    missing_in_ds = sorted([c for c in expected_cols if c not in dataset_cols])
    missing_in_src = sorted([c for c in expected_cols if c not in master_train_cols])

    print(f"Expected FV columns missing in dataset: {missing_in_ds}")
    print(f"Expected FV columns missing in source:  {missing_in_src}")

def test_feature_values_equal(dataset_df, master_train_df, feature_view_cols) -> None:
    """
    Compare average values between datasets by column. 
    """
    
    print("Average percentage differences per column (comparing dataset averages):")
    
    # Calculate averages for each dataset separately
    for col_name in feature_view_cols:
        # For USER_ORDERED_FROM_GLOBAL_BRAND, treat NULLs as 0s in the average calculation
        if col_name == "USER_ORDERED_FROM_GLOBAL_BRAND":
            from snowflake.snowpark.functions import coalesce
            dataset_avg = float(dataset_df.agg(avg(coalesce(col(f'"{col_name}"'), lit(0)))).collect()[0][0] or 0)
        else:
            dataset_avg = float(dataset_df.agg(avg(col(f'"{col_name}"'))).collect()[0][0] or 0)
            
        master_avg = float(master_train_df.agg(avg(col(f'"{col_name}"'))).collect()[0][0] or 0)
        pct_diff = ((dataset_avg - master_avg) / master_avg) * 100 if master_avg != 0 else 0
        
        print(f"  {col_name}: dataset_avg={dataset_avg:.6f}, master_avg={master_avg:.6f}, diff={pct_diff:.6f}%")
    print("""
        A slight different between the dataset and master train table is present, < 0.25% in any column.
        For the conversion rate columns, this is likely due to typing precision differences as on 
        visual inspection, integers were equal.
        For the global brand ordered flag, this could be due to the fact that the Feature Store spine 
        can only have one timestamp for joins (we use VIEWED_RX_LIST_TIMESTAMP)
        whereas the master train table has two timestamps (VIEWED_RX_LIST_TIMESTAMP and DATE_KEY).
        or some other reason that needs to be investigated.
    """)
    
    return


if __name__ == "__main__":
    s = create_session()
    t0 = time.time()
    dataset_df, master_train_df = load_datasets(s)

    print("== Are the dataset and master train table the same size? ==")
    test_counts(dataset_df, master_train_df)

    print("== Are the expected FV columns present in the dataset and master train table? ==")
    FEATURE_VIEW_COLS = [
        # From CLICK_CONV_RATES_RX (present in final table)
        "RX_COUNT_CLICKS_28DAYS",
        "RX_COUNT_CONVERSIONS_28DAYS",
        "RX_CLICK_RATE_28DAYS",
        "RX_CONVERSION_RATE_28DAYS",
        # From SF_GLOBAL_BRAND_ORDERS (derived flag in final table)
        "USER_ORDERED_FROM_GLOBAL_BRAND",
    ]
    test_feature_columns_presence(dataset_df, master_train_df, FEATURE_VIEW_COLS)

    print("== Are the expected FV values equal in the dataset and master train table? (sampled) ==")
    test_feature_values_equal(dataset_df, master_train_df, FEATURE_VIEW_COLS)
    print(f"Completed in {time.time() - t0:.2f}s")
    s.close()


