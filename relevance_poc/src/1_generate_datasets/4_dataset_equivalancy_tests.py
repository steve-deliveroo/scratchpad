import time

from utils.connection import create_session
from snowflake.ml.dataset import dataset
from snowflake.snowpark.functions import col, lit, abs as s_abs, avg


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
    dataset_day = dataset_df.select_expr("MAX(DATE_KEY)").collect()[0][0]
    master_train_table_df = session.table(SOURCE_TABLE).filter(col("DATE_KEY") == lit(dataset_day))
    return dataset_df, master_train_table_df, dataset_day


def test_counts(dataset_df, master_train_df, dataset_day) -> None:
    """
    Test that the number of rows in the generated dataset and the master train table are the same
        and measures the percentage difference
    """
    dataset_count = dataset_df.count()
    src_count = master_train_df.count()
    print(f"Target day: {dataset_day}")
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
    # Prefer a strong join if REQUEST_UUID exists
    composite_sample_key = ["DATE_KEY", "REQUEST_UUID", "RESTAURANT_ID"]

    # sample 1000 rows from the dataset at composite_sample_key level
    sample_keys_df = dataset_df.select(*composite_sample_key).distinct().limit(1000)

    # filter the dataset and master_train_df to the sample_keys
    dataset_df_sampled = dataset_df.join(sample_keys_df, composite_sample_key, "inner")
    master_train_df_sampled = master_train_df.join(sample_keys_df, composite_sample_key, "inner")

    # Compare the values in the FV columns by joining and computing differences
    # Join the sampled datasets on the composite key to compare feature values
    comparison_df = dataset_df_sampled.select(*composite_sample_key, *feature_view_cols).alias("ds") \
        .join(master_train_df_sampled.select(*composite_sample_key, *feature_view_cols).alias("src"), 
              composite_sample_key, "inner")
    
    # Calculate absolute differences for each feature column
    diff_exprs = []
    for col_name in feature_view_cols:
        ds_col = col(f"ds.{col_name}")
        src_col = col(f"src.{col_name}")
        diff_expr = s_abs(ds_col - src_col).alias(f"diff_{col_name}")
        diff_exprs.append(diff_expr)
    
    # Select the differences and compute averages
    diff_df = comparison_df.select(*diff_exprs)
    
    # Get average differences for each column
    avg_diffs = diff_df.agg(*[avg(col(f"diff_{col_name}")).alias(f"avg_diff_{col_name}") for col_name in feature_view_cols]).collect()[0]
    
    print("Average absolute differences by column:")
    for col_name in feature_view_cols:
        avg_diff = avg_diffs[f"avg_diff_{col_name}"]
        print(f"  {col_name}: {avg_diff}")



if __name__ == "__main__":
    s = create_session()
    t0 = time.time()
    dataset_df, master_train_df, dataset_day = load_datasets(s)

    print("== Are the dataset and master train table the same size? ==")
    test_counts(dataset_df, master_train_df, dataset_day)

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


