import time

from utils.connection import create_session
from snowflake.ml.dataset import dataset as sds
from snowflake.snowpark.functions import col, lit, abs as s_abs


# This test targets the dataset built by dataset_generation_2.py and verifies that
# the FeatureView-added columns (dataset minus spine columns) match the final
# training table's columns/types for the same day.

DATASET_NAME = "TRAINING_FROM_SPINE_CR_POC"
DATASET_DB = "SCRATCH"
DATASET_SCHEMA = "SCARMODY"
DATASET_VERSION = "v3"

SOURCE_TABLE = "PRODUCTION.MERCH_ALGOS.TRAINING_DATA_TABLE_NAME_CV"

SPINE_COLS = [
    "DATE_KEY",              # timestamp for PIT
    "USER_ID",               # join key for brand FV
    "RESTAURANT_ID",         # join key for CVR FV
    "SF_GLOBAL_BRAND_ID",    # join key for brand FV
    "CONVERTED",             # label
]


def load_context(session):
    ds = sds.Dataset(session, database=DATASET_DB, schema=DATASET_SCHEMA, name=DATASET_NAME).select_version(DATASET_VERSION)
    ds_df = ds.read.to_snowpark_dataframe()
    ds_day = ds_df.select_expr("MAX(DATE_KEY)").collect()[0][0]
    src_df = session.table(SOURCE_TABLE).filter(col("DATE_KEY") == lit(ds_day))
    return ds_df, src_df, ds_day


def test_counts(ds_df, src_df, ds_day) -> None:
    ds_count = ds_df.count()
    src_count = src_df.count()
    print(f"Target day: {ds_day}")
    print(f"Dataset rows: {ds_count}")
    print(f"Source rows:  {src_count}")
    diff = ds_count - src_count
    pct = (diff / src_count) if src_count else 0.0
    print(f"DF Len % Diff: {diff} ({pct:.4%})")


def test_feature_columns_presence(ds_df, src_df, expected_cols) -> None:
    ds_cols = {f.name.upper() for f in ds_df.schema.fields}
    src_cols = {f.name.upper() for f in src_df.schema.fields}
    exp = [c.upper() for c in expected_cols]

    missing_in_ds = sorted([c for c in exp if c not in ds_cols])
    missing_in_src = sorted([c for c in exp if c not in src_cols])

    print(f"Expected FV columns missing in dataset: {missing_in_ds}")
    print(f"Expected FV columns missing in source:  {missing_in_src}")


def test_feature_values_equal(ds_df, src_df, expected_cols) -> None:
    # Prefer a strong join if REQUEST_UUID exists
    preferred_keys = ["DATE_KEY", "REQUEST_INT_ID", "RESTAURANT_ID"]
    ds_fields = {f.name.upper() for f in ds_df.schema.fields}
    src_fields = {f.name.upper() for f in src_df.schema.fields}
    if all(k in ds_fields and k in src_fields for k in preferred_keys):
        join_keys = preferred_keys
    else:
        # Include REQUEST_UUID if available, otherwise fall back to broader keys
        alt_keys = ["DATE_KEY", "REQUEST_UUID", "RESTAURANT_ID", "USER_ID", "SF_GLOBAL_BRAND_ID"]
        join_keys = [k for k in alt_keys if k in ds_fields and k in src_fields]

    # Keep only columns present in both sides
    exp = [c.upper() for c in expected_cols if c.upper() in ds_fields and c.upper() in src_fields]
    if not exp:
        print("No expected FV columns present on both sides; skipping value equality test")
        return

    # Build selected frames with aliases to avoid duplicate column names
    left_select = [col(k) for k in join_keys] + [col(c).alias(f"DS_{c}") for c in exp]
    right_select = [col(k) for k in join_keys] + [col(c).alias(f"SRC_{c}") for c in exp]
    left = ds_df.select(*left_select)
    right = src_df.select(*right_select)

    # Optional sampling to keep runtime bounded
    try:
        left = left.sample(0.001, seed=42)
    except Exception:
        pass

    # Single boolean join condition
    cond = None
    for k in join_keys:
        kcond = left[k] == right[k]
        cond = kcond if cond is None else (cond & kcond)
    joined = left.join(right, on=cond, join_type="inner")

    mismatches = []
    eps = 1e-6
    for c in exp:
        lcol = joined[f"DS_{c}"]
        rcol = joined[f"SRC_{c}"]
        both_null = lcol.is_null() & rcol.is_null()
        equal_str = lcol.cast("string") == rcol.cast("string")
        approx_equal = s_abs(lcol.cast("double") - rcol.cast("double")) <= lit(eps)
        equal_expr = both_null | equal_str | approx_equal
        neq_count = joined.filter(~equal_expr).limit(1).count()
        if neq_count > 0:
            mismatches.append(c)

    if mismatches:
        print(f"Value mismatches detected (sampled) for columns: {mismatches}")
    else:
        print("Value equality holds (within tolerance) for expected FV columns on sampled rows")


if __name__ == "__main__":
    s = create_session()
    t0 = time.time()
    ds_df, src_df, ds_day = load_context(s)
    test_counts(ds_df, src_df, ds_day)
    print("== Expected FV column presence ==")
    expected_cols = [
        # From CLICK_CONV_RATES_RX (present in final table)
        "RX_COUNT_CLICKS_28DAYS",
        "RX_COUNT_CONVERSIONS_28DAYS",
        "RX_CLICK_RATE_28DAYS",
        "RX_CONVERSION_RATE_28DAYS",
        # From SF_GLOBAL_BRAND_ORDERS (derived flag in final table)
        "USER_ORDERED_FROM_GLOBAL_BRAND",
    ]
    test_feature_columns_presence(ds_df, src_df, expected_cols)
    print("== Expected FV value equality (sampled) ==")
    test_feature_values_equal(ds_df, src_df, expected_cols)
    print(f"Completed in {time.time() - t0:.2f}s")
    s.close()


