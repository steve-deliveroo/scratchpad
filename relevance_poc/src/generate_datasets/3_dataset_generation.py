import os

from snowflake.ml.feature_store import FeatureStore, FeatureView, CreationMode, Entity
from utils.connection import create_session


if __name__ == "__main__":

    session = create_session()

    fs = FeatureStore(
        session=session,
        database="SCRATCH",
        name="SCARMODY", 
        default_warehouse=session.get_current_warehouse(),
        creation_mode=CreationMode.FAIL_IF_NOT_EXIST
    )

    # Increase statement timeout for larger joins
    session.sql("ALTER SESSION SET STATEMENT_TIMEOUT_IN_SECONDS = 1200").collect()

    # Spine: training_data_cv (filter to a small window)
    #spine = (
    #    session.table("PRODUCTION.MERCH_ALGOS.TRAINING_DATA_CV")
    #    .filter("DATE_KEY = DATEADD('day', -7, CURRENT_DATE())")
    #)

    spine = (
        session.table("PRODUCTION.MERCH_ALGOS.TRAINING_DATA_CV")
        .filter("DATE_KEY >= DATEADD('day', -7, CURRENT_DATE()) AND DATE_KEY < CURRENT_DATE()")
    )

    spine_columns = [
        "DATE_KEY",              # timestamp for PIT
        "COLLECTION_VIEW_ID",    # join key for CVR FV
        "USER_ID",               # join key for brand FV
        "RESTAURANT_ID",         # join key for CVR FV
        "REQUEST_UUID",        
        "SF_GLOBAL_BRAND_ID",    # join key for brand FV
        "CONVERTED",             # label
    ]
    spine = spine.select(*spine_columns)

    fv_cvr = fs.get_feature_view(name="CLICK_CONV_RATES_RX", version="v2")
    fv_brand = fs.get_feature_view(name="SF_GLOBAL_BRAND_ORDERS", version="v2")

 

    # Generate dataset (materialized table) joining spine to both FVs via PIT
    import time
    t0 = time.time()
    dataset = fs.generate_dataset(
        name="TRAINING_FROM_SPINE_CR_POC",
        spine_df=spine,
        features=[fv_cvr, fv_brand],
        spine_timestamp_col="DATE_KEY",
        spine_label_cols=["CONVERTED"],
        version="v5_week",
    )

    took = time.time() - t0
    print(f"Dataset created in {took:.2f}s")
    session.close()
