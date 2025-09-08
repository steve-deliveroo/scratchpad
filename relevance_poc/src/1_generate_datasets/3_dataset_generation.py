import os

from snowflake.ml.feature_store import FeatureStore, CreationMode, Entity
from utils.connection import create_session
from snowflake.ml.dataset import dataset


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

    SINGLE_DAY = True

    if SINGLE_DAY:
    # Spine: training_data_cv (filter to a small window)
        spine = (
                session.table("PRODUCTION.MERCH_ALGOS.TRAINING_DATA_CV")
                .filter("DATE_KEY = '2025-08-31'")
            )
    else:
        # One week window
        spine = (
            session.table("PRODUCTION.MERCH_ALGOS.TRAINING_DATA_CV")
            .filter("DATE_KEY >= '2025-08-31' AND DATE_KEY < '2025-09-07'")
        )

    spine_columns = [
        "DATE_KEY",              # timestamp for PIT
        "COLLECTION_VIEW_ID",    # join key for CVR FV
        "USER_ID",               # join key for brand FV
        "RESTAURANT_ID",         # join key for CVR FV
        "REQUEST_UUID",        
        "SF_GLOBAL_BRAND_ID",    # join key for brand FV
        "VIEWED_RX_LIST_TIMESTAMP", # join key for CVR FV
        "CONVERTED",             # label
    ]
    spine = spine.select(*spine_columns)

    fv_cvr = fs.get_feature_view(name="CLICK_CONV_RATES_RX", version="v1")
    fv_brand = fs.get_feature_view(name="SF_GLOBAL_BRAND_ORDERS", version="v1")

    DATASET_NAME = "TRAINING_FROM_SPINE_CR_POC"
    DATASET_VERSION = "v1"

    # Check if dataset version exists and delete it
    try:
        existing_dataset = dataset.Dataset(session, database="SCRATCH", schema="SCARMODY", name="TRAINING_FROM_SPINE_CR_POC").select_version("v1")
        print(f"Dataset {DATASET_NAME} version {DATASET_VERSION} already exists, deleting before generating new one")
        existing_dataset.delete_version(DATASET_VERSION)
        print(f"Deleted existing dataset {DATASET_NAME} version {DATASET_VERSION}")
    except:
        print("No existing dataset version to delete, continuing with generation")

    # Generate dataset joining spine to both FVs via PIT
    import time
    t0 = time.time()
    print(f"Generating dataset {DATASET_NAME} version {DATASET_VERSION}")
    dataset = fs.generate_dataset(
        name="TRAINING_FROM_SPINE_CR_POC",
        spine_df=spine,
        features=[fv_cvr, fv_brand],
        spine_timestamp_col="VIEWED_RX_LIST_TIMESTAMP",
        spine_label_cols=["CONVERTED"],
        version="v1",
        include_feature_view_timestamp_col=False,
         # exclude timestamp columns not needed in final dataset
        exclude_columns=["DATE_KEY", "END_DATE", "VIEWED_RX_LIST_TIMESTAMP"]  
    )

    took = time.time() - t0
    print(f"Dataset {DATASET_NAME} version {DATASET_VERSION} created successfully")
    print(f"Dataset created in {took:.2f}s")
    session.close()
