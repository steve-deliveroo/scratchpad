from snowflake.snowpark import Session
from snowflake.snowpark import functions as F
from utils.connection import create_session


def extract_train_set(
    session: Session,
    source_table: str = "SCRATCH.SCARMODY.TRAINING_FROM_SPINE_CR_POC$V1",
) -> None:
    source = session.table(source_table)


    # Extract only the features from our feature views + spine columns
    ma_full_data = source.select(
        # Spine/key columns
        F.col("DATE_KEY"),
        F.col("REQUEST_UUID"),
        F.col("USER_ID"),
        F.col("RESTAURANT_ID"),
        F.col("SF_GLOBAL_BRAND_ID"),
        F.col("CONVERTED"),  # label
        
        # Features from CLICK_CONV_RATES_RX feature view
        F.col("RX_COUNT_CLICKS_28DAYS"),
        F.col("RX_COUNT_CONVERSIONS_28DAYS"),
        F.col("RX_CLICK_RATE_28DAYS"),
        F.col("RX_CONVERSION_RATE_28DAYS"),
        
        # Features from SF_GLOBAL_BRAND_ORDERS feature view
        F.coalesce(F.col("USER_ORDERED_FROM_GLOBAL_BRAND").cast("int"), F.lit(0)).alias("USER_ORDERED_FROM_GLOBAL_BRAND"),
    )

    # Show columns and first 3 rows
    print("Columns:")
    print(ma_full_data.columns)
    
    print("\nFirst 3 rows:")
    ma_full_data.limit(3).collect().show()


if __name__ == "__main__":
    session = create_session()
    try:
        extract_train_set(session=session)
    finally:
        session.close()
