from utils.connection import create_session
from snowflake.ml.feature_store import FeatureStore, CreationMode, FeatureView
from snowflake.ml.feature_store import Entity
from snowflake.snowpark.functions import col, dateadd, lit, coalesce, when

def get_or_create_feature_view(fs: FeatureStore, fv_name: str, feature_df, entities: list[Entity], timestamp_col: str, version: str) -> FeatureView:
    try:
        # Try to fetch existing
        return fs.get_feature_view(name=fv_name, version=version)
    except Exception:
        # Create external FeatureView
        fv = FeatureView(
            name=fv_name,
            entities=entities,
            feature_df=feature_df,
            timestamp_col=timestamp_col,
            refresh_freq=None,  # External FV
            desc=f"External FV for {fv_name}",
        )
        # Register without version for simplicity in POC
        return fs.register_feature_view(fv, version=version, block=True)


if __name__ == "__main__":
    session = create_session()

    # Connect to FS defined in poc.py
    fs = FeatureStore(
        session=session,
        database="SCRATCH",
        name="SCARMODY",
        default_warehouse=session.get_current_warehouse(),
        creation_mode=CreationMode.FAIL_IF_NOT_EXIST,
    )

    # Underlying dbt table (adjust DB/SCHEMA if needed)
    user_features_table = "PRODUCTION.MERCH_ALGOS.TRAINING_DATA_USER_FEATURES_CV"

    df = session.table(user_features_table)

    # Entities: REQUEST_INT + RESTAURANT
    request = Entity("REQUEST_INT", join_keys=["REQUEST_INT_ID"])  # must already exist; no register here
    restaurant = Entity("RESTAURANT", join_keys=["RESTAURANT_ID"])  # ditto

    fv = get_or_create_feature_view(
        fs,
        fv_name="TRAINING_DATA_USER_FEATURES_CV",
        feature_df=df,
        entities=[request, restaurant],
        timestamp_col="DATE_KEY",  # aligns with PIT at day grain
        version="v2",
    )
    print(f"Feature view ready: {fv.name}")

    # Restaurant Feature View (REQUEST_INT + RESTAURANT grain)
    rx_features_table = "PRODUCTION.MERCH_ALGOS.TRAINING_DATA_RX_FEATURES_CV"
    df_rx = session.table(rx_features_table)
    fv_rx = get_or_create_feature_view(
        fs,
        fv_name="TRAINING_DATA_RX_FEATURES_CV",
        feature_df=df_rx,
        entities=[request, restaurant],
        timestamp_col="DATE_KEY",
        version="v2",
    )
    print(f"Feature view ready: {fv_rx.name}")

    # 3. TRAINING_DATA_USER_RX_FEATURES_CV (combined user+rx features at REQUEST_INT+RESTAURANT grain)
    user_rx_table = "PRODUCTION.MERCH_ALGOS.TRAINING_DATA_USER_RX_FEATURES_CV"
    df_user_rx = session.table(user_rx_table)
    fv_user_rx = get_or_create_feature_view(
        fs,
        fv_name="TRAINING_DATA_USER_RX_FEATURES_CV",
        feature_df=df_user_rx,
        entities=[request, restaurant],
        timestamp_col="DATE_KEY",
        version="v2",
    )
    print(f"Feature view ready: {fv_user_rx.name}")

    # 4. SF_GLOBAL_BRAND_ORDERS (user + global brand over time)
    brand_orders_table = "PRODUCTION.MERCH_ALGOS.SF_GLOBAL_BRAND_ORDERS"
    df_brand = session.table(brand_orders_table)
    # Add derived boolean flag: USER_ORDERED_FROM_GLOBAL_BRAND
    df_brand = df_brand.with_column(
        "USER_ORDERED_FROM_GLOBAL_BRAND",
        when(coalesce(col("PRIOR_GLOBAL_ORDER_6MTHS_CNT"), lit(0)) > lit(0), lit(1)).otherwise(lit(0))
    )
    user = Entity("USER", join_keys=["USER_ID"])  # must already exist; no register here
    global_brand = Entity("GLOBAL_BRAND", join_keys=["SF_GLOBAL_BRAND_ID"])  # ditto
    fv_brand = get_or_create_feature_view(
        fs,
        fv_name="SF_GLOBAL_BRAND_ORDERS",
        feature_df=df_brand,
        entities=[user, global_brand],
        timestamp_col="START_DATE",
        version="v2",
    )
    print(f"Feature view ready: {fv_brand.name}")


    # 5. CLICK_CONV_RATES_RX (CVR data with offset for PIT joins)

    cvr_base = session.table("PRODUCTION.MERCH_ALGOS.CLICK_CONV_RATES_RX")
    cvr_with_offset = cvr_base.with_column(
        "EFFECTIVE_DATE_KEY",
        dateadd("day", lit(1), col("DATE_KEY"))
    ).drop("DATE_KEY")

    fv_cvr = get_or_create_feature_view(
        fs,
        fv_name="CLICK_CONV_RATES_RX",
        feature_df=cvr_with_offset,
        entities=[restaurant],
        timestamp_col="EFFECTIVE_DATE_KEY",
        version="v2",
    )

    print(f"Feature view ready: {fv_cvr.name}")
    
    session.close()


