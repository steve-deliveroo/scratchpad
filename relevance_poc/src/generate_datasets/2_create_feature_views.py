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
            refresh_freq=None,    # External FV: https://docs.snowflake.com/en/developer-guide/snowflake-ml/feature-store/feature-views#creating-an-external-feature-view
            desc=f"External FV for {fv_name}",
            overwrite=True, # For ease of use in POC
        )
        return fs.register_feature_view(fv, version=version)


if __name__ == "__main__":
    session = create_session()

    fs = FeatureStore(
        session=session,
        database="SCRATCH",
        name="SCARMODY",
        default_warehouse=session.get_current_warehouse(),
        creation_mode=CreationMode.FAIL_IF_NOT_EXIST,
    )

    user_features_table = "PRODUCTION.MERCH_ALGOS.TRAINING_DATA_USER_FEATURES_CV"
    df = session.table(user_features_table)

    # Load the entities we need, already registered
    request = Entity("REQUEST_INT", join_keys=["REQUEST_INT_ID"]) 
    restaurant = Entity("RESTAURANT", join_keys=["RESTAURANT_ID"])  
    user = Entity("USER", join_keys=["USER_ID"])  
    global_brand = Entity("GLOBAL_BRAND", join_keys=["SF_GLOBAL_BRAND_ID"])  


    # 1. SF_GLOBAL_BRAND_ORDERS
    # --------------------------------
    
    brand_orders_table = "PRODUCTION.MERCH_ALGOS.SF_GLOBAL_BRAND_ORDERS"
    df_brand = session.table(brand_orders_table)
    df_brand = df_brand.with_column(
        "USER_ORDERED_FROM_GLOBAL_BRAND",
        when(coalesce(col("PRIOR_GLOBAL_ORDER_6MTHS_CNT"), lit(0)) > lit(0), lit(1)).otherwise(lit(0))
    )
    
    fv_brand = get_or_create_feature_view(
        fs,
        fv_name="SF_GLOBAL_BRAND_ORDERS",
        feature_df=df_brand,
        entities=[user, global_brand],
        timestamp_col="START_DATE",
        version="v1",
    )
    print(f"Feature view ready: {fv_brand.name}")


    # 2. CLICK_CONV_RATES_RX
    # --------------------------------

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
        version="v1",
    )

    print(f"Feature view ready: {fv_cvr.name}")
    
    session.close()


