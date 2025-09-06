from __future__ import annotations

import argparse
from typing import List

from snowflake.snowpark import Session
from snowflake.snowpark import functions as F
from utils.connection import create_session


def extract_train_set(
    session: Session,
    start_date: str,
    end_date: str,
    table_name: str,
    num_sessions_to_extract: int,
    source_table: str = "SCRATCH.SCARMODY.TRAINING_FROM_FS_POC$V12",
) -> None:
    source = session.table(source_table)

    cbm = (
        F.when(F.col("CBM_VALUE_SEGMENT") == F.lit("01.Top"), F.lit("Top"))
        .when(F.col("CBM_VALUE_SEGMENT") == F.lit("02.Good"), F.lit("Good"))
        .when(F.col("CBM_VALUE_SEGMENT") == F.lit("03.Lower Value"), F.lit("LowerValue"))
        .when(F.col("CBM_VALUE_SEGMENT") == F.lit("04.Disengaged"), F.lit("Disengaged"))
        .when(F.col("CBM_VALUE_SEGMENT") == F.lit("05.Churned"), F.lit("Churned"))
        .when(F.col("CBM_VALUE_SEGMENT") == F.lit("06.Dormant"), F.lit("Dormant"))
        .when(F.col("CBM_VALUE_SEGMENT") == F.lit("07.Recently Acquired"), F.lit("RecentlyAcquired"))
        .when(F.col("CBM_VALUE_SEGMENT") == F.lit("08.Unclassified"), F.lit("Unclassified"))
        .otherwise(F.lit("Unclassified"))
        .alias("CBM_VALUE_SEGMENT")
    )

    rseg = (
        F.when(F.col("RESTAURANT_SEGMENT") == F.lit("0. ODC"), F.lit("ODC"))
        .when(F.col("RESTAURANT_SEGMENT") == F.lit("1. G7"), F.lit("G7"))
        .when(F.col("RESTAURANT_SEGMENT") == F.lit("2. Market Champion"), F.lit("MarketChampion"))
        .when(F.col("RESTAURANT_SEGMENT") == F.lit("3. Enterprise Gold"), F.lit("EnterpriseGold"))
        .when(F.col("RESTAURANT_SEGMENT") == F.lit("4. Enterprise Silver"), F.lit("EnterpriseSilver"))
        .when(F.col("RESTAURANT_SEGMENT") == F.lit("5. Local Gold"), F.lit("LocalGold"))
        .when(F.col("RESTAURANT_SEGMENT") == F.lit("6. Local Silver"), F.lit("LocalSilver"))
        .when(F.col("RESTAURANT_SEGMENT") == F.lit("7. Local Bronze"), F.lit("LocalBronze"))
        .when(F.col("RESTAURANT_SEGMENT") == F.lit("8. Newly Activated"), F.lit("NewlyActivated"))
        .otherwise(F.lit("NewlyActivated"))
        .alias("RESTAURANT_SEGMENT")
    )

    odc = (
        F.when(F.col("ODC_SUB_SEGMENT").is_null(), F.lit(""))
        .when(
            F.col("ODC_SUB_SEGMENT").in_(
                [
                    "PharmacyFood&Bev",
                    "PharmacyOnly",
                    "Florist",
                    "Wellness",
                    "Petcare",
                    "Beauty&PersonalCare",
                    "SupermarketSmallStore",
                    "KeyBrands",
                    "SupermarketLargeStore",
                    "DarkStores",
                    "OffLicence/Newsagent/Minimart",
                    "Fuel",
                    "Bakery&Patisserie",
                    "Confectionary",
                    "Deli",
                    "Alcohol",
                    "IceCream",
                    "Butcher",
                ]
            ),
            F.col("ODC_SUB_SEGMENT"),
        )
        .otherwise(F.lit("Other"))
        .alias("ODC_SUB_SEGMENT")
    )

    ma_full_data = source.select(
        F.col("SESSION_ID"),
        F.col("REQUEST_UUID"),
        F.col("USER_ID"),
        F.col("COMBINED_ID"),
        F.col("VIEWED_RX_LIST_TIMESTAMP"),
        F.col("LOCAL_HOD"),
        F.coalesce(F.col("PROP_ORDERS_HOD"), F.lit(-1.0)).alias("PROP_ORDERS_HOD"),
        F.col("RESTAURANT_ID"),
        F.col("RESTAURANT_COMPANY_ID"),
        F.col("DATE_KEY"),
        F.col("CONVERTED"),
        F.col("RNK_EOD"),
        F.col("HAD_ANY_OFFER").cast("int").alias("HAD_ANY_OFFER"),
        F.col("ETA"),
        F.col("LIST_POSITION"),
        F.col("HAS_ORDERED_FROM_RX_PREV_LAST_6_MNTHS").cast("int").alias("HAS_ORDERED_FROM_RX_PREV_LAST_6_MNTHS"),
        F.col("LAST_ORDERED_RANK"),
        F.col("PRIOR_RESTO_ORDER_6MNTHS_CNT"),
        F.col("PRIOR_RESTO_ORDER_3MNTHS_CNT"),
        F.col("PRIOR_RESTO_ORDER_1MNTHS_CNT"),
        F.col("PRIOR_RESTO_ORDER_14DAYS_CNT"),
        F.col("PRIOR_RESTO_ORDER_7DAYS_CNT"),
        F.col("BREAKFAST_PRIOR_RESTO_ORDER_6MNTHS_CNT"),
        F.col("LUNCH_PRIOR_RESTO_ORDER_6MNTHS_CNT"),
        F.col("DINNER_PRIOR_RESTO_ORDER_6MNTHS_CNT"),
        F.col("TOTAL_DELIVERED_LAST_30_DAYS_WITH_ORDERS").alias("TOTAL_DELIVERED_30_DAYS"),
        F.col("CONVERTED_AT_LIST_POSITION_WITHIN_REQUEST"),
        F.coalesce(F.col("USER_RATED_RESTAURANT_ABOVE_4").cast("int"), F.lit(-1)).alias("USER_RATED_RESTAURANT_ABOVE_4"),
        F.coalesce(F.col("RESTAURANT_PROPORTION_POSITIVE_REVIEW_TAGS"), F.lit(-1.0)).alias("RESTAURANT_PROPORTION_POSITIVE_REVIEW_TAGS"),
        F.coalesce(F.col("NUM_USER_ORDERS_FROM_RX_SEGMENT"), F.lit(-1.0)).alias("USER_RESTAURANT_SEGMENT_ORDERS_180D"),
        F.coalesce(F.col("USER_ORDERED_FROM_GLOBAL_BRAND").cast("int"), F.lit(1)).alias("USER_ORDERED_FROM_GLOBAL_BRAND"),
        F.coalesce(F.col("USER_CUISINE_PROP_ORDERS"), F.lit(-1.0)).alias("USER_CUISINE_PROP_ORDERS"),
        F.coalesce(F.col("USER_ORDERS_BY_FULFILLMENT_180D"), F.lit(-1.0)).alias("USER_ORDERS_BY_FULFILLMENT_180D"),
        F.col("RESTAURANT_SPONSORED_ELIGIBLE").cast("int").alias("RESTAURANT_SPONSORED_ELIGIBLE"),
        cbm,
        rseg,
        F.round(F.col("DAILY_RATING"), 2).alias("DAILY_RATING"),
        F.coalesce(F.col("PRIOR_RESTO_VIEW_NO_ORDER_6MNTHS_CNT"), F.lit(0)).alias("PRIOR_RESTO_VIEW_NO_ORDER_6MNTHS_CNT"),
        F.coalesce(F.col("PRIOR_RESTO_VIEW_NO_ORDER_3MNTHS_CNT"), F.lit(0)).alias("PRIOR_RESTO_VIEW_NO_ORDER_3MNTHS_CNT"),
        F.coalesce(F.col("PRIOR_RESTO_VIEW_NO_ORDER_1MNTHS_CNT"), F.lit(0)).alias("PRIOR_RESTO_VIEW_NO_ORDER_1MNTHS_CNT"),
        F.coalesce(F.col("PRIOR_RESTO_VIEW_NO_ORDER_14DAYS_CNT"), F.lit(0)).alias("PRIOR_RESTO_VIEW_NO_ORDER_14DAYS_CNT"),
        F.coalesce(F.col("PRIOR_RESTO_VIEW_NO_ORDER_7DAYS_CNT"), F.lit(0)).alias("PRIOR_RESTO_VIEW_NO_ORDER_7DAYS_CNT"),
        F.coalesce(F.col("RESTAURANT_DELIVERY_FEE_GBP"), F.lit(-1.0)).alias("RESTAURANT_DELIVERY_FEE_GBP"),
        F.col("RESTAURANT_AVG_ITEM_PRICE").alias("RESTAURANT_AVG_ITEM_PRICE_DBT"),
        F.coalesce(F.col("USER_AVG_ITEM_PRICE"), F.lit(-1.0)).alias("USER_AVG_ITEM_PRICE_DBT"),
        F.coalesce(F.col("USER_AOV"), F.lit(-1.0)).alias("USER_AOV_DBT"),
        F.col("RESTAURANT_AOV").alias("RESTAURANT_AOV_DBT"),
        (F.length(F.col("SUBSCRIPTION_DRN_ID")) == 0).cast("int").alias("NON_PLUS_CUSTOMER"),
        F.coalesce(F.col("DISTANCE"), F.lit(-1.0)).alias("DISTANCE"),
        F.col("COUNTRY_ID"),
        F.col("COLLECTION_VIEW_ID").alias("COLLECTION_ID"),
        F.col("RX_CV_CONVERSION_RATE_28DAYS"),
        F.col("USER_CV_CONVERSION_RATE_28DAYS"),
        F.col("RX_CONVERSION_RATE_28DAYS"),
        F.col("USER_CONVERSION_RATE_28DAYS"),
        F.col("RX_CV_CLICK_RATE_28DAYS"),
        F.col("USER_CV_CLICK_RATE_28DAYS"),
        F.col("RX_CLICK_RATE_28DAYS"),
        F.col("USER_CLICK_RATE_28DAYS"),
        F.col("RX_CV_COUNT_CLICKS_28DAYS"),
        F.col("USER_CV_COUNT_CLICKS_28DAYS"),
        F.col("RX_COUNT_CLICKS_28DAYS"),
        F.col("USER_COUNT_CLICKS_28DAYS"),
        F.col("RX_CV_COUNT_CONVERSIONS_28DAYS"),
        F.col("USER_CV_COUNT_CONVERSIONS_28DAYS"),
        F.col("RX_COUNT_CONVERSIONS_28DAYS"),
        F.col("USER_COUNT_CONVERSIONS_28DAYS"),
        F.coalesce(F.col("EOD_RANGE_START"), F.lit(-1)).alias("EOD_RANGE_START"),
        F.coalesce(F.col("EOD_RANGE_END"), F.lit(-1)).alias("EOD_RANGE_END"),
        F.coalesce(F.col("RESTAURANT_CITY_ID").cast("int"), F.lit(-1)).alias("RESTAURANT_CITY_ID"),
        F.col("PRIOR_RESTO_DAYS_SINCE_LAST_ORDER"),
        F.col("USER_TOTAL_ORDERS_6MNTHS_CNT"),
        F.col("USER_DINNER_ORDERS_6MNTHS_CNT"),
        F.col("USER_LUNCH_ORDERS_6MNTHS_CNT"),
        F.col("USER_BREAKFAST_ORDERS_6MNTHS_CNT"),
        F.col("USER_DAYS_SINCE_LAST_ORDER"),
        F.col("USER_ORDERED_RXS_6MNTHS_CNT"),
        F.col("USER_TENURE"),
        F.col("USER_VIEW_NO_ORDER_6MTHS_CNT"),
        odc,
    )

    ma_full_data = (
        ma_full_data
        .where((F.col("DATE_KEY") >= F.lit(start_date)) & (F.col("DATE_KEY") <= F.lit(end_date)))
        .where(~F.col("DATE_KEY").in_([F.lit("2024-12-25"), F.lit("2024-12-31")]))
        .where(F.col("USER_ID").is_not_null() & (F.col("NEW_CUSTOMER_FLAG") == F.lit(False)))
        .where(F.col("STATUS") == F.lit("DELIVERED"))
        .where(F.col("CONVERTED_AT_LIST_POSITION_WITHIN_REQUEST") <= F.lit(100))
        .where(F.col("MAX_LIST_POSITION_WITHIN_REQUEST") <= F.lit(345))
        .where(~F.col("FOR_CALIBRATION"))
        .where(F.col("IS_ORDER_SESSION"))
        .where(F.col("COUNTRY_ID") != F.lit(12))
    )

    session_sample = (
        ma_full_data.select(F.col("SESSION_ID"))
        .where(F.col("SESSION_ID").is_not_null())
        .distinct()
        .sort(F.random())
        .limit(num_sessions_to_extract)
    )

    result_df = ma_full_data.join(session_sample, ["SESSION_ID"], "inner")

    result_df.write.save_as_table(table_name, mode="overwrite", table_type="temporary")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract training set to a temporary table using Snowpark.")
    parser.add_argument("--start-date", required=True)
    parser.add_argument("--end-date", required=True)
    parser.add_argument("--table-name", required=True)
    parser.add_argument("--num-sessions", type=int, required=True)
    parser.add_argument("--source-table", default="SCRATCH.SCARMODY.TRAINING_FROM_FS_POC$V12")
    args = parser.parse_args()

    session = create_session()
    try:
        extract_train_set(
            session=session,
            start_date=args.start_date,
            end_date=args.end_date,
            table_name=args.table_name,
            num_sessions_to_extract=args.num_sessions,
            source_table=args.source_table,
        )
        print(f"Created TEMP table {args.table_name}")
    finally:
        session.close()
