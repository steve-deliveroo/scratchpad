from utils.connection import create_session
from snowflake.ml.feature_store import FeatureStore, CreationMode, Entity


def register_if_missing(fs: FeatureStore, entity: Entity) -> None:
    try:
        # Check if entity already exists
        existing = fs.get_entity(entity.name)
        print(f"Entity {entity.name} already exists, skipping")
    except:
        # Entity doesn't exist, register it
        fs.register_entity(entity)
        print(f"Registered entity: {entity.name}")


if __name__ == "__main__":
    session = create_session()

    fs = FeatureStore(
        session=session,
        database="SCRATCH",
        name="SCARMODY",
        default_warehouse=session.get_current_warehouse(),
        creation_mode=CreationMode.FAIL_IF_NOT_EXIST,
    )

    request_entity = Entity("REQUEST_INT", join_keys=["REQUEST_INT_ID"], desc="Request hash id entity")
    restaurant_entity = Entity("RESTAURANT", join_keys=["RESTAURANT_ID"], desc="Restaurant entity")
    user_entity = Entity("USER", join_keys=["USER_ID"], desc="User entity")
    global_brand_entity = Entity("GLOBAL_BRAND", join_keys=["SF_GLOBAL_BRAND_ID"], desc="Global brand entity")

    for ent in [request_entity, restaurant_entity, user_entity, global_brand_entity]:
        register_if_missing(fs, ent)

    session.close()
