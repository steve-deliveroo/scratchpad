from utils.connection import create_session
from snowflake.ml.dataset import dataset as sds
import tensorflow as tf


def build_tf_dataset(ds, version: str = "v1", batch_size: int = 256):

    feature_cols = [
        # Keep a small set of continuous features for the demo
        "USER_AOV",
        "RESTAURANT_AOV",
        "RX_CLICK_RATE_28DAYS",
        "RX_CONVERSION_RATE_28DAYS",
        "PROP_ORDERS_HOD",
        "RESTAURANT_AVG_ITEM_PRICE",
    ]

    # Filter to numeric-safe columns before conversion to TF dataset
    sp_df = (
        ds.select_version(version)
        .read.to_snowpark_dataframe()
        .select(*(feature_cols + ["CONVERTED"]))
    ).to_tf_dataset(batch_size=batch_size)

    def to_xy(batch):
        # batch is a dict of column->tensor
        y = tf.cast(batch["CONVERTED"], tf.float32)
        cols = []
        for c in feature_cols:
            if c in batch:
                cols.append(tf.cast(batch[c], tf.float32))
        x = tf.stack(cols, axis=-1)
        x = tf.where(tf.math.is_finite(x), x, tf.zeros_like(x))
        return x, y

    tf_ds = sp_df.map(to_xy).prefetch(2)
    return tf_ds


def simulate_distributed_training(tf_ds, epochs: int = 1):

    # Infer feature dimension from dataset spec
    num_features = tf_ds.element_spec[0].shape[-1]

    # Build normalization layer and adapt on a small subset to avoid NaNs
    norm = tf.keras.layers.Normalization(axis=-1)
    norm.adapt(tf_ds.map(lambda x, y: x).take(100))

    strategy = tf.distribute.MirroredStrategy()
    with strategy.scope():
        inputs = tf.keras.Input(shape=(num_features,), dtype=tf.float32)
        x = norm(inputs)
        x = tf.keras.layers.Dense(32, activation="relu")(x)
        x = tf.keras.layers.Dense(16, activation="relu")(x)
        out = tf.keras.layers.Dense(1, activation="sigmoid")(x)
        model = tf.keras.Model(inputs=inputs, outputs=out)
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                      loss=tf.keras.losses.BinaryCrossentropy(),
                      metrics=[tf.keras.metrics.AUC(name="AUC")])

    model.fit(tf_ds, epochs=epochs)


if __name__ == "__main__":
    session = create_session()

    # Open dataset and build tf.data.Dataset (see docs: https://docs.snowflake.com/en/developer-guide/snowflake-ml/dataset)
    ds = sds.Dataset(session, database="SCRATCH", schema="SCARMODY", name="TRAINING_FROM_FS_POC")
    tf_ds = build_tf_dataset(ds, version="v2", batch_size=256)

    # Simulate distributed training
    simulate_distributed_training(tf_ds, epochs=1)

    session.close()


