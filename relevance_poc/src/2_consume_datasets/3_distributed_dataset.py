from utils.connection import create_session
from snowflake.ml.dataset import dataset as sds
import tensorflow as tf


if __name__ == "__main__":
    session = create_session()

    # Open dataset (same as defined in 3_dataset_generation.py)
    ds = sds.Dataset(session, database="SCRATCH", schema="SCARMODY", name="TRAINING_FROM_SPINE_CR_POC")
    
    # Use the dataset directly - DATE_KEY should be excluded during generation
    tf_ds = ds.select_version("v1").read.to_tf_dataset(batch_size=32)
    
    # Simple operation to verify it's the right object
    print("tf.Dataset created successfully!")
    print(f"Dataset element spec: {tf_ds.element_spec}")
    
    # Take one batch and print info
    for batch in tf_ds.take(1):
        print(f"Batch keys: {list(batch.keys())}")
        print(f"Batch size: {len(batch[list(batch.keys())[0]])}")
        break
    
    session.close()


