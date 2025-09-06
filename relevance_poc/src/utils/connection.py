import os
import json
from dotenv import load_dotenv
from snowflake.snowpark import Session

load_dotenv()

def create_session():
    account = os.getenv("SNOWFLAKE_ACCOUNT")
    user = os.getenv("SNOWFLAKE_USER")
    
    if not account or not user:
        raise ValueError("Missing required environment variables: SNOWFLAKE_ACCOUNT, SNOWFLAKE_USER")
    
    params = {
        "account": account,
        "user": user,
        "warehouse": os.getenv("SNOWFLAKE_WAREHOUSE", "COMPUTE_WH"),
        "database": os.getenv("SNOWFLAKE_DATABASE"),
        "schema": os.getenv("SNOWFLAKE_SCHEMA", "PUBLIC"),
        "role": os.getenv("SNOWFLAKE_ROLE"),
        "authenticator": "externalbrowser",
    }  
    
    session = Session.builder.configs(params).create()  

    return session 