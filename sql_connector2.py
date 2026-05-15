import os
import json

import numpy as np

import polars as pl
import logging
import gc
import datetime
from typing import Union, Optional

import pymssql
import pyodbc
import sqlalchemy

import logging 

logger = logging.Logger('name')

_pymssql_connections = {}
_pyodbc_connections = {}
_sqlalchemy_engines = {}

def _cleanup_resources(resources_dict, resource_type, cleanup_func):
    for key, resource in list(resources_dict.items()):
        try:
            logger.info(f"Closing {resource_type} for: {key}")
            cleanup_func(resource)
        except Exception as e:
            logger.exception(f"Error closing {resource_type} for {key}: {e}")

def close_all_connections():
    logger.info("Closing all connections.")
    _cleanup_resources(_pyodbc_connections, "pyodbc connection", lambda conn: conn.close())
    _cleanup_resources(_sqlalchemy_engines, "SQLAlchemy engine", lambda engine: engine.dispose())
    _cleanup_resources(_pymssql_connections, "pymssql connection", lambda conn: conn.close())
    logger.info("All connections were successully closed.")


def create_pyodbc_conn(host, user, password, database, driver, Trusted_Connection='no'):

    key = (host, user, password, database, driver, Trusted_Connection)
    if key not in _pyodbc_connections:
        logger.info(f'Creating new pyodbc connection: {key}')
        conn_str = (
            f"DRIVER={{{driver}}};"
            f"SERVER={host};"
            f"DATABASE={database};"
            f"UID={user};"
            f"PWD={password};"
            f"Trusted_Connection={Trusted_Connection};"
        )
        _pyodbc_connections[key] = pyodbc.connect(conn_str, autocommit=False)
        
    return conn

def create_pymssql_conn(host, user, password, database):
    
    key = (host, user, password, database)
    if key not in _pymssql_connections:
        logger.info(f'Creating new pymssql connection: {key}')
        _pymssql_connections[key] = pymssql.connect(
                server=host,
                user=user,
                password=password,
                database=database
        )
        
    return _pymssql_connections[key]

def create_sqlalchemy_engine(host, user, password, database):
    
    key = (host, user, password, database)
    if key not in _sqlalchemy_engines:
        logger.info(f'Creating new SqlAlchemy engine: {key}')
        conn_str = f"mssql+pymssql://{user}:{password}@{host}/{database}"
        _sqlalchemy_engines[key] = conn = sqlalchemy.create_engine(conn_str)
        
    return conn

def read_database(query, host, user, password, database, driver=None, schema='mssql', subschema='pymssql', **kwargs):
    try:
        conn_string = f'{schema}+{subschema}://{user}:{password}@{host}/{database}'

        if driver is not None and type(driver) == str:
            conn_string += f'?driver={driver.replace(" ", "+")}'
            
        return pl.read_database_uri(query=query, uri=conn_string, **kwargs)

    except Exception as e:
        logger.warning('Failed to pull data using SQLAlchemy with the following error, going to try using pymssql:')
        logger.warning(str(e))
        conn = get_pymssql_connection(host, user, password, database)
        df = pl.read_database(query, conn, infer_schema_length=None, **kwargs)

        return df

def execute_query(query: str|list[str], host, user, password, database, driver, Trusted_Connection, dospam=True):
    '''Use to execute a single query or a list of queries'''
    
    conn = get_pyodbc_connection(host, user, password, database, driver, Trusted_Connection)
    
    queries = query if isinstance(query, list) else [query]
    
    if not queries:
        logger.warning("Received an empty list of queries. Nothing to execute.")
        return
    
    batch_sql = "; ".join(queries)
    
    try:
        with conn.cursor() as cursor:
            cursor.execute(batch_sql)
            conn.commit()
            
            if dospam and not isinstance(query, list):
                logger.debug(f'Successfully executed: {query}')
            elif dospam:
                logger.debug(f'Successfully executed a batch of {len(queries)} statements.')
            
            return cursor.rowcount
            
    except Exception as e:
        conn.rollback()
        _log_query_error(e, query, host, database, driver, Trusted_Connection)
        raise

def _log_query_error(error, query, host, database, driver, Trusted_Connection):
    """Log query execution errors with context."""
    logger.debug(repr(error))
    logger.debug('Function received these parameters:')
    
    if isinstance(query, list):
        logger.debug(f'query: List with {len(query)} statements')
        if query:
            logger.debug('First statement: ' + query[0][:200])
    else:
        logger.debug(f'query: {query}')
    
    logger.debug(f'Server: {host}')
    logger.debug(f'database: {database}')
    logger.debug(f'driver: {driver}')
    logger.debug(f'Trusted_Connection: {Trusted_Connection}')


def _table_exists(table_name, host, user, password, database):
    query = f'''SELECT TABLE_NAME
                FROM INFORMATION_SCHEMA.TABLES
                WHERE TABLE_TYPE = 'BASE TABLE' AND TABLE_NAME='{table_name}';'''
    result = read_database(query, host, user, password, database)

    if result.shape[0] == 0:
        return False
    return True


def _get_columns_of_table(table_name, host, user, password, database, schema):
    db_columns = read_database(f'''SELECT TOP(1) * FROM [{database}].[{schema}].[{table_name}]''', host, user, password, database)
    db_columns = db_columns.columns
    return db_columns


def _suggest_int_dtypes(df):   
    column_dtypes = {}
    max_int = 2_147_483_647
    
    for col in df.columns:
        if df[col].dtype in [pl.Int64, pl.Int32, pl.Int16, pl.Int8]:
            max_val = df[col].max()
            
            if max_val is None:
                column_dtypes[col] = "BIGINT"
            elif max_val > max_int:
                logger.info(f"Column '{col}' exceeds INT: {max_val} → using BIGINT")
                column_dtypes[col] = "BIGINT"
            
    return column_dtypes

def _fix_long_values(df, table_name, host, user, password, database, driver, Trusted_Connection):
    sql_q = []
    for c in df.columns:
        if df[c].dtype == 'object':
            if df[c].astype(str).str.len().max() > 250:
                logger.debug(f'Column {c} was found to be too long')
                df[c] = df[c].astype(str).str[:250]
                logger.debug(f'Going to change {c} in table {table_name} of database {database} to TEXT')
                sql_q.append(f'use [{database}] ALTER TABLE [{table_name}] ALTER COLUMN [{c}] TEXT;')
    execute_string(sql_q, host, user, password, database, driver, Trusted_Connection)
    del sql_q


def _fix_large_ints(df):
    column_dtypes = {}
    max_int = 2_147_483_647
    max_bigint = 9_223_372_036_854_775_807

    for col in df.columns:
        if df[col].dtype.is_integer():
            max_val = df[col].max()
            if max_val is not None:
                if max_val > max_bigint:
                    logger.info(f"Column '{col}' exceeds BIGINT: {max_val} → converting to VARCHAR")
                    df = df.with_columns(pl.col(col).cast(pl.Utf8))
                    column_dtypes[col] = "VARCHAR(MAX)"
                elif max_val > max_int:
                    logger.info(f"Column '{col}' exceeds INT: {max_val} → using BIGINT")
                    column_dtypes[col] = "BIGINT"

    return column_dtypes

def _run_write_to_mssql(df, TableName, host, user, password, database, driver, Trusted_Connection, fix_bigints, schema, if_exists="fail", column_dtypes=None):
    df = df.copy()
    # try to get rid of unhashable data types
    for c in df.columns:
        try:
            set(df[c].sample(100, replace=True))
        except:
            logger.warning('Unhashable data types were present in dataframe, converting them to string')
            df[c] = df[c].astype(str)

    if if_exists == 'insert_update':
        _read_sql_insert_update(df, TableName, host, user, password, database, driver, Trusted_Connection, schema)
        return

    conn = get_pyodbc_connection(host, user, password, database, driver, Trusted_Connection)

    if if_exists == 'clear':
        with conn.cursor() as cursor:
            cursor.execute(f'delete from [{database}].[{schema}].[{TableName}]')
        conn.commit()
        if_exists = 'append'

    if fix_bigints:
        temp_column_dtypes = _fix_large_ints(df)
        column_dtypes.update(temp_column_dtypes)
    create_statement = fast_to_sql(df, TableName, conn, if_exists, custom = column_dtypes, temp=False)
    conn.commit()


def upload_df(df: pl.DataFrame,
              table_name: str,
              host,
              user,
              password,
              database,
              schema,
              driver,
              Trusted_Connection: str = 'no',
              primary_key_columns: Union[str, list] = None,
              replace_old_df_data_pk_column: str = None,
              add_inserted_datetime: bool = True,
              fix_bigints: bool = False,
              max_chunk_size: int = 5000,
              column_dtypes=None
              ):


    if primary_key_columns is not None and replace_old_df_data_pk_column is not None:
        raise ValueError(
            'Only one of `primary_key_columns` or `replace_old_df_data_pk_column` can be provided'
        )

    logger.info(f"About to upload: table_name: <<{table_name}>>, database: <<{database}>>")

    if add_inserted_datetime:
        if 'inserted_datetime' not in df.columns:
            df = df.with_columns(
                pl.lit(datetime.datetime.utcnow()).alias('inserted_datetime')
            )

    if _table_exists(table_name, host, user, password, database):
        logger.info('Table exists in the database')
    
        if replace_old_df_data_pk_column is not None:
            if replace_old_df_data_pk_column not in df.columns:
                raise ValueError(
                    f'{replace_old_df_data_pk_column} is not in df.columns: {df.columns}'
                )
            else:
                logger.info(
                    f'Removing rows with primary keys present in df from database before uploading, '
                    f'pk column: {replace_old_df_data_pk_column}'
                )
                unique_pks = df[replace_old_df_data_pk_column].unique().to_list()
                if len(unique_pks) > 0:
                    pk_values = ','.join(
                        ["'" + str(x) + "'" for x in unique_pks]
                    )
                    logger.debug(f'pk_values: {pk_values}')
                    execute_string(
                        f"delete from [{database}].[{schema}].[{table_name}] "
                        f"where [{replace_old_df_data_pk_column}] in ({pk_values})",
                        host, user, password, database, driver, Trusted_Connection
                    )
                else:
                    logger.info('No pk values found, so no rows were deleted from the DB.')

        # Compare columns between the DataFrame and the existing table
        db_columns = _get_columns_of_table(table_name, host, user, password, database, schema)

        columns_not_in_df = [column for column in db_columns if c not in df.columns]
        columns_not_in_db = [column for column in df.columns if c not in db_columns]

        # Add missing columns to df with NULL values
        if columns_not_in_df:
            logger.info('Found columns that do not exist in the df')
            for column in columns_not_in_df:
                df = df.with_columns(pl.lit(None).alias(column))
            logger.debug(f'Added columns to df: {columns_not_in_df}')

        if columns_not_in_db:
            logger.info('Found columns that are missing from the SQL table')
            temp_table_name = table_name + '_temp_adding_columns'
            tempdf = df.clone()  

            logger.debug('Shortening string values and collecting columns that need to become TEXT')
            columns_to_text = []
            for c in tempdf.columns:
                if tempdf[c].dtype == pl.Utf8:
                    # Shorten strings to 250 chars for safe initial upload
                    tempdf = tempdf.with_columns(
                        pl.col(c).str.slice(0, 250).alias(c)
                    )
                    # Check original max length to decide if TEXT type is needed
                    max_len = df[c].str.len_chars().max()
                    if max_len is not None and max_len > 250:
                        columns_to_text.append(c)

            logger.debug('Uploading temporary df')
            _run_write_to_mssql_handle_memory(
                tempdf, temp_table_name, host, user, password, database,
                driver, Trusted_Connection, fix_bigints, schema,
                if_exists='replace', max_chunk_size=max_chunk_size,
                column_dtypes=column_dtypes
            )

            # Change TEXT column datatypes in the temp table
            logger.debug('Changing data type of TEXT columns in the db')
            query = []
            for c in columns_to_text:
                query.append(
                    f"use [{database}] ALTER TABLE [{temp_table_name}] ALTER COLUMN [{c}] TEXT;"
                )
            execute_string(query, host, user, password, database, driver, Trusted_Connection)

            logger.debug('Getting data types of the temp table in the db')
            temp_columns_query = f"""
                use [{database}]
                SELECT COLUMN_NAME,
                    REPLACE(REPLACE(DATA_TYPE, 'varchar', 'varchar(255)'), 'bit', 'varchar(255)') AS DATA_TYPE
                FROM information_schema.columns
                WHERE TABLE_NAME = '{temp_table_name}'
            """
            temp_columns_and_datatypes = read_database(
                temp_columns_query, host, user, password, database
            )
            # Filter to only the columns we are adding
            temp_columns_and_datatypes = temp_columns_and_datatypes.filter(
                pl.col('COLUMN_NAME').is_in(columns_not_in_db)
            )

            logger.debug('Adding the missing columns with the correct data type')
            query = []
            for row in temp_columns_and_datatypes.rows():
                col_name = row[0]
                data_type = row[1]
                if col_name == 'inserted_datetime':
                    add_column_q = (
                        f"use [{database}] ALTER TABLE [{table_name}] "
                        "ADD inserted_datetime datetime2(0) DEFAULT GETDATE();"
                    )
                else:
                    add_column_q = (
                        f"use [{database}] ALTER TABLE [{table_name}] "
                        f"ADD [{col_name}] {data_type} NULL;"
                    )
                query.append(add_column_q)

            # Drop the temporary table
            query.append(f"use [{database}] DROP TABLE [{temp_table_name}]")
            execute_string(query, host, user, password, database, driver, Trusted_Connection)

            logger.debug('Re-reading db columns after schema change')
            db_columns = _get_columns_of_table_in_db(
                table_name, host, user, password, database, schema
            )

        # Align df columns to match the database order
        df = df.select(db_columns)

        if_exists_method = 'append'

        if primary_key_columns is not None:
            logger.info('Starting upsert operation')
            if isinstance(primary_key_columns, str):
                primary_key_columns = [primary_key_columns]
            for col in primary_key_columns:
                if col not in df.columns:
                    raise ValueError(f'primary_key_column {col} not found in columns of df')

            columns_to_update = [col for col in df.columns if col not in primary_key_columns]
            temp_table_name = table_name + '_temp_upsert'

            query = f"""
            MERGE [{database}].[{schema}].[{table_name}] WITH (HOLDLOCK) AS main
            USING (SELECT {', '.join([f'[{col}]' for col in df.columns])} FROM {temp_table_name}) AS temp
            ON ({' AND '.join([f'main.[{col}] = temp.[{col}]' for col in primary_key_columns])})
            WHEN MATCHED THEN
                UPDATE SET {', '.join([f'[{col}] = temp.[{col}]' for col in columns_to_update])}
            WHEN NOT MATCHED THEN
                INSERT ({', '.join([f'[{col}]' for col in df.columns])})
                VALUES ({', '.join([f'temp.[{col}]' for col in df.columns])});
            """

            _upload_truncated(
                df, temp_table_name, host, user, password, database,
                driver, Trusted_Connection, fix_bigints, schema,
                'replace', max_chunk_size, column_dtypes=column_dtypes
            )
            execute_string(query, host, user, password, database, driver, Trusted_Connection)
            execute_string(
                f"DROP TABLE IF EXISTS {temp_table_name}",
                host, user, password, database, driver, Trusted_Connection
            )
        else:
            gc.collect()
            _upload_truncated(
                df, table_name, host, user, password, database,
                driver, Trusted_Connection, fix_bigints, schema,
                if_exists_method, max_chunk_size, column_dtypes=column_dtypes
            )
    else:
        logger.info(f"TABLE {table_name} DOES NOT EXIST IN DB")

        # Unify datetime columns to avoid memory issues with mixed time representations
        for c in df.columns:
            if df[c].dtype == pl.Datetime:
                logger.debug(f'Trying to unify datetime column {c}')
                df = df.with_columns(pl.col(c).cast(pl.Datetime))

        logger.debug('Uploading df using replace method')
        if_exists_method = 'replace'
        gc.collect()
        _upload_truncated(
            df, table_name, host, user, password, database,
            driver, Trusted_Connection, fix_bigints, schema,
            if_exists_method, max_chunk_size, column_dtypes=column_dtypes
        )

    logger.info(f'Successfully uploaded {table_name}!')


def write_to_mssql_safe(df, table_name, host, user, password, database, driver, Trusted_Connection, fix_bigints, schema, if_exists="fail", column_dtypes=None):
    df = df.clone()
    # Convert unhashable types to string (sampling first 100 rows)
    for c in df.columns:
        try:
            set(df.select(pl.col(c)).head(100).to_series().to_list())
        except:
            logger.warning(f'Unhashable data types in column {c}, converting to string')
            df = df.with_columns(pl.col(c).cast(pl.Utf8, strict=False))
    
    if if_exists == 'insert_update':
        _sql_insert_update(df, table_name, host, user, password, database, driver, Trusted_Connection, schema)
        return
    
    # Standard write (assumes existing _write_polars_to_mssql helper)
    _write_polars_to_mssql(df, table_name, host, user, password, database, driver, Trusted_Connection, fix_bigints, schema, if_exists, column_dtypes=column_dtypes)



server = 'localhost'        # Host: localhost, Port: 1433
database = 'master'              # Default database
username = 'sa'                  # SQL Server admin user
password = 'Passw0rd595'

create_pymssql_conn(server, username, password, database)
create_sqlalchemy_engine(server, username, password, database)

close_all_connections()
