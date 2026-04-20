import pandas as pd

def drop_unneed_columns(df: pd.DataFrame):
    unneed_columns = [
        "string_datetime",
        "datetime",
        "epoch_time_ms",
        "CUI_humidity_difference",
        "CUI_luminosity_difference",
        "CUI_temperature_difference",
        "dishwasher",
        "dishwasher_level",
        "wash dishes",
        "wash dishes start",
        "dishwasher cycle"
    ]
    return df.drop(columns=unneed_columns)

def group_by_time_period(df: pd.DataFrame) -> list[pd.DataFrame]:
    dfs = df.groupby("time_period")
    dfs = [group for _, group in dfs]
    return dfs

def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    # bỏ tiền tố CUI, power nếu có
    df.columns = df.columns.str.replace("CUI_", "")
    df.columns = df.columns.str.replace("power_", "")
    return df