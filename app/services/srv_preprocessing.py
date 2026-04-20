import os
import pandas as pd

from core.logging import logger
from core.setting import settings
from preprocessing.group_data import drop_unneed_columns, group_by_time_period, rename_columns

class DataProcessService:
    def __init__(self):
        self.data_path = os.path.join(settings.artifact_dir, "CESTAS_kitchen_wash_dishes.csv")
        self.data_df = None

        self.all_vars = []
        self.env_vars = []
        self.time_vars = []
        self.human_vars = []
        self.dfs_grouped_by_time_period = []
    
    def load_data(self):
        logger.info(f"[Data Processing] Loading data from {self.data_path[:20]}")
        self.data_df = pd.read_csv(self.data_path, sep=";")
        
    def preprocess(self):
        logger.info(f"[Data Processing] Preprocessing data")
        self.data_df = drop_unneed_columns(self.data_df)
        self.data_df = rename_columns(self.data_df)
        self.dfs_grouped_by_time_period = group_by_time_period(self.data_df)

        self.all_vars = self.data_df.columns        
        self.time_vars = ["time_step", "weekday"]
        self.env_vars = ["temperature", "humidity", "luminosity"]
        self.human_vars = [var for var in self.all_vars if var not in self.time_vars + self.env_vars]
    
    
data_process_service = DataProcessService()