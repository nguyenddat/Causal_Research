from core.logging import logger
from services.srv_neo4j import neo4j_service
from services.srv_preprocessing import data_process_service

async def startup():
    logger.info("Application startup complete")
    neo4j_service.connect()

    data_process_service.load_data()
    data_process_service.preprocess()

async def shutdown():
    logger.info("Application shutdown complete")
    neo4j_service.close()