from fastapi import FastAPI
from contextlib import asynccontextmanager

from services.srv_lifespan import startup, shutdown
from routes import route_fci

@asynccontextmanager
async def lifespan(app: FastAPI):
    await startup()
    yield
    await shutdown()

app = FastAPI(version="0.1.0", lifespan=lifespan)

@app.get("/", tags=["health"])
def health() -> dict[str, str]:
    return {"status": "ok"}

app.include_router(route_fci.router, prefix="/fci", tags=["fci"])