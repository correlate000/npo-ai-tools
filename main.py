"""NPO AI Tools - FastAPI Application."""
import logging

from fastapi import FastAPI
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from rate_limit import limiter
from routers import sdi, logic_model

logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="NPO AI Tools",
    description="AI-powered tools for nonprofits: SDI diagnosis and Logic Model generation",
    version="1.0.0",
)

# Rate limiting middleware
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.include_router(sdi.router, prefix="/api/sdi", tags=["SDI"])
app.include_router(logic_model.router, prefix="/api/logic-model", tags=["Logic Model"])


@app.get("/health")
def health():
    return {"status": "ok"}
