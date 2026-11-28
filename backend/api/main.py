"""Minimal API entry point for local development and container health checks."""

from fastapi import FastAPI

app = FastAPI(title="EV Battery Forensics", version="0.1.0")


@app.get("/health", tags=["health"])
def health() -> dict[str, str]:
    """Report API availability; diagnostic components are not initialized yet."""
    return {"status": "ok"}
