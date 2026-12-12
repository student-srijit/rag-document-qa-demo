"""Entry point: `uvicorn rag_demo.main:app`."""

from rag_demo.app import create_app

app = create_app()
