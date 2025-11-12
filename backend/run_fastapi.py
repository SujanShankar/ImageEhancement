#!/usr/bin/env python3
"""
Run FastAPI server with uvicorn
"""
import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=5001,
        reload=True,
        log_level="info"
    ) 