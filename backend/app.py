# backend/app.py
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import time
import os, shutil, subprocess, json

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
OUTPUT_DIR = "outputs"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

@app.get("/")
def read_root():
    return {"message": "Backend is running!"}

@app.get("/health")
def health_check():
    return {"ok": True, "message": "FastAPI server is healthy"}

@app.post("/upload")
async def upload_image(
    file: UploadFile = File(...),
    pipeline: str = Form("auto"),
    model: str = Form("Real-ESRGAN"),
    scale: int = Form(4),
    llie_denoise: int = Form(7),
    llie_clahe: float = Form(3.0),
    sr_double: bool = Form(False),
    sr_tile: int = Form(0)
):
    try:
        # Save uploaded file
        file_path = os.path.join(UPLOAD_DIR, file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Generate output filename
        name, ext = os.path.splitext(file.filename)
        output_filename = f"{name}__{pipeline}_{model}_{scale}x_{int(os.path.getmtime(file_path))}{ext}"
        output_path = os.path.join(OUTPUT_DIR, output_filename)

        # Process image using ML pipeline
        ml_entry_path = os.path.join(os.path.dirname(__file__), "ml_entry.py")
        
        # Build command arguments - use virtual environment Python
        venv_python = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".venv", "Scripts", "python.exe")
        if not os.path.exists(venv_python):
            venv_python = "python"  # fallback to system python
        
        # Prefer project-level weights directory (ml-models) if present
        project_root = os.path.dirname(os.path.dirname(__file__))
        preferred_weights = os.path.join(project_root, "ml-models")
        fallback_weights = os.path.join(os.path.dirname(__file__), "models", "super_resolution", "weights")
        weights_dir = preferred_weights if os.path.isdir(preferred_weights) else fallback_weights

        cmd = [
            venv_python, ml_entry_path,
            "--task", pipeline,
            "--model", model,
            "--input", file_path,
            "--output", output_path,
            "--scale", str(scale),
            "--weights", weights_dir,
            "--llie_denoise", str(llie_denoise),
            "--llie_clahe", str(llie_clahe),
            "--sr_tile", str(sr_tile)
        ]
        if sr_double:
            cmd.append("--sr_double")

        # Run ML processing
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=os.path.dirname(__file__)
        )

        if result.returncode == 0:
            # Try to parse JSON output from ML pipeline
            try:
                ml_result = json.loads(result.stdout.strip())
                message = ml_result.get("message", "Processed successfully")
            except Exception:
                ml_result = {}
                message = "Processed successfully"
            
            ts = str(int(time.time()))
            return {
                "ok": True,
                "message": message,
                "file": {
                    "original": f"/uploads/{file.filename}?v={ts}",
                    "output": f"/outputs/{output_filename}?v={ts}",
                    "name": output_filename,
                    "meta": {
                        "pipeline": pipeline,
                        "model": model,
                        "scale": scale
                    },
                    "metrics": ml_result.get("metrics", {}),
                    "decision": ml_result.get("decision", pipeline)
                }
            }
        else:
            return {
                "ok": False,
                "error": f"ML processing failed: {result.stderr}"
            }

    except Exception as e:
        return {
            "ok": False,
            "error": f"Processing failed: {str(e)}"
        }

@app.get("/uploads/{filename}")
async def get_upload(filename: str):
    file_path = os.path.join(UPLOAD_DIR, filename)
    if os.path.exists(file_path):
        resp = FileResponse(
            file_path,
            media_type="image/jpeg",
            filename=filename,
            headers={"Content-Disposition": f"inline; filename={filename}"}
        )
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        resp.headers["Pragma"] = "no-cache"
        return resp
    return {"error": "File not found"}

@app.get("/outputs/{filename}")
async def get_output(filename: str):
    file_path = os.path.join(OUTPUT_DIR, filename)
    if os.path.exists(file_path):
        resp = FileResponse(
            file_path,
            media_type="image/jpeg",
            filename=filename,
            headers={"Content-Disposition": f"attachment; filename={filename}"}
        )
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        resp.headers["Pragma"] = "no-cache"
        return resp
    return {"error": "File not found"}