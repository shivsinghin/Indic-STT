from __future__ import annotations
import torch
import torchaudio
import os
import warnings
import time
from fastapi import FastAPI, File, UploadFile, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from transformers import AutoModel
import tempfile
import uvicorn

# Suppress ONNX Runtime warnings and optimize for GPU
os.environ["ORT_DISABLE_ALL_OPTIMIZATION_WARNINGS"] = "1"
os.environ["CUDA_LAUNCH_BLOCKING"] = "0"
os.environ["TORCH_CUDNN_V8_API_ENABLED"] = "1"

# Configure ONNX Runtime for better GPU performance
try:
    import onnxruntime
    onnxruntime.set_default_logger_severity(3)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["ORT_TENSORRT_FP16_ENABLE"] = "1"
except ImportError:
    pass

# Configure PyTorch for optimal A100 performance
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.empty_cache()

LANGUAGE_NAME_TO_CODE = {
    "Assamese": "as", "Bengali": "bn", "Bodo": "brx", "Dogri": "doi",
    "Gujarati": "gu", "Hindi": "hi", "Kannada": "kn", "Kashmiri": "ks",
    "Konkani": "kok", "Maithili": "mai", "Malayalam": "ml", "Manipuri": "mni",
    "Marathi": "mr", "Nepali": "ne", "Odia": "or", "Punjabi": "pa",
    "Sanskrit": "sa", "Santali": "sat", "Sindhi": "sd", "Tamil": "ta",
    "Telugu": "te", "Urdu": "ur"
}

device = "cuda" if torch.cuda.is_available() else "cpu"

app = FastAPI(title="Ava", description="Multilingual Streaming STT API")
templates = Jinja2Templates(directory="templates")

model = None

@app.on_event("startup")
async def load_model():
    global model
    print("Loading model...")

    import sys
    model_path = os.path.abspath("model")

    try:
        sys.path.insert(0, model_path)
        from model_onnx import AvaModel, AvaConfig

        config = AvaConfig(ts_folder=model_path)
        model = AvaModel(config)
        model = model.to(device).eval().float()

    except Exception as e:
        print(f"Local model loading failed: {e}")

def transcribe_audio(audio_path: str, language_name: str) -> str:
    lang_code = LANGUAGE_NAME_TO_CODE[language_name]

    waveform, sr = torchaudio.load(audio_path)
    waveform = waveform.mean(dim=0, keepdim=True) if waveform.shape[0] > 1 else waveform
    waveform = torchaudio.functional.resample(waveform, sr, 16000).to(device, non_blocking=True).to(torch.float32)

    with torch.no_grad():
        transcription = model(waveform, lang_code, "rnnt")

    return transcription.strip()

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request, "index.html", {
        "languages": list(LANGUAGE_NAME_TO_CODE.keys()),
        "default_language": "Hindi"
    })

@app.post("/transcribe")
async def transcribe(
    audio: UploadFile = File(...),
    language: str = Form(...)
):
    try:
        start_time = time.time()

        if language not in LANGUAGE_NAME_TO_CODE:
            return JSONResponse(
                status_code=400,
                content={"status": "error", "error": f"Unsupported language: {language}"}
            )

        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_file:
            content = await audio.read()
            temp_file.write(content)
            temp_file_path = temp_file.name

        try:
            transcription = transcribe_audio(temp_file_path, language)
            latency_ms = int((time.time() - start_time) * 1000)

            return JSONResponse(content={
                "status": "success",
                "transcription": transcription,
                "language": language,
                "latency_ms": latency_ms
            })

        finally:
            os.unlink(temp_file_path)

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"status": "error", "error": str(e)}
        )

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)