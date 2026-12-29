## Multilingual Speech-to-Text

A FastAPI-based speech-to-text inference server supporting 22 Indian languages. Uses AI4Bharat's ASR model (IndicConformer) with ONNX runtime for GPU-accelerated real-time transcription.

### Features

- **22 Indian Languages** - Comprehensive support for major Indian languages
- **GPU Accelerated** - ONNX Runtime with CUDA for fast inference
- **Low Latency** - Optimized for real-time transcription
- **Simple API** - REST endpoint for easy integration
- **Web Interface** - Clean UI for quick testing

### Performance Optimization

The server is optimized for GPU inference:

- **TF32 enabled** for faster matrix operations on Ampere GPUs
- **cuDNN benchmark mode** for optimized convolutions
- **ONNX Runtime CUDA provider** for GPU-accelerated inference
- **Non-blocking CUDA transfers** for better throughput

### Supported Languages

| Language | Code | Language | Code | Language | Code |
|----------|------|----------|------|----------|------|
| Assamese | as | Hindi | hi | Nepali | ne |
| Bengali | bn | Kannada | kn | Odia | or |
| Bodo | brx | Kashmiri | ks | Punjabi | pa |
| Dogri | doi | Konkani | kok | Sanskrit | sa |
| Gujarati | gu | Maithili | mai | Santali | sat |
| Malayalam | ml | Manipuri | mni | Sindhi | sd |
| Marathi | mr | Tamil | ta | Telugu | te |
| Urdu | ur | | | | |

### Tech Stack

- **Backend**: FastAPI, Uvicorn
- **ML Framework**: PyTorch, TorchAudio, ONNX Runtime
- **Model**: [AI4Bharat IndicConformer](https://huggingface.co/ai4bharat/IndicConformer) (RNN-T architecture)
- **Frontend**: HTML, Tailwind CSS

### Model Architecture

The model uses a Recurrent Neural Network Transducer (RNN-T) architecture:

```
Audio Input
    │
    ▼
┌─────────────────┐
│  Preprocessor   │  (TorchScript)
│  (Feature Ext)  │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│    Encoder      │  (ONNX)
└────────┬────────┘
         │
         ▼
┌─────────────────┐     ┌─────────────────┐
│   Joint Enc     │◄───►│  RNN-T Decoder  │  (ONNX)
└────────┬────────┘     └─────────────────┘
         │
         ▼
┌─────────────────┐
│  Joint Network  │  (Pre-net + Language-specific Post-net)
└────────┬────────┘
         │
         ▼
    Transcription
```

#### Demo

![Multilingual STT Demo](assets/screenshot.png)

### Installation

#### Prerequisites
- Python 3.8+
- CUDA-capable GPU (recommended)
- FFmpeg (for audio processing)

#### 1. Clone the Repository

```bash
git clone https://github.com/your-username/stt-ai4bharat.git
cd stt-ai4bharat
```

#### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

#### 3. Download Model Weights

Download the model weights from Hugging Face and place them in `model/assets/`:

**Weights URL**: https://huggingface.co/ssws3/stt/tree/main/assets

Required files:
- `preprocessor.ts` - TorchScript preprocessor
- `encoder.onnx` - Audio encoder
- `rnnt_decoder.onnx` - RNN-T decoder
- `joint_enc.onnx`, `joint_pred.onnx`, `joint_pre_net.onnx` - Joint network components
- `joint_post_net_{lang}.onnx` - Language-specific output layers (22 files)
- `vocab.json` - Token vocabulary for each language
- `language_masks.json` - Language masking configuration

#### 4. Run the Server

```bash
python app.py
```

Or with Uvicorn directly:

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

#### 5. Access the Application

Open http://localhost:8000 in your browser.

### API Usage

#### Transcribe Audio

**Endpoint**: `POST /transcribe`

**Parameters**:
- `audio` (file): Audio file (WAV, MP3, etc.)
- `language` (string): Target language name (e.g., "Hindi", "Tamil")

**Example with cURL**:

```bash
curl -X POST "http://localhost:8000/transcribe" \
  -F "audio=@audio.wav" \
  -F "language=Hindi"
```

**Response**:

```json
{
  "status": "success",
  "transcription": "नमस्ते दुनिया",
  "language": "Hindi",
  "latency_ms": 245
}
```

### Project Structure

```
stt-ai4bharat/
├── app.py                 # FastAPI server
├── requirements.txt       # Python dependencies
├── templates/
│   └── index.html        # Web interface
├── assets/
│   └── screenshot.png    # Demo screenshot
└── model/
    ├── model_onnx.py     # Model definition (AvaConfig, AvaModel)
    ├── config.json       # Model configuration
    └── assets/
        ├── preprocessor.ts
        ├── encoder.onnx
        ├── rnnt_decoder.onnx
        ├── joint_*.onnx
        ├── vocab.json
        └── language_masks.json
```

### Configuration

Model configuration in `model/config.json`:

| Parameter | Value | Description |
|-----------|-------|-------------|
| `BLANK_ID` | 256 | Blank token ID for RNN-T |
| `RNNT_MAX_SYMBOLS` | 10 | Max symbols per timestep |
| `PRED_RNN_LAYERS` | 2 | Prediction network layers |
| `PRED_RNN_HIDDEN_DIM` | 640 | Hidden dimension size |
| `SOS` | 256 | Start of sequence token |

### License

MIT
