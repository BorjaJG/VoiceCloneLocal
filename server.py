from fastapi import FastAPI, UploadFile
from fastapi.responses import FileResponse
from TTS.api import TTS
import os
import uuid

app = FastAPI()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLES = os.path.join(BASE_DIR, "samples")
OUTPUT = os.path.join(BASE_DIR, "output")

os.makedirs(SAMPLES, exist_ok=True)
os.makedirs(OUTPUT, exist_ok=True)

print("Loading TTS model...")

# Load multilingual voice cloning model
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")

print("Model loaded")

# Fixed path for user voice
current_voice = os.path.join(SAMPLES, "user.wav")

@app.post("/voice")
async def upload_voice(file: UploadFile):
    with open(current_voice, "wb") as f:
        f.write(await file.read())
    return {"status": "voice received"}

@app.post("/tts")
def generate(text: str):
    # Unique output file
    out_file = os.path.join(OUTPUT, f"{uuid.uuid4()}.wav")

    tts.tts_to_file(
        text=text,
        speaker_wav=current_voice,
        language="es",
        file_path=out_file
    )

    return FileResponse(out_file)
