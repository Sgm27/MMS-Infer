from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from transformers import VitsModel, AutoTokenizer
import torch
from scipy.io import wavfile
import io

app = FastAPI()

model_name_or_path = "facebook/mms-tts-vie"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

model = VitsModel.from_pretrained(model_name_or_path).to(device)
tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)


class TTSRequest(BaseModel):
    text: str


@app.post("/tts")
def tts(req: TTSRequest):
    """
    Sinh tiếng nói từ text và trả về file WAV.
    """
    text = req.text

    inputs = tokenizer(text, return_tensors="pt").to(device)

    with torch.no_grad():
        output = model(**inputs).waveform  # [batch, time]

    waveform = output.cpu().numpy()
    if waveform.ndim > 1:
        waveform = waveform.squeeze()

    sample_rate = model.config.sampling_rate

    audio_buffer = io.BytesIO()
    wavfile.write(audio_buffer, sample_rate, waveform)
    audio_buffer.seek(0)

    return StreamingResponse(
        audio_buffer,
        media_type="audio/wav",
        headers={
            "Content-Disposition": 'inline; filename="tts.wav"'
        },
    )


@app.get("/health")
def health_check():
    return {"status": "ok", "device": str(device)}
