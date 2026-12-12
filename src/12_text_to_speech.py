import platform
import subprocess
import tempfile
from pathlib import Path
import streamlit as st

def speak_text(text: str):
    if not text or not text.strip():
        return

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        wav_path = tmp.name

    try:
        if platform.system() == "Windows":
            import pyttsx3
            engine = pyttsx3.init()
            engine.save_to_file(text.strip(), wav_path)
            engine.runAndWait()
        else:
            subprocess.run(
                ["espeak", "-w", wav_path, text.strip()],
                check=True,
            )

        audio_bytes = Path(wav_path).read_bytes()
        st.audio(audio_bytes, format="audio/wav", autoplay=True)
    finally:
        Path(wav_path).unlink(missing_ok=True)