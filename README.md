
!pip install -q faster-whisper edge-tts deep-translator moviepy
!apt-get update -qq
!apt-get install -y ffmpeg

-------------------------------------------------------

import torch
import av
from faster_whisper import WhisperModel

print("PyTorch:", torch.__version__)
print("PyAV:", av.__version__)
print("Faster-Whisper imported successfully!")
print("GPU available:", torch.cuda.is_available())

-------------------------------------------------------------

from google.colab import files

uploaded = files.upload()

video_path = next(iter(uploaded))

print("Uploaded video:", video_path)

--------------------------------------------------------


import subprocess

audio_path = "extracted_audio.wav"

command = [
    "ffmpeg",
    "-y",
    "-i", video_path,
    "-vn",
    "-ac", "1",
    "-ar", "16000",
    audio_path
]

subprocess.run(command, check=True)

print("Audio extracted successfully!")

----------------------------------------------------------------


from faster_whisper import WhisperModel
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
compute_type = "float16" if device == "cuda" else "int8"

model = WhisperModel(
    "small",
    device=device,
    compute_type=compute_type
)

print("Faster-Whisper model loaded!")
print("Device:", device)

----------------------------------------------------------------



import av
import faster_whisper

print("PyAV version:", av.__version__)
print("Faster-Whisper version:", faster_whisper.__version__)


------------------------------------------------------------------


!pip install -U faster-whisper av

--------------------------------------------------------------


import av
from faster_whisper import WhisperModel

print("PyAV:", av.__version__)

model = WhisperModel(
    "small",
    device="cuda",
    compute_type="float16"
)

print("Model loaded successfully!")

-------------------------------------------------------------------


from google.colab import files

uploaded = files.upload()

video_path = next(iter(uploaded))

print("Video uploaded:", video_path)
------------------------------------------------------------------


import subprocess

audio_path = "extracted_audio.wav"

command = [
    "ffmpeg",
    "-y",
    "-i", video_path,
    "-vn",
    "-ac", "1",
    "-ar", "16000",
    audio_path
]

subprocess.run(command, check=True)

print("Audio extracted:", audio_path)

-----------------------------------------------------------------


!pip install -q soundfile

import soundfile as sf
import numpy as np

audio_data, sample_rate = sf.read(
    audio_path,
    dtype="float32"
)

if audio_data.ndim == 2:
    audio_data = np.mean(audio_data, axis=1)

print("Sample rate:", sample_rate)
print("Audio shape:", audio_data.shape)

------------------------------------------------------------------


import torch

print("GPU available:", torch.cuda.is_available())

!nvidia-smi

--------------------------------------------------------------


from faster_whisper import WhisperModel

model = WhisperModel(
    "small",
    device="cpu",
    compute_type="int8"
)

print("Faster-Whisper loaded successfully on CPU!")


-----------------------------------------------------------------


segments, info = model.transcribe(
    audio_data,
    task="transcribe",
    beam_size=5
)

segments = list(segments)

print("Detected language:", info.language)
print("Language probability:", info.language_probability)

original_text = ""

for seg in segments:
    print(f"{seg.start:.2f} - {seg.end:.2f}: {seg.text}")
    original_text += seg.text + " "

print("\nOriginal Text:")
print(original_text)

------------------------------------------------------------------


with open("original_text.txt", "w", encoding="utf-8") as f:
    f.write(original_text)

from google.colab import files
files.download("original_text.txt")

----------------------------------------------------------------


!pip install -q deep-translator

-----------------------------------------------------------------


from deep_translator import GoogleTranslator

print("Translation library imported successfully!")

---------------------------------------------------------------------

!pip install -q deep-translator

----------------------------------------------------------------------

from deep_translator import GoogleTranslator
import time

translator = GoogleTranslator(source="auto", target="en")

english_text = ""

try:
    english_text = translator.translate(original_text)

except Exception as e:
    print("Translation failed:", e)

-----------------------------------------------------------------------

from deep_translator import GoogleTranslator
import time

translator = GoogleTranslator(source="auto", target="en")

# Split transcript into smaller chunks
words = original_text.split()
chunk_size = 100

chunks = [
    " ".join(words[i:i + chunk_size])
    for i in range(0, len(words), chunk_size)
]

translated_chunks = []

for i, chunk in enumerate(chunks):
    try:
        translated = translator.translate(chunk)
        translated_chunks.append(translated)

        print(f"Translated chunk {i + 1}/{len(chunks)}")

        time.sleep(2)

    except Exception as e:
        print("Error in chunk:", i + 1, e)
        translated_chunks.append("[Translation failed]")

english_text = " ".join(translated_chunks)

print(english_text)

-----------------------------------------------------------------------------

!pip install -q transformers sentencepiece

--------------------------------------------------------------------

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

model_name = "Helsinki-NLP/opus-mt-es-en"

tokenizer = AutoTokenizer.from_pretrained(model_name)
translation_model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

print("Translation model loaded successfully!")

---------------------------------------------------------------------------

test_text = "Hola, ¿cómo estás?"

inputs = tokenizer(test_text, return_tensors="pt", padding=True, truncation=True)

outputs = translation_model.generate(**inputs, max_length=200)

translated = tokenizer.decode(outputs[0], skip_special_tokens=True)

print("Spanish:", test_text)
print("English:", translated)

-----------------------------------------------------------------------------------------

translated_segments = []

for i, seg in enumerate(segments):

    inputs = tokenizer(
        seg.text,
        return_tensors="pt",
        padding=True,
        truncation=True
    )

    outputs = translation_model.generate(
        **inputs,
        max_length=200
    )

    english = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    translated_segments.append({
        "start": seg.start,
        "end": seg.end,
        "original": seg.text,
        "english": english
    })

    print("Original:", seg.text)
    print("English:", english)
    print("-" * 50)

------------------------------------------------------------------------------------------

print("Total segments:", len(translated_segments))

for item in translated_segments[:5]:
    print(item["start"], "-", item["end"])
    print("English:", item["english"])
    print()

------------------------------------------------------------------------------------

import edge_tts
import os

os.makedirs("english_audio", exist_ok=True)

voice = "en-US-AriaNeural"

for i, item in enumerate(translated_segments):

    text = item["english"]

    if not text.strip():
        continue

    output_file = f"english_audio/segment_{i}.mp3"

    communicate = edge_tts.Communicate(
        text,
        voice
    )

    await communicate.save(output_file)

    print(f"Generated audio {i + 1}/18")

---------------------------------------------------------------------------------------

from IPython.display import Audio, display

display(Audio("english_audio/segment_0.mp3"))

------------------------------------------------------------------------------------------

print("Original Spanish:", translated_segments[0]["original"])
print("Current English:", translated_segments[0]["english"])

----------------------------------------------------------------------------

translated_segments[0]["english"] = "Hi, my name is..."

---------------------------------------------------------------------

import edge_tts

communicate = edge_tts.Communicate(
    translated_segments[0]["english"],
    "en-US-AriaNeural"
)

await communicate.save("english_audio/segment_0.mp3")

--------------------------------------------------------------------------

from IPython.display import Audio, display

display(Audio("english_audio/segment_0.mp3"))

---------------------------------------------------------------------------

print(translated_segments[0]["original"])

-------------------------------------------------------------------

translated_segments[0]["english"] = "Hi, my name is..."

----------------------------------------------------------------------

for i, item in enumerate(translated_segments):
    print(f"{i}: {item['english']}")

------------------------------------------------------------------------------

import edge_tts
import os

os.makedirs("english_audio", exist_ok=True)

for i, item in enumerate(translated_segments):

    communicate = edge_tts.Communicate(
        item["english"],
        "en-US-AriaNeural"
    )

    await communicate.save(
        f"english_audio/segment_{i}.mp3"
    )

print("All English audio generated successfully!")

-------------------------------------------------------------------------------

def format_timestamp(seconds):
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    milliseconds = int((seconds - int(seconds)) * 1000)

    return f"{hours:02}:{minutes:02}:{secs:02},{milliseconds:03}"


srt_content = ""

for i, item in enumerate(translated_segments):

    start = format_timestamp(item["start"])
    end = format_timestamp(item["end"])

    english = item["english"]

    srt_content += (
        f"{i + 1}\n"
        f"{start} --> {end}\n"
        f"{english}\n\n"
    )

with open("english_subtitles.srt", "w", encoding="utf-8") as file:
    file.write(srt_content)

print("English subtitle file created successfully!")

-----------------------------------------------------------------------------

print(srt_content)

--------------------------------------------------------------

from google.colab import files
files.download("english_subtitles.srt")

------------------------------------------------------------

import os
import subprocess

audio_inputs = []

for i, item in enumerate(translated_segments):
    audio_file = f"english_audio/segment_{i}.mp3"

    if os.path.exists(audio_file):
        audio_inputs.append((audio_file, item["start"]))

print("Audio segments found:", len(audio_inputs))

---------------------------------------------------------------------

import soundfile as sf
import numpy as np

# Get original video duration
probe = subprocess.run(
    ["ffprobe", "-v", "error",
     "-show_entries", "format=duration",
     "-of", "default=noprint_wrappers=1:nokey=1",
     video_path],
    capture_output=True, text=True, check=True
)

video_duration = float(probe.stdout.strip())
sample_rate = 24000

final_audio = np.zeros(
    int(video_duration * sample_rate),
    dtype=np.float32
)

for audio_file, start_time in audio_inputs:

    audio, sr = sf.read(audio_file, dtype="float32")

    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)

    if sr != sample_rate:
        import scipy.signal
        audio = scipy.signal.resample_poly(
            audio, sample_rate, sr
        )

    start_sample = int(start_time * sample_rate)
    end_sample = min(
        start_sample + len(audio),
        len(final_audio)
    )

    if end_sample > start_sample:
        final_audio[start_sample:end_sample] += (
            audio[:end_sample - start_sample]
        )

final_audio = np.clip(final_audio, -1, 1)

sf.write("final_english_audio.wav", final_audio, sample_rate)

print("English audio synchronized successfully!")

---------------------------------------------------------------------------

output_video = "final_english_video.mp4"

command = [
    "ffmpeg", "-y",
    "-i", video_path,
    "-i", "final_english_audio.wav",
    "-vf", "subtitles=english_subtitles.srt",
    "-map", "0:v:0",
    "-map", "1:a:0",
    "-c:v", "libx264",
    "-preset", "ultrafast",
    "-c:a", "aac",
    "-shortest",
    output_video
]

subprocess.run(command, check=True)

print("Final English video created!")

---------------------------------------------------------------------------------

from IPython.display import Video, display

display(Video(output_video, embed=True))

--------------------------------------------------------------------------

from google.colab import files

files.download("final_english_video.mp4")

----------------------------------------------------------------------

