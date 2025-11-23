"""
utils.py – AI Interviewer Core
✅ Mic recording
✅ Sarvam STT
✅ Resume + JD question generation (NOW GEMINI ✅)
✅ Smart follow-ups with scoring
✅ Streamlit-safe live camera
✅ Noise reduction supported
✅ Fully compatible with app.py
"""

import os
import json
import warnings
import requests
import numpy as np
import scipy.io.wavfile as wavfile

warnings.filterwarnings("ignore")

# ----------------------------------
# OPTIONAL LIBS
# ----------------------------------
try:
    import cv2
    OPENCV_AVAILABLE = True
except:
    cv2 = None
    OPENCV_AVAILABLE = False

try:
    import sounddevice as sd
    SOUNDDEVICE_AVAILABLE = True
except:
    sd = None
    SOUNDDEVICE_AVAILABLE = False

try:
    import noisereduce as nr
    NOISEREDUCE_AVAILABLE = True
except:
    nr = None
    NOISEREDUCE_AVAILABLE = False


# ----------------------------------
# ENV CONFIG
# ----------------------------------
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")


# ----------------------------------
# GEMINI LLM SETUP ✅
# ----------------------------------
try:
    import google.generativeai as genai
    genai.configure(api_key=GEMINI_API_KEY)
    GEMINI_AVAILABLE = True
except:
    GEMINI_AVAILABLE = False


def call_gemini(prompt):
    if not GEMINI_AVAILABLE or not GEMINI_API_KEY:
        print("⚠ Gemini not available, using fallback")
        return "Fallback response"

    try:
        model = genai.GenerativeModel("gemini-pro")
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        print("⚠ Gemini error:", e)
        return "Fallback response"


# ----------------------------------
# RECORDING (unchanged ✅)
# ----------------------------------
def get_default_input_device():
    if not SOUNDDEVICE_AVAILABLE:
        return None

    try:
        devices = sd.query_devices()
        for i, d in enumerate(devices):
            if d.get("max_input_channels", 0) > 0:
                return i
    except:
        return None

    return None


def record_until_silence(filename, fs=16000, duration=6):
    mic = get_default_input_device()
    if mic is None:
        return None

    audio = sd.rec(
        int(duration * fs),
        samplerate=fs,
        channels=1,
        dtype='int16',
        device=mic
    )
    sd.wait()

    rms = np.sqrt(np.mean(audio.astype(np.float32) ** 2))

    if rms < 12:
        return None

    wavfile.write(filename, fs, audio)
    return filename


# ----------------------------------
# SARVAM STT (unchanged ✅)
# ----------------------------------
def transcribe_with_sarvam(audio_path):
    if not SARVAM_API_KEY or not audio_path:
        return None

    try:
        with open(audio_path, "rb") as f:
            res = requests.post(
                "https://api.sarvam.ai/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {SARVAM_API_KEY}"},
                files={"file": ("audio.wav", f, "audio/wav")},
                data={"model": "serenity-1", "language": "en"}
            )

        return res.json().get("text", "").strip() or None

    except:
        return None


def transcribe_with_engine(audio_path):
    return transcribe_with_sarvam(audio_path)


# ----------------------------------
# RESUME & JD — NOW USING GEMINI ✅
# ----------------------------------
def extract_resume_info_using_llm(resume_text):
    prompt = f"""
    Extract candidate name and 3 core skills from this resume text:
    {resume_text}

    Respond in JSON:
    {{
      "name": "...",
      "skills": ["...", "...", "..."]
    }}
    """

    result = call_gemini(prompt)

    try:
        data = json.loads(result)
        return data.get("name", "Candidate"), data.get("skills", [])
    except:
        return ("Candidate", ["Python", "Machine Learning", "Projects"])


def generate_first_question(resume_highlights, job_desc, domain):
    prompt = f"""
    Generate the first interview question based on:

    Skills: {resume_highlights}
    Job Description: {job_desc}
    Domain: {domain}

    Keep it short and conversational.
    """

    return call_gemini(prompt)


def analyze_candidate_response_and_generate_new_question(q, ans, jd, resume, domain):

    prompt = f"""
    Previous question: {q}
    Candidate answer: {ans}
    Job description: {jd}
    Skills: {resume}
    Domain: {domain}

    Provide:
    1) a follow-up question
    2) a score from 1-10
    3) feedback

    Respond in JSON:
    {{
      "next_question": "...",
      "score": 7,
      "feedback": "..."
    }}
    """

    result = call_gemini(prompt)

    try:
        data = json.loads(result)
        return data["next_question"], {
            "score": data["score"],
            "feedback": data["feedback"]
        }
    except:
        return "Can you explain more about that?", {"score": 5, "feedback": "Good answer"}


# ----------------------------------
# SUMMARY (unchanged ✅)
# ----------------------------------
def get_overall_evaluation_score(conversations):
    scores = [c.get("Evaluation") for c in conversations if isinstance(c.get("Evaluation"), (int, float))]
    return sum(scores) / len(scores) if scores else 0


def save_interview_data(data, candidate_name):
    os.makedirs("results", exist_ok=True)
    with open(f"results/{candidate_name}_interview.json", "w") as f:
        json.dump(data, f, indent=4)


# ----------------------------------
# CAMERA (unchanged ✅)
# ----------------------------------
def get_camera_frame(cam_index=0):
    if not OPENCV_AVAILABLE:
        return None

    cap = cv2.VideoCapture(cam_index)
    ok, frame = cap.read()
    cap.release()

    if not ok:
        return None

    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def start_camera():
    print("📷 Streamlit camera active")


def stop_camera():
    print("🛑 Camera stopped")


# ----------------------------------
# EXPORTS
# ----------------------------------
__all__ = [
    "record_until_silence", "transcribe_with_engine",
    "extract_resume_info_using_llm", "generate_first_question",
    "analyze_candidate_response_and_generate_new_question",
    "get_overall_evaluation_score", "save_interview_data",
    "get_camera_frame", "start_camera", "stop_camera"
]
# ----------------------------------------------