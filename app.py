import os
import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase

from utils import (
    record_until_silence,
    transcribe_with_engine,
    extract_resume_info_using_llm,
    generate_first_question,
    analyze_candidate_response_and_generate_new_question,
    get_overall_evaluation_score,
    save_interview_data,
)

st.set_page_config(page_title="AI Interviewer", layout="wide")

# ----------------------------------------------
# SESSION STATE INIT
# ----------------------------------------------
if "state" not in st.session_state:
    st.session_state.state = "setup"
    st.session_state.conversations = []
    st.session_state.name = ""
    st.session_state.resume_highlights = []
    st.session_state.job_desc = ""
    st.session_state.domain = ""
    st.session_state.question = ""
    st.session_state.is_recording = False

st.title("🤖 AI Interview System")

# ----------------------------------------------
# SETUP SCREEN
# ----------------------------------------------
if st.session_state.state == "setup":
    st.subheader("Upload Resume & Job Description")

    resume_file = st.file_uploader("Upload Resume (PDF/Text)", type=["pdf", "txt"])
    job_desc = st.text_area("Paste Job Description")
    domain = st.text_input("Interview Domain (e.g., AI/ML)")

    if st.button("Start Interview"):

        if not resume_file or not job_desc.strip():
            st.error("Please upload resume and enter job description")
        else:
            try:
                resume_text = resume_file.read().decode("utf-8", errors="ignore")
            except:
                resume_text = resume_file.read().decode("latin1", errors="ignore")

            name, highlights = extract_resume_info_using_llm(resume_text)

            st.session_state.name = name
            st.session_state.resume_highlights = highlights
            st.session_state.job_desc = job_desc
            st.session_state.domain = domain or "General"

            # ✅ FIRST QUESTION
            first_q = generate_first_question(
                highlights,
                st.session_state.job_desc,
                st.session_state.domain
            )

            st.session_state.question = first_q
            st.session_state.conversations = [{
                "Question": first_q,
                "Answer": "",
                "Evaluation": None,
                "Feedback": ""
            }]

            st.session_state.state = "interview"
            st.rerun()

# ----------------------------------------------
# INTERVIEW SCREEN
# ----------------------------------------------
elif st.session_state.state == "interview":

    st.subheader(f"Interviewing: {st.session_state.name}")

    col1, col2 = st.columns([2, 1])

    # LEFT SIDE — Q&A + MIC CONTROLS
    with col1:
        st.write("### 🧠 AI Question:")
        st.info(st.session_state.question)

        if not st.session_state.is_recording:
            if st.button("🎤 Start Answering"):
                st.session_state.is_recording = True
                st.rerun()

        else:
            if st.button("🛑 Stop Answering"):
                os.makedirs(f"audio/{st.session_state.name}", exist_ok=True)
                filename = f"audio/{st.session_state.name}/q{len(st.session_state.conversations)}.wav"

                path = record_until_silence(filename)

                answer = transcribe_with_engine(path) if path else "No valid response"
                st.write(f"**You:** {answer}")

                # ✅ CORRECT FOLLOW-UP CALL
                next_q, feedback = analyze_candidate_response_and_generate_new_question(
                    st.session_state.question,
                    answer,
                    st.session_state.job_desc,
                    st.session_state.resume_highlights,
                    st.session_state.domain
                )

                st.session_state.question = next_q

                st.session_state.conversations.append({
                    "Question": next_q,
                    "Answer": answer,
                    "Evaluation": feedback.get("score", 0),
                    "Feedback": feedback.get("feedback", "No feedback")
                })

                # ✅ Stop after 5 questions
                if len(st.session_state.conversations) >= 5:
                    st.session_state.state = "summary"

                st.session_state.is_recording = False
                st.rerun()

    # RIGHT SIDE — LIVE CAMERA PREVIEW
    with col2:
        st.write("### 🎥 Live Camera")

        class VideoProcessor(VideoProcessorBase):
            def recv(self, frame):
                return frame

        webrtc_streamer(
            key="live_cam",
            video_processor_factory=VideoProcessor,
            media_stream_constraints={"video": True, "audio": False},
        )

# ----------------------------------------------
# SUMMARY SCREEN
# ----------------------------------------------
elif st.session_state.state == "summary":
    st.subheader("✅ Interview Completed")

    score = get_overall_evaluation_score(st.session_state.conversations)
    st.write(f"### Final Score: **{score:.2f}/10**")

    if st.button("Save Results"):
        save_interview_data(
            {
                "name": st.session_state.name,
                "domain": st.session_state.domain,
                "job_description": st.session_state.job_desc,
                "resume_highlights": st.session_state.resume_highlights,
                "conversations": st.session_state.conversations,
                "score": score
            },
            st.session_state.name
        )
        st.success("✅ Saved to results folder")

    if st.button("Start New Interview"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()
