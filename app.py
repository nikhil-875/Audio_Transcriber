import streamlit as st
import whisper
import torch
import os
import tempfile
import numpy as np
import librosa
import soundfile as sf
from pydub import AudioSegment
from pydub.silence import split_on_silence
import noisereduce as nr
from datetime import datetime
import json
import requests

# ======================================================================================
# 1. PAGE CONFIGURATION & STYLING
# ======================================================================================

st.set_page_config(
    page_title="AudioScribe AI",
    page_icon="🎙️",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# --- Added a new CSS class for the Q&A cards ---
st.markdown("""
<style>
    .block-container { max-width: 800px; padding: 1.5rem 1rem 2rem; }
    .header { background: linear-gradient(90deg, #4e54c8 0%, #8f94fb 100%); color: white; padding: 1rem; border-radius: 12px; text-align: center; margin-bottom: 2rem; }
    .header h1 { font-size: 2.2rem; margin-bottom: 0.2rem; }
    .header p { font-size: 0.9rem; margin: 0; opacity: 0.9; }
    .st-emotion-cache-1r6slb0 { border-radius: 12px; border: 1px solid #e0e0e0; box-shadow: 0 4px 6px rgba(0,0,0,0.05); }
    .stButton>button { background-color: #6a11cb; color: white; border: none; padding: 0.75rem 1.5rem; border-radius: 8px; font-weight: 600; width: 100%; transition: background-color 0.2s ease; }
    .stButton>button:hover { background-color: #2575fc; }
    .stButton>button:disabled { background-color: #cccccc; color: #666666; }
    .stFileUploader { border: 2px dashed #e0e0e0; border-radius: 12px; padding: 1.5rem; background-color: #fafafa; }
    
    /* --- NEW: Styling for the Q&A expander to look like a card --- */
    .st-emotion-cache-1h9usn1 { 
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        margin-bottom: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.04);
    }
    .st-emotion-cache-1h9usn1 p {
        font-size: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ======================================================================================
# 2. BACKEND LOGIC
# ======================================================================================

@st.cache_resource
def load_whisper_model():
    model = whisper.load_model("large-v3")
    return model

class AudioProcessor:
    def __init__(self):
        self.model = load_whisper_model()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        st.info(f"✅ Whisper model loaded on **{self.device.upper()}**.")

    def _save_uploaded_to_temp(self, uploaded_file):
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp:
            tmp.write(uploaded_file.getvalue())
            return tmp.name

    def preprocess_audio(self, temp_input_path, status_ui):
        try:
            status_ui.write(" - Converting to 16kHz mono WAV...")
            segment = AudioSegment.from_file(temp_input_path)
            segment = segment.set_channels(1).set_frame_rate(16000)
            status_ui.write(" - Removing long silences...")
            chunks = split_on_silence(segment, min_silence_len=700, silence_thresh=segment.dBFS - 14, keep_silence=300)
            if chunks: segment = sum(chunks)
            status_ui.write(" - Reducing background noise...")
            samples = np.array(segment.get_array_of_samples()).astype(np.float32) / np.iinfo(np.int16).max
            reduced_noise_audio = nr.reduce_noise(y=samples, sr=16000, stationary=True, prop_decrease=0.75)
            status_ui.write(" - Normalizing volume...")
            reduced_noise_audio = librosa.util.normalize(reduced_noise_audio)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_wav:
                sf.write(temp_wav.name, reduced_noise_audio, 16000)
                return temp_wav.name
        finally:
            if os.path.exists(temp_input_path): os.unlink(temp_input_path)
            
    def transcribe(self, audio_file):
        st.session_state.app_state = 'PROCESSING'
        with st.status("Starting...", expanded=True) as status:
            try:
                status.update(label="**Step 1/3: Preprocessing Audio...**", state="running", expanded=True)
                temp_input_path = self._save_uploaded_to_temp(audio_file)
                processed_wav_path = self.preprocess_audio(temp_input_path, status)
                status.update(label="**Step 2/3: Transcribing with Whisper...**")
                result = self.model.transcribe(processed_wav_path, language="hi", task="transcribe", fp16=torch.cuda.is_available())
                status.update(label="**Step 3/3: Finalizing Result...**")
                if os.path.exists(processed_wav_path): os.unlink(processed_wav_path)
                st.session_state.transcription_result = result
                st.session_state.app_state = 'COMPLETE'
                status.update(label="✅ Transcription Complete!", state="complete")
                st.rerun()
            except Exception as e:
                st.error(f"An error occurred: {e}")
                st.session_state.app_state = 'IDLE'

# --- This function now stores the raw JSON list ---
def generate_qa_pairs(transcription, server_url, num_pairs):
    prompt = f"""From the transcript below, generate {num_pairs} insightful question-answer pairs in a structured JSON array format.

Transcript:
{transcription}"""
    try:
        with st.spinner("✨ Generating Q&A pairs with LLM..."):
            response = requests.post(server_url, json={"message": prompt}, timeout=60)
            response.raise_for_status()
            
            data = response.json()
            if "response" in data and isinstance(data["response"], str):
                qa_list = json.loads(data["response"])
            elif isinstance(data, list):
                qa_list = data
            else:
                raise ValueError("Unexpected API response format")

            # --- Store the list of dictionaries directly ---
            st.session_state.qa_result = qa_list
            
    except requests.exceptions.RequestException as e:
        st.error(f"API Error: Could not connect to the server at `{server_url}`.")
    except (json.JSONDecodeError, ValueError) as e:
        st.error(f"API Response Error: Could not parse the Q&A response. Details: {e}")
    except Exception as e:
        st.error(f"An unexpected error occurred: {e}")

# ======================================================================================
# 3. UI RENDERING FUNCTIONS
# ======================================================================================

def render_idle_ui():
    st.header("1. Upload Your Audio File")
    with st.container(border=True):
        uploaded_file = st.file_uploader("Supported formats: WAV, MP3, M4A, OGG", type=['wav', 'mp3', 'm4a', 'ogg', 'flac'], label_visibility="collapsed")
        if uploaded_file:
            st.audio(uploaded_file)
            if st.button("Start Transcription", use_container_width=True, type="primary"):
                processor = AudioProcessor()
                processor.transcribe(uploaded_file)

# --- This function now renders the Q&A as attractive expanders ---
def render_complete_ui():
    result = st.session_state.transcription_result
    st.header("2. Transcription Results")
    with st.container(border=True):
        st.text_area("Full Transcript", value=result['text'], height=250, key="transcript_text")
        st.download_button(label="📥 Download .txt", data=result['text'], file_name="transcription.txt", mime="text/plain", use_container_width=True)
    
    st.header("3. Generated Q&A")
    with st.container(border=True):
        if 'qa_result' not in st.session_state:
            st.info("Click below to generate question and answer pairs from the transcript.")
            with st.expander("⚙️ API Settings"):
                st.text_input("LLM API URL", key="api_url", value="http://localhost:3000/chat")
                st.number_input("Number of Q&A Pairs", min_value=1, max_value=10, value=5, key="num_qa")
            if st.button("✨ Generate Q&A", use_container_width=True):
                generate_qa_pairs(st.session_state.transcript_text, st.session_state.api_url, st.session_state.num_qa)
                st.rerun()
        
        # --- Loop through the list and create an expander for each Q&A ---
        if 'qa_result' in st.session_state:
            qa_list = st.session_state.qa_result
            if isinstance(qa_list, list):
                for i, qa_pair in enumerate(qa_list):
                    with st.expander(f"**{i+1}. {qa_pair.get('question', 'No Question')}**"):
                        st.markdown(f"_{qa_pair.get('answer', 'No Answer')}_")
                
                # Prepare data for download button
                download_text = ""
                for qa_pair in qa_list:
                    download_text += f"Question: {qa_pair.get('question')}\nAnswer: {qa_pair.get('answer')}\n\n"
                
                st.download_button(
                    label="📥 Download Q&A",
                    data=download_text,
                    file_name="q_and_a.txt",
                    mime="text/plain",
                    use_container_width=True
                )
            else:
                # Fallback for unexpected data types
                st.warning("The Q&A result is not in the expected format.")
                st.write(st.session_state.qa_result)

    if st.button("Transcribe Another File"):
        keys_to_delete = [k for k in st.session_state.keys() if k != 'model']
        for key in keys_to_delete:
            del st.session_state[key]
        st.rerun()

# ======================================================================================
# 4. MAIN APPLICATION LOGIC 
# ======================================================================================

def main():
    st.markdown("""<div class="header"><h1>🎙️ AudioScribe AI</h1><p>Your intelligent tool for Hindi audio transcription and analysis.</p></div>""", unsafe_allow_html=True)
    if 'app_state' not in st.session_state: st.session_state.app_state = 'IDLE'
    if st.session_state.app_state == 'IDLE': render_idle_ui()
    elif st.session_state.app_state == 'PROCESSING': st.info("Processing... Please wait.") 
    elif st.session_state.app_state == 'COMPLETE': render_complete_ui()

if __name__ == "__main__":
    main()