import streamlit as st
from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate
from langchain.memory import ConversationBufferMemory
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os
import bcrypt
import time
from gtts import gTTS
import base64
from PIL import Image
from io import BytesIO

# --- SETUP AND CONFIGURATION ---

# Load environment variables from .env file
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
if not groq_api_key:
    st.error("GROQ_API_KEY not found in the .env file. Please add it and restart the app.")
    st.stop()

# Mock vector database for our Retrieval-Augmented Generation (RAG) system
mock_medical_db = {
    "fever": ["Influenza", "Common Cold", "Pneumonia", "COVID-19"],
    "chest pain": ["Angina", "Myocardial Infarction", "Pneumonia", "Costochondritis"],
    "rash": ["Allergic Reaction", "Eczema", "Psoriasis", "Measles"],
    "headache": ["Migraine", "Tension Headache", "Meningitis", "Subarachnoid Hemorrhage"],
    "skin irritation": ["Allergic Reaction", "Eczema"],
    "blisters": ["Shingles", "Allergic Reaction"]
}


# --- UTILITY AND HELPER FUNCTIONS ---

def load_css(file_name):
    try:
        with open(file_name) as f:
            st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)
    except FileNotFoundError:
        st.warning(f"CSS file not found: {file_name}. Make sure it's in the correct directory.")


@st.cache_resource
def get_user_db():
    return {}


@st.cache_resource
def get_conversation_histories():
    return {}


def mock_rag_query(symptoms):
    diagnoses = set()
    symptom_list = [s.strip().lower() for s in symptoms.replace(",", " ").split()]
    for symptom in symptom_list:
        if symptom in mock_medical_db:
            for diagnosis in mock_medical_db[symptom]:
                diagnoses.add(diagnosis)
    return list(diagnoses)


def hash_password(password):
    return bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')


def check_password(password, hashed):
    return bcrypt.checkpw(password.encode('utf-8'), hashed.encode('utf-8'))


# Function to convert text to speech and autoplay it in the browser
def text_to_speech_autoplay(text):
    try:
        tts = gTTS(text=text, lang='en')
        mp3_fp = BytesIO()
        tts.write_to_fp(mp3_fp)
        mp3_fp.seek(0)
        b64 = base64.b64encode(mp3_fp.read()).decode()
        audio_html = f"""
            <audio autoplay="true">
                <source src="data:audio/mp3;base64,{b64}" type="audio/mpeg">
            </audio>
            """
        st.components.v1.html(audio_html, height=0)
    except Exception as e:
        st.error(f"Error in text-to-speech: {e}")


# Function to process and encode an image for the multimodal LLM
def encode_image(image_file):
    try:
        img = Image.open(image_file)
        if img.mode != 'RGB':
            img = img.convert('RGB')
        img.thumbnail((512, 512))
        buffered = BytesIO()
        img.save(buffered, format="JPEG")
        return base64.b64encode(buffered.getvalue()).decode('utf-8')
    except Exception as e:
        st.error(f"Error processing image: {e}")
        return None


# --- INITIALIZE APP STATE AND LANGCHAIN ---
user_db = get_user_db()
conversation_histories = get_conversation_histories()
load_css("static/styles.css")

# Session state variables
for key, default_value in [
    ("logged_in", False), ("user_id", None), ("messages", []),
    ("symptoms_collected", False), ("triage_complete", False),
    ("uploaded_image_b64", None), ("last_uploaded_file", None)
]:
    if key not in st.session_state:
        st.session_state[key] = default_value

# Initialize LangChain models
if "llm_text" not in st.session_state:
    st.session_state.llm_text = ChatGroq(
        groq_api_key=groq_api_key, model_name="llama3-70b-8192", temperature=0.7
    )
if "llm_vision" not in st.session_state:
    st.session_state.llm_vision = ChatGroq(
        groq_api_key=groq_api_key, model_name="llava-llama-3-8b-vision-0-q4", temperature=0.7
    )
if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

# --- PROMPT TEMPLATES AND CHAINS ---
intake_template = """
You are an empathetic medical triage assistant. Your goal is to understand the user's condition.
Based on the current conversation, ask a single, clear, clarifying question to gather more details about their main symptoms, the duration, and severity.
Keep your tone caring and professional. Do not offer diagnoses.

Current conversation:
{chat_history}
Patient input: {patient_input}
AI:
"""
intake_prompt = PromptTemplate(input_variables=["chat_history", "patient_input"], template=intake_template)

triage_template = """
You are a medical triage AI. Based on the collected symptoms and conversation history, perform a preliminary analysis.
The patient has reported the following symptoms: {symptoms}
With the following severity scores: {severity}

Based on this information and the provided possible diagnoses, generate a report with these exact sections:
1. **Symptom Summary:** A brief, clear summary of the patient's symptoms.
2. **Possible Differential Diagnoses:** List the possible conditions based on the RAG query results.
3. **Recommended Triage Level:** Choose one: Non-Urgent, Semi-Urgent, or Urgent.
4. **Reasoning:** Briefly explain your triage recommendation based on the reported symptoms and severity.
5. **Disclaimer:** Add a clear disclaimer that this is not a medical diagnosis and the user should consult a healthcare professional.

RAG Query Results (Possible Diagnoses): {rag_results}
Conversation History:
{chat_history}
"""
triage_prompt = PromptTemplate(input_variables=["symptoms", "severity", "rag_results", "chat_history"],
                               template=triage_template)

intake_chain = intake_prompt | st.session_state.llm_text | StrOutputParser()
triage_chain = triage_prompt | st.session_state.llm_text | StrOutputParser()

# --- UI RENDERING ---
st.markdown('<div class="container">', unsafe_allow_html=True)
if not st.session_state.logged_in:
    # --- AUTHENTICATION UI ---
    st.title("Welcome to Triage Agent")
    tab1, tab2 = st.tabs(["Login", "Signup"])
    with tab1:
        st.subheader("Login")
        login_username = st.text_input("Username", key="login_username", placeholder="Enter username")
        login_password = st.text_input("Password", type="password", key="login_password", placeholder="Enter password")
        if st.button("Login"):
            if login_username in user_db and check_password(login_password, user_db[login_username]["password"]):
                st.session_state.logged_in = True
                st.session_state.user_id = login_username
                if login_username not in conversation_histories:
                    conversation_histories[login_username] = []
                st.session_state.messages = conversation_histories[login_username]
                st.success("Logged in successfully!")
                time.sleep(1)
                st.rerun()
            else:
                st.error("Invalid username or password.")
    with tab2:
        st.subheader("Signup")
        signup_username = st.text_input("New Username", key="signup_username", placeholder="Choose username")
        signup_password = st.text_input("New Password", type="password", key="signup_password",
                                        placeholder="Choose password")
        if st.button("Signup"):
            if signup_username in user_db:
                st.error("Username already exists.")
            elif signup_username and signup_password:
                user_db[signup_username] = {"password": hash_password(signup_password)}
                st.success("Signed up successfully! Please log in.")
            else:
                st.error("Please fill out all fields.")
else:
    # --- MAIN CHATBOT APPLICATION UI ---
    st.title("Multimodal Triage & Intelligent Patient Intake")
    st.write(f"Welcome, {st.session_state.user_id}. Enter your symptoms to begin triage.")

    # --- SIDEBAR ---
    with st.sidebar:
        st.header("Triage Controls")
        if st.button("Logout"):
            for key in list(st.session_state.keys()):
                if key not in ['logged_in', 'user_id']:
                    del st.session_state[key]
            st.session_state.logged_in = False
            st.session_state.user_id = None
            st.rerun()

        st.subheader("Symptom Severity")
        severity_scores = {}
        for symptom in ["Fever", "Chest Pain", "Rash", "Headache"]:
            score = st.slider(f"{symptom} Severity (0-10)", 0, 10, 0, key=f"severity_{symptom}")
            if score > 0:
                severity_scores[symptom.lower()] = score

        st.markdown("<hr>", unsafe_allow_html=True)
        st.header("Upload Symptom Image")
        st.write("If you have a visible symptom like a rash or injury, upload an image.")
        uploaded_file = st.file_uploader("Choose image...", type=["jpg", "png", "jpeg"])

        if uploaded_file is not None:
            if st.session_state.get("last_uploaded_file") != uploaded_file.name:
                with st.spinner("Analyzing image..."):
                    st.session_state.uploaded_image_b64 = encode_image(uploaded_file)
                    st.session_state.last_uploaded_file = uploaded_file.name
                    st.sidebar.image(uploaded_file, caption="Uploaded Symptom Image", use_column_width=True)
                    st.info("Image uploaded successfully. You can now ask questions about it.")

        st.markdown("<hr>", unsafe_allow_html=True)
        st.header("EHR Integration (Placeholder)")
        st.write("Future: Pull patient history.")
        st.text_input("Patient ID", placeholder="Enter patient ID", disabled=True)

    # --- CHAT INTERFACE ---
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # User input
    if prompt := st.chat_input("Describe your symptoms or ask a question:"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = ""
                # Logic for handling multimodal (image + text) input
                if st.session_state.uploaded_image_b64:
                    llm_message_content = [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {
                            "url": f"data:image/jpeg;base64,{st.session_state.uploaded_image_b64}"}}
                    ]
                    full_prompt = HumanMessage(content=llm_message_content)
                    response = st.session_state.llm_vision.invoke([full_prompt]).content
                else:
                    # Logic for handling text-only input
                    st.session_state.memory.chat_memory.clear()
                    for msg in st.session_state.messages:
                        if msg['role'] == 'user':
                            st.session_state.memory.chat_memory.add_user_message(msg['content'])
                        else:
                            st.session_state.memory.chat_memory.add_ai_message(msg['content'])
                    memory_variables = st.session_state.memory.load_memory_variables({})

                    if not st.session_state.symptoms_collected:
                        response = intake_chain.invoke({
                            "chat_history": memory_variables['chat_history'],
                            "patient_input": prompt
                        })
                        if len(st.session_state.messages) > 4 or any(
                                word in prompt.lower() for word in ["that's all", "enough", "done"]):
                            st.session_state.symptoms_collected = True
                            st.info("Thank you. I have enough information to generate a preliminary report.")

                    if st.session_state.symptoms_collected and not st.session_state.triage_complete:
                        all_symptoms = " ".join(
                            [m['content'] for m in st.session_state.messages if m['role'] == 'user'])
                        rag_results = mock_rag_query(all_symptoms)
                        severity = "; ".join(
                            [f"{k}: {v}/10" for k, v in
                             severity_scores.items()]) if severity_scores else "Not specified"

                        report = triage_chain.invoke({
                            "symptoms": all_symptoms, "severity": severity,
                            "rag_results": ", ".join(rag_results) or "None found",
                            "chat_history": memory_variables['chat_history']
                        })
                        response = report
                        st.session_state.triage_complete = True
                        conversation_histories[st.session_state.user_id] = st.session_state.messages

                st.markdown(response)
                st.session_state.messages.append({"role": "assistant", "content": response})
                text_to_speech_autoplay(response)

                # After processing an image, clear it so it's not sent with every subsequent message
                if st.session_state.uploaded_image_b64:
                    st.session_state.uploaded_image_b64 = None
                    st.session_state.last_uploaded_file = None
                    st.info("Image analysis complete. You can upload another or continue with text.")

    # --- RESET BUTTON ---
    if st.button("Start New Triage Conversation"):
        st.session_state.messages = []
        st.session_state.symptoms_collected = False
        st.session_state.triage_complete = False
        st.session_state.memory.clear()
        st.session_state.uploaded_image_b64 = None
        st.session_state.last_uploaded_file = None
        st.rerun()

st.markdown('</div>', unsafe_allow_html=True)