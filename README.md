# Multimodal Triage & Intelligent Patient Intake Agent

A Streamlit app for AI-powered medical triage using the Groq API. Features login/signup, symptom severity input, triage history, and a modern UI with Tailwind CSS via CDN.

## Features
- **Login/Signup**: Secure user authentication with hashed passwords.
- **Conversational Intake**: Empathetic symptom collection via Groq-powered chat.
- **Triage Report**: Symptom summary, differential diagnoses, and triage level (Non-Urgent, Semi-Urgent, Urgent).
- **Symptom Severity**: Sliders to quantify symptom intensity.
- **Triage History**: View past triage reports.
- **UI**: Interactive design with Tailwind CSS, gradients, and collapsible sidebar.
- **Caching**: Persists user data and conversations in-memory (demo only).

## Prerequisites
- Python 3.8+
- Groq API key from [console.groq.com](https://console.groq.com)
- Install dependencies: `pip install -r requirements.txt`

## Setup
1. Clone the repo: `git clone https://github.com/your-username/triage-agent-app.git`
2. Navigate: `cd triage-agent-app`
3. Create `.env`: