# AI Study Assistant — Powered by Llama 3.3 (FREE)

Upload your lecture notes → Get AI-generated Summaries, Flashcards, Quizzes & Q&A
Powered by **Llama 3.3 70B** via **Groq API** (100% free, no credit card needed)

## Quick Start (Do This in Order)

### Step 1 — Get Your FREE Groq API Key (2 minutes)
1. Go to **https://console.groq.com**
2. Sign up with Google or email (free)
3. Click **"API Keys"** → **"Create API Key"**
4. Copy the key (starts with `gsk_...`)

### Step 2 — Set Up the Project
```bash
# Go into the project folder
cd ai_study_assistant_v2

# Create virtual environment
python -m venv venv

# Activate it:
# Windows:
venv\Scripts\activate
```

### Step 3 — Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Add Your API Key
```bash
# Copy the template
cp .env.example .env
```
Open `.env` in any text editor and replace the placeholder:
```
GROQ_API_KEY=gsk_paste_your_actual_key_here
```

### Step 5 — Run the App
```bash
python app.py
```
You should see:
```
Database ready.
Groq API key loaded (gsk_abc123...)
Starting at http://127.0.0.1:5000
```

### Step 6 — Open in Browser
Go to: **http://127.0.0.1:5000**

---

## Project Files

| File               |                 Purpose                   |
|--------------------|-------------------------------------------|
| `app.py`           | Entry point — run this to start the server|
| `models.py`        | Database tables (SQLite)                  |
| `ai_engine.py`     | All AI logic — calls Groq/Llama API       |
| `routes.py`        | All web page routes                       | 
| `templates/`       | HTML pages                                |
| `requirements.txt` | Python packages to install                |
| `.env.example`     | Template for your API key                 |



## Troubleshooting

| Problem               |                      Fix                        |
|-----------------------|-------------------------------------------------|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt`           |
| `AuthenticationError` | Check your GROQ_API_KEY in `.env` file          |
| `PDF text is empty`   | Use a text-based PDF or paste the text manually |
| `Port 5000 in use`    | Change `port=5000` to `port=5001` in `app.py`   |
| `rate_limit_exceeded` | Wait 1 minute (free tier has rate limits)       |


## Features

-  Upload PDF or paste text
-  AI-powered Summary (overview + key points + key terms)
-  Interactive Flashcards (flip animation, shuffle)
-  Multiple-choice Quiz (easy/medium/hard, 3-10 questions)
-  Ask any question about your notes
-  Quiz history tracking
-  Works completely FREE with Groq API
