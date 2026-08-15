from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel
from google import genai
import os
from dotenv import load_dotenv

# Load API key
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")

# Initialize Gemini client
client = genai.Client(api_key=API_KEY)

# Initialize FastAPI
app = FastAPI(title="AI Text Transformer")

# CORS
origins = [
    "http://localhost:5173",  
    "http://127.0.0.1:5173",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request schema
class TransformRequest(BaseModel):
    text: str
    task: str

# Task prompts with clean sentence instructions
TASK_PROMPTS = {
    "summarize": "Summarize this text in one clean sentence without lists or formatting: {text}",
    "paraphrase": "Paraphrase this text into one clear, natural sentence: {text}",
    "grammar": "Correct the grammar and spelling of this text and return a single clean sentence: {text}",
    "tone_formal": "Rewrite this text in a formal tone as one clean sentence: {text}",
    "tone_casual": "Rewrite this text in a casual tone as one clean sentence: {text}",
    "tone_professional": "Rewrite this text in a professional tone as one clean sentence: {text}",
    "translate": "Translate this text to English in a single clean sentence: {text}",
    "translate_tamil": "Translate this text to Tamil in a single clean sentence: {text}",
    "bullet": "Convert this text into concise bullet points separated by commas (single line): {text}",
    "resume": "Rewrite this as a professional resume bullet/section in one clean sentence: {text}",
    "email": "Rewrite this text as a professional email in one clean sentence: {text}",
}

@app.post("/transform", response_class=PlainTextResponse)
async def transform_text(request: TransformRequest):
    task = request.task.lower()
    if task not in TASK_PROMPTS:
        return f"Invalid task: {request.task}"

    prompt = TASK_PROMPTS[task].format(text=request.text)

    try:
        response = client.models.generate_content(
            model="gemini-flash-latest",
            contents=prompt
        )
        return response.text  # just the plain text

    except Exception as e:
        return f"Error: {str(e)}"
