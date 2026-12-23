
import os
import json

from dotenv import load_dotenv
from fastapi import FastAPI, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from google import genai

# Load environment variables
load_dotenv()

API_KEY = os.getenv("GOOGLE_API_KEY")

if not API_KEY:
    raise RuntimeError("GOOGLE_API_KEY is missing from .env file")

# Initialize Gemini client
client = genai.Client(api_key=API_KEY)

MODEL_NAME = "gemini-3.5-flash-lite"

app = FastAPI()

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Change to frontend URL in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request schema
class Input(BaseModel):
    request_data: str


# Health check
@app.get("/")
def first():
    return {"message": "Hello, World!"}


# Generate English response
@app.post("/")
def generate_text(request_data: str = Form(...)):
    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=request_data
        )

        if not response.text:
            raise HTTPException(
                status_code=502,
                detail="Gemini returned an empty response"
            )

        return {
            "generated_text": response.text
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error generating text: {str(e)}"
        )


# Generate English and Hindi responses
@app.post("/json")
def generate_text_with_translation(request_data: Input):
    try:
        prompt = f"""
        You are a multilingual AI assistant.
        
        The user can provide input in Hindi, English,
        or a mixture of both languages.
        
        Understand the user's input correctly.
        
        Generate a helpful and accurate response in English.
        Then translate that response into natural Hindi.
        
        IMPORTANT FORMATTING RULES:
        
        1. Always format the English response as bullet points.
        2. Every bullet point MUST start with '* '.
        3. Translate every English bullet point into Hindi.
        4. The Hindi response must have the same number of bullet points.
        5. Every Hindi bullet point MUST also start with '* '.
        6. Do not return plain paragraphs.
        
        Return strictly valid JSON with these two keys:
        
        {{
            "generated_text": "English bullet points",
            "hindi_translation": "Hindi bullet points"
        }}

        User input:
        {request_data.request_data}
        """

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config={
                "response_mime_type": "application/json"
            }
        )

        if not response.text:
            raise HTTPException(
                status_code=502,
                detail="Gemini returned an empty response"
            )

        result = json.loads(response.text)

        return {
            "generated_text": result["generated_text"],
            "hindi_translation": result["hindi_translation"]
        }

    except HTTPException:
        raise

    except (json.JSONDecodeError, KeyError) as e:
        raise HTTPException(
            status_code=502,
            detail=f"Invalid response from Gemini: {str(e)}"
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing request: {str(e)}"
        )
