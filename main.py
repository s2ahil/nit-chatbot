
import os
import json

from dotenv import load_dotenv
from fastapi import FastAPI, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from groq import Groq

# Load environment variables
load_dotenv()

API_KEY = os.getenv("GROQ_API_KEY")

if not API_KEY:
    raise RuntimeError("GROQ_API_KEY is missing from .env file")

# Initialize Groq client
client = Groq(api_key=API_KEY)

MODEL_NAME = "openai/gpt-oss-120b"

app = FastAPI()

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request schema
class Input(BaseModel):
    request_data: str


# Common function to generate responses
def generate_response(messages, json_mode=False):
    kwargs = {
        "model": MODEL_NAME,
        "messages": messages
    }

    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    response = client.chat.completions.create(**kwargs)

    answer = response.choices[0].message.content

    if not answer:
        raise ValueError("Groq returned an empty response")

    return answer


# Health check
@app.get("/")
def first():
    return {"message": "Hello, World!"}


# Generate English response
@app.post("/")
def generate_text(request_data: str = Form(...)):
    try:
        messages = [
            {
                "role": "system",
                "content": """
                You are Kishan Mitra, a helpful agricultural assistant.

                Answer farmers' questions accurately and clearly
                in simple English.

                Focus on Indian agriculture, farming practices,
                government schemes, crops, fertilizers and irrigation.

                Never invent government scheme details, eligibility
                conditions, subsidy amounts or deadlines.

                If you are uncertain, clearly mention that the farmer
                should verify the information with an official source.
                """
            },
            {
                "role": "user",
                "content": request_data
            }
        ]

        answer = generate_response(messages)

        return {
            "generated_text": answer
        }

    except Exception as e:
        print("GROQ ERROR:", repr(e))
        raise HTTPException(
            status_code=500,
            detail=f"Error generating text: {str(e)}"
        )


# Generate English and Hindi responses
@app.post("/json")
def generate_text_with_translation(request_data: Input):
    try:
        prompt = f"""
        You are Kishan Mitra, a multilingual agricultural assistant.

        The user can provide input in Hindi, English,
        or a mixture of both languages.

        Understand the user's input correctly.

        Generate a helpful and accurate response in English.
        Then translate that response into natural Hindi.

        IMPORTANT FORMATTING RULES:

        1. Always format the English response as bullet points.
        2. Every English bullet point MUST start with '* '.
        3. Translate every English bullet point into Hindi.
        4. The Hindi response must have the same number of bullet points.
        5. Every Hindi bullet point MUST also start with '* '.
        6. Do not return plain paragraphs.
        7. Preserve agricultural terms, scheme names,
           numbers and important factual details.
        8. Never invent government scheme details or figures.
        9. If uncertain, clearly mention that the information
           should be verified with an official source.

        Return a valid JSON object with exactly these two keys:

        {{
            "generated_text": "English bullet points",
            "hindi_translation": "Hindi bullet points"
        }}

        Both values must be strings.

        User input:
        {request_data.request_data}
        """

        messages = [
            {
                "role": "user",
                "content": prompt
            }
        ]

        answer = generate_response(messages, json_mode=True)

        result = json.loads(answer)

        generated_text = result["generated_text"]
        hindi_translation = result["hindi_translation"]

        if not isinstance(generated_text, str):
            raise ValueError("English response must be a string")

        if not isinstance(hindi_translation, str):
            raise ValueError("Hindi translation must be a string")

        if not generated_text.strip() or not hindi_translation.strip():
            raise ValueError("Groq returned an empty translation")

        return {
            "generated_text": generated_text,
            "hindi_translation": hindi_translation
        }

    except json.JSONDecodeError as e:
        print("JSON ERROR:", repr(e))
        raise HTTPException(
            status_code=502,
            detail="Groq returned invalid JSON"
        )

    except Exception as e:
        print("GROQ ERROR:", repr(e))
        raise HTTPException(
            status_code=500,
            detail=f"Error processing request: {str(e)}"
        )
