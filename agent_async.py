#!/usr/bin/env python3
import os
import base64
import argparse
import json

from agents import Agent, Runner, AsyncOpenAI, OpenAIChatCompletionsModel
from agents.tool import function_tool

from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

if not GEMINI_API_KEY:
    raise RuntimeError("Please set GEMINI_API_KEY in your environment")

# AsyncOpenAI client pointed to Gemini
external_client = AsyncOpenAI(
    api_key=GEMINI_API_KEY,
    base_url=GEMINI_BASE_URL
)
llm_model = OpenAIChatCompletionsModel(
    model="gemini-2.5-flash",
    openai_client=external_client
)

@function_tool
def treatment_lookup(diagnosis: str) -> str:
    d = diagnosis.lower()
    if "fung" in d or "blight" in d or "mold" in d:
        return ("Likely fungal disease. 1) Remove badly affected leaves, 2) Apply copper or neem-based fungicide, "
                "3) Avoid overhead watering and ensure airflow.")
    if "aphid" in d or "whitefly" in d or "pest" in d or "insect" in d:
        return ("Likely pest infestation. 1) Spray neem oil / insecticidal soap, 2) Introduce beneficial insects, "
                "3) Monitor weekly.")
    if "nitrogen" in d or ("yellow" in d and "leaf" in d):
        return ("Possible nutrient deficiency (nitrogen / iron). 1) Soil test, 2) Balanced NPK fertilizer or foliar feed.")
    return "Treatment unclear; consider clearer images or local agronomist consultation."

@function_tool
def gemini_image_diagnose(image_path: str, question: str) -> str:
    try:
        with open(image_path, "rb") as f:
            img_bytes = f.read()
    except Exception as e:
        return f"ERROR: could not read image at {image_path}: {e}"
    snippet = base64.b64encode(img_bytes[:512]).decode("utf-8")
    # fallback via OpenAI-compatible Gemini call
    import requests
    endpoint = GEMINI_BASE_URL.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {GEMINI_API_KEY}",
        "Content-Type": "application/json",
    }
    system_msg = (
        "You are a plant pathology expert. Use the attached image snippet and question to diagnose crop issues."
    )
    payload = {
        "model": "gemini-2.5-flash",
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": f"{question}\n(base64_snippet){snippet}"}
        ],
    }
    resp = requests.post(endpoint, headers=headers, json=payload, timeout=30)
    resp.raise_for_status()
    j = resp.json()
    choice = j.get("choices", [{}])[0]
    text = choice.get("message", {}).get("content")
    if not text:
        text = choice.get("text") or json.dumps(j)
    return text

agent_instructions = (
    "You are AI Crop Doctor. You call gemini_image_diagnose to get diagnosis from the image, "
    "then call treatment_lookup to get advice. Return just the final advice in plaintext."
)

agent = Agent(
    name="AI Crop Doctor",
    instructions=agent_instructions,
    model=llm_model
)
agent.tools.append(gemini_image_diagnose)
agent.tools.append(treatment_lookup)

async def async_run(image_path: str, question: str):
    prompt = (
        f"Farmer uploads image path: {image_path}\n"
        f"Question: {question}\n"
        "Please diagnose and give short advice."
    )
    result = await Runner.run(agent, prompt)
    # Use result.final_output to get the clean textual output
    print(result.final_output)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to image file")
    parser.add_argument("--question", default="Please diagnose this crop image.", help="Farmer description")
    args = parser.parse_args()
    import asyncio
    asyncio.run(async_run(args.image, args.question))
