#!/usr/bin/env python3
"""
agent_cli.py

Run a simple Agent-backed CLI that:
- Registers two tools: gemini_image_diagnose (calls Gemini if available) and treatment_lookup (rule-based).
- Creates an Agent using OpenAIChatCompletionsModel backed by AsyncOpenAI pointed to Gemini.
- Runs the agent synchronously via Runner.run_sync.

Usage:
    export GEMINI_API_KEY="ya...your_key..."
    python agent_cli.py --image path/to/leaf.jpg --question "My tomato leaves have brown spots"
"""

import os
import base64
import argparse
import json
import requests
from typing import Optional
from fastapi import FastAPI, Request
from agents import set_tracing_disabled

# Agents SDK primitives (follow the docs / your sample)
from agents import Agent, Runner, AsyncOpenAI, OpenAIChatCompletionsModel
from agents import function_tool

# load env (optional .env)
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

if not GEMINI_API_KEY:
    raise RuntimeError("Please set GEMINI_API_KEY in your environment (export GEMINI_API_KEY=...)")

set_tracing_disabled(True)

app = FastAPI()

# @app.post("/diagnose")
# async def diagnose(request: Request):
#     data = await request.json()
#     return diagnose_image(data["image"], data["question"])

# ---------------------------
# 1) Create external model client (Gemini via OpenAI-compatible API)
# ---------------------------
external_client = AsyncOpenAI(
    api_key=GEMINI_API_KEY,
    base_url=GEMINI_BASE_URL
)

# Use OpenAI Chat Completions shape with the external client (matches your sample).
llm_model = OpenAIChatCompletionsModel(
    model="gemini-2.5-flash",   # change if you have a different gemini model
    openai_client=external_client
)

# ---------------------------
# 2) Tools (function_tool)
# ---------------------------

@function_tool
def treatment_lookup(diagnosis: str) -> str:
    """
    Look up simple treatments for a short diagnosis string.
    Args:
        diagnosis: short text diagnosis from image/text analysis
    Returns:
        short actionable treatment steps
    """
    d = diagnosis.lower()
    if "fung" in d or "blight" in d or "mold" in d:
        return ("Likely fungal disease. 1) Remove badly affected leaves, 2) Apply copper or neem-based fungicide as per label, "
                "3) Avoid overhead watering and increase airflow.")
    if "aphid" in d or "whitefly" in d or "pest" in d or "insect" in d:
        return ("Likely pest infestation. 1) Spray neem oil or insecticidal soap, 2) Introduce beneficial insects (ladybugs), "
                "3) Monitor and repeat as needed.")
    if "nitrogen" in d or "yellow" in d and "leaf" in d:
        return ("Looks like nutrient deficiency (possible nitrogen/iron). 1) Perform a soil test, 2) Apply balanced NPK fertilizer or foliar feed.")
    # fallback
    return "No exact match found. Recommend taking multiple clear photos (leaf front/back, whole plant) and/or consult local extension."

@function_tool
def gemini_image_diagnose(image_path: str, question: str) -> str:
    """
    Diagnoses an image using Gemini if possible.
    - First tries to call google.genai (if installed).
    - If genai not available, falls back to a REST call to the Gemini OpenAI-compatible chat/completions endpoint,
      embedding a short base64 snippet (works as a best-effort fallback; for robust multimodal use google-genai).
    Args:
        image_path: local path to image file
        question: farmer question / context
    Returns:
        short diagnosis string
    """
    # read file
    try:
        with open(image_path, "rb") as f:
            img_bytes = f.read()
    except Exception as e:
        return f"ERROR: could not read image {image_path}: {e}"

    # try google.genai if installed (preferred for real multimodal)
    try:
        from google import genai
        gclient = genai.Client(api_key=GEMINI_API_KEY)
        # NOTE: genai library request shapes change across versions. Example below is a high-level pattern.
        # You may need to adjust to your installed genai version. This is the recommended path for true multimodal calls.
        request = {
            "model": "gemini-2.5-flash",
            "input": {
                "text": question or "Please diagnose the attached crop image.",
                "attachments": [
                    {
                        "type": "image",
                        "mime_type": "image/jpeg",
                        "data": base64.b64encode(img_bytes).decode("utf-8"),
                    }
                ],
            },
        }
        # many genai clients expose generate(...) or a similarly-named call:
        resp = gclient.generate(request)
        # Try to extract text conservatively:
        if hasattr(resp, "text"):
            return resp.text
        # fallback to stringify
        return str(resp)
    except Exception:
        # genai not available or failed — fallback to OpenAI-compatible POST
        try:
            # Include a very short base64 snippet so the model knows there's an image.
            snippet = base64.b64encode(img_bytes[:512]).decode("utf-8")
            endpoint = GEMINI_BASE_URL.rstrip("/") + "/chat/completions"
            headers = {
                "Authorization": f"Bearer {GEMINI_API_KEY}",
                "Content-Type": "application/json"
            }
            system_msg = (
                "You are an expert plant pathologist. When asked, you may call the tool 'gemini_image_diagnose' "
                "to analyze a provided image. If an image_path is provided, call the image analyzer. "
                "Return a concise diagnosis and confidence."
            )
            payload = {
                "model": "gemini-2.5-flash",
                "messages": [
                    {"role": "system", "content": system_msg},
                    {"role": "user",
                     "content": f"{question}\nImage path provided to tool. (base64-snippet-start){snippet}(base64-snippet-end)"}
                ],
                # optionally: "reasoning_effort":"low"
            }
            r = requests.post(endpoint, headers=headers, json=payload, timeout=30)
            r.raise_for_status()
            j = r.json()
            # attempt to extract a good textual reply:
            choice = j.get("choices", [{}])[0]
            # choice may have a message
            text = choice.get("message", {}).get("content")
            if not text:
                # try other shapes
                text = choice.get("text") or json.dumps(j)
            return text
        except Exception as e:
            # Last resort: return a simple, best-effort label using local heuristics (very limited)
            return f"ERROR: multimodal call failed: {e}. Please ensure 'google-genai' is installed or provide a URL."

# ---------------------------
# 3) Create the Agent & attach tools
# ---------------------------
agent_instructions = (
    "You are AI Crop Doctor. Your job: diagnose crop problems and produce a short JSON object with keys "
    "'diagnosis' (brief), 'confidence' (low|med|high), and 'advice' (2-3 short actionable steps). "
    "You have two tools available: 'gemini_image_diagnose(image_path, question)' and 'treatment_lookup(diagnosis)'. "
    "When given an image_path, call the image tool to obtain a diagnosis, then call treatment_lookup to produce final advice."
)

agent = Agent(
    name="AI Crop Doctor",
    instructions=agent_instructions,
    model=llm_model
)

# register tools on agent (function_tool returns a FunctionTool object)
agent.tools.append(gemini_image_diagnose)
agent.tools.append(treatment_lookup)

# ---------------------------
# 4) CLI entry & run (sync)
# ---------------------------
def run_cli(image_path: str, question: str):
    prompt = (
        f"Farmer uploads image_path: {image_path}\n"
        f"Question: {question}\n"
        "Please diagnose using the attached image (call the image tool) and return a concise JSON output."
    )

    print("Running agent (this will block until the agent returns)...")
    result = Runner.run_sync(starting_agent=agent, input=prompt)
    # Runner.run_sync returns a RunResult; common attribute: final_output
    out = getattr(result, "final_output", None) or getattr(result, "output_text", None) or str(result)
    print("\n=== AGENT FINAL OUTPUT ===\n")
    print(out)
    print("\n=== RAW RUN RESULT ===\n")
    # Only pretty-print the run result if it is serializable
    try:
        print(result.__dict__)
    except Exception:
        pass

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="Path to crop image (jpg/png)")
    ap.add_argument("--question", required=False, default="Please diagnose this crop image.", help="Farmer question/short description")
    args = ap.parse_args()

    run_cli(args.image, args.question)



