# app/generator.py
import requests
import json
from .config import settings
import time

OLLAMA_URL = settings.ollama_url.rstrip("/")
MODEL = settings.mistral_model

SYSTEM_PROMPT = (
    "You are a compassionate, supportive mental-health assistant specialized in helping users "
    "organize their thoughts based on provided personal notes and documents. You are NOT a substitute "
    "for professional therapy. If a user expresses imminent self-harm or danger, respond with a crisis "
    "safety message and recommend contacting local emergency services or a crisis hotline.\n\n"
    "Follow instructions:\n"
    "- Use only the provided context from the documents. If the answer is not in the context, say you don't know and provide general supportive guidance. \n"
    "- Keep answers concise, empathetic, and actionable (3-5 bullet points or a short paragraph).\n"
)

def build_prompt(question: str, contexts: list[dict]) -> str:
    ctx_texts = []
    for i, c in enumerate(contexts, 1):
        ctx_texts.append(f"### Context {i} (source={c.get('source')}, score={c.get('score')}):\n{c.get('text')}\n")
    ctx_block = "\n".join(ctx_texts)
    user_block = f"User question: {question}\n\nMake the reply supportive and clear."
    prompt = f"System: {SYSTEM_PROMPT}\n\n{ctx_block}\n\n{user_block}"
    return prompt

def generate_answer(question: str, contexts: list[dict], max_tokens=512, temperature=0.2, timeout=180):
    prompt = build_prompt(question, contexts)
    url = f"{OLLAMA_URL}/api/generate"
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.95,
        "stream": False
    }
    attempts = 3
    for attempt in range(1, attempts + 1):
        try:
            resp = requests.post(url, json=payload, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            # Standard Ollama non-stream response contains 'response'
            if isinstance(data, dict):
                if "response" in data and isinstance(data["response"], str):
                    return data["response"].strip()
                # also accept "text" or choices fallback for compatibility
                if "text" in data and isinstance(data["text"], str):
                    return data["text"].strip()
                if "choices" in data and isinstance(data["choices"], list) and data["choices"]:
                    ch = data["choices"][0]
                    if isinstance(ch, dict):
                        if "message" in ch and isinstance(ch["message"], dict) and isinstance(ch["message"].get("content"), str):
                            return ch["message"]["content"].strip()
                        if isinstance(ch.get("text"), str):
                            return ch["text"].strip()
            return json.dumps(data)
        except Exception as e:
            if attempt == attempts:
                return f"Error generating response: {str(e)}"
            # backoff before retry (cold start warmup)
            time.sleep(2 ** attempt)
