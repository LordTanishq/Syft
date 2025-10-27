import json
import re
from typing import List, Dict, Tuple

import requests


def _extract_fenced_json(text: str) -> str:
    """Extract JSON from a ```json ... ``` fenced block if present."""
    # Look for ```json\n...\n``` first
    m = re.search(r"```\s*json\s*([\s\S]*?)```", text, re.IGNORECASE)
    if m:
        candidate = m.group(1).strip()
        return candidate
    # Look for any fenced block
    m = re.search(r"```\s*([\s\S]*?)```", text)
    if m:
        candidate = m.group(1).strip()
        return candidate
    return ""


def _extract_first_brace_object(text: str) -> str:
    """Extract the first balanced {...} JSON object using a brace counter (ignores braces inside quotes)."""
    start = text.find('{')
    if start == -1:
        return ""
    i = start
    depth = 0
    in_str = False
    esc = False
    while i < len(text):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == '\\':
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    return text[start:i+1]
        i += 1
    return ""


def _extract_json_block(text: str) -> str:
    """Best-effort extraction of the first JSON object from free-form text.
    Strategy: try direct parse -> fenced code block -> balanced braces -> fallback empty.
    """
    # Aggressively strip all leading/trailing whitespace first
    text = text.strip()
    # Try simple parse first
    try:
        json.loads(text)
        return text
    except Exception:
        pass
    # Try fenced JSON block
    fenced = _extract_fenced_json(text)
    if fenced:
        try:
            json.loads(fenced)
            return fenced
        except Exception:
            # Try to find brace object inside fenced content
            inner = _extract_first_brace_object(fenced)
            if inner:
                return inner
    # Fallback: find first balanced brace object in the full text
    inner = _extract_first_brace_object(text)
    if inner:
        return inner
    return "{}"


def llm_extract_key_facts(
    scenes: List[Dict],
    top_n: int = 10,
    model: str = "mistral",
    endpoint: str = "http://localhost:11434/api/chat",
    timeout: int = 120,
) -> Tuple[List[str], List[str]]:
    """
    Use a local LLM (e.g., Ollama with Mistral) to extract candidate key facts and characters.
    Returns (key_facts, characters).

    The LLM is instructed to output strict JSON to simplify parsing.
    """
    scenes_text = []
    for s in scenes:
        scenes_text.append(
            f"Scene {s['id']}\nTitle: {s['title']}\nText: {s['text']}\n---"
        )
    joined = "\n\n".join(scenes_text)

    system_prompt = (
        "You are an expert information extractor for fiction stories. "
        "Identify important facts (objects, artifacts, locations, events) and character names. "
        "Avoid generic words. Return clean, concise phrases."
    )
    user_prompt = (
        "Extract up to {top_n} KEY FACTS (non-person entities) and all CHARACTER NAMES from the story scenes below.\n"
        "Rules:\n"
        "- KEY FACTS should be objects, places, artifacts, events or unique terms, not person names.\n"
        "- Characters should be PERSON names only.\n"
        "- Prefer multi-word proper nouns over single common words.\n"
        "- Output STRICT JSON with this schema (and nothing else):\n"
        "  {{\n    \"key_facts\": [\"...\"],\n    \"characters\": [\"...\"]\n  }}\n\n"
        "Scenes:\n" + joined
    ).format(top_n=top_n)

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        # Ask Ollama to enforce pure JSON output
        "format": "json",
        # Temperature low to keep outputs consistent
        "options": {"temperature": 0.2},
    }

    try:
        # Try /api/chat first
        resp = requests.post(endpoint, json=payload, timeout=timeout)
        if resp.status_code == 404:
            raise RuntimeError("/api/chat not supported (404)")
        if resp.status_code == 500:
            # Print error details for 500 errors
            try:
                error_data = resp.json()
                print(f"[ERROR] Ollama returned 500: {error_data}")
            except:
                print(f"[ERROR] Ollama returned 500: {resp.text[:500]}")
        resp.raise_for_status()
        data = resp.json()
        content = data.get("message", {}).get("content", "{}")
        json_text = _extract_json_block(content)
        obj = json.loads(json_text)
        key_facts = [s.strip() for s in obj.get("key_facts", []) if isinstance(s, str) and s.strip()]
        characters = [s.strip() for s in obj.get("characters", []) if isinstance(s, str) and s.strip()]
        # Deduplicate while preserving order
        def dedupe(lst):
            seen = set()
            out = []
            for x in lst:
                if x not in seen:
                    out.append(x)
                    seen.add(x)
            return out
        return dedupe(key_facts)[:top_n], dedupe(characters)
    except Exception as e:
        # Try fallback to /api/generate (older Ollama)
        try:
            # Derive generate endpoint
            if "/api/chat" in endpoint:
                gen_endpoint = endpoint.replace("/api/chat", "/api/generate")
            elif endpoint.endswith("/api"):
                gen_endpoint = endpoint + "/generate"
            else:
                # Best-effort: append /api/generate
                gen_endpoint = endpoint.rstrip("/") + "/api/generate"

            gen_payload = {
                "model": model,
                "prompt": system_prompt + "\n\n" + user_prompt,
                "stream": False,
                # Enforce JSON formatting in generate mode too
                "format": "json",
                "options": {"temperature": 0.2},
            }
            resp2 = requests.post(gen_endpoint, json=gen_payload, timeout=timeout)
            resp2.raise_for_status()
            data2 = resp2.json()
            # /api/generate returns {'response': '...'}
            content2 = data2.get("response", "{}")
            json_text2 = _extract_json_block(content2)
            obj2 = json.loads(json_text2)
            key_facts = [s.strip() for s in obj2.get("key_facts", []) if isinstance(s, str) and s.strip()]
            characters = [s.strip() for s in obj2.get("characters", []) if isinstance(s, str) and s.strip()]

            def dedupe(lst):
                seen = set()
                out = []
                for x in lst:
                    if x not in seen:
                        out.append(x)
                        seen.add(x)
                return out
            return dedupe(key_facts)[:top_n], dedupe(characters)
        except Exception as e2:
            # Print a short diagnostic without dumping entire content
            try:
                snippet = (locals().get("content", "") or locals().get("content2", ""))[:200].replace('\n', ' ')
                print(f"LLM extraction failed: {e}; fallback failed: {e2}. Snippet: {snippet}...")
            except Exception:
                print(f"LLM extraction failed: {e}; fallback failed: {e2}")
            return [], []
