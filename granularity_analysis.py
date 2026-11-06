import json
import os

import openai


def _build_client(api_key=None, base_url=None, timeout=90.0, max_retries=2):
    kwargs = {
        "api_key": api_key or os.getenv("OPENAI_API_KEY", "EMPTY"),
        "timeout": timeout,
        "max_retries": max_retries,
    }
    resolved_base_url = base_url or os.getenv("REMEM_LLM_BASE_URL")
    if resolved_base_url:
        kwargs["base_url"] = resolved_base_url
    return openai.OpenAI(**kwargs)


def classify_question(
    question,
    api_key=None,
    model=None,
    base_url=None,
    extra_body=None,
    client=None,
):
    client = client or _build_client(api_key, base_url)
    prompt = f"""You are an expert video understanding assistant. Your task is to analyze the **Temporal Granularity** required to answer the user's question.
    Output a continuous float value between 0.0 and 1.0, representing the degree of "Short-term vs. Long-term" focus.
    Definitions and reference anchors (You may output ANY float value in between):
    
    Short Term Focus (→ 1.0): 
    - Focuses on immediate details, specific actions, or instantaneous events.
    - Emphasizes a quick understanding of a specific scene or object.
    - Can usually be answered using a single frame or frames from very closely spaced time intervals.
    - Keywords: Visual attributes, object counting, OCR, momentary micro-actions.

    Long Term Focus (→ 0.0): 
    - Focuses on overall plot development, character changes, or relationships spanning a long period.
    - Emphasizes a comprehensive understanding of the video's overall content and themes.
    - Requires combining frame information from multiple distant time periods.
    - Keywords: Causality ("Why"), Plot summary, Evolution, Abstract themes.

Please generate the degree value of "Short-term vs. Long-term" for this query.
Question: {question}
Provide your response in the form of a float value between 0.0 and 1.0:
"""
    request = {
        "model": model or os.getenv("REMEM_LLM_MODEL", "gpt-4o"),
        "messages": [{"role": "user", "content": prompt}],
    }
    if extra_body is None:
        raw_extra_body = os.getenv("REMEM_EXTRA_BODY_JSON")
        extra_body = json.loads(raw_extra_body) if raw_extra_body else None
    if extra_body:
        request["extra_body"] = extra_body
    response = client.chat.completions.create(**request)
    content = response.choices[0].message.content.strip()

    if content.startswith("```python"):
        content = content[len("```python"):].strip()
    if content.endswith("```"):
        content = content[:-3].strip()
    return content
