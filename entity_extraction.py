import openai
import ast
import json
import os
import re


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


def _coerce_keyword_list(value):
    if isinstance(value, dict):
        for key in ("keywords", "entities", "entity_keywords"):
            if key in value:
                return _coerce_keyword_list(value[key])
    if isinstance(value, (list, tuple)):
        keywords = [str(item).strip() for item in value if str(item).strip()]
        if keywords:
            return keywords
    raise ValueError("model output is not a non-empty list of keywords")


def _parse_keyword_output(content):
    text = str(content or "").strip()
    if not text:
        raise ValueError("model returned empty content")

    cleaned = re.sub(r"^```(?:json|python)?\s*", "", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    candidates = [cleaned]
    start, end = cleaned.find("["), cleaned.rfind("]")
    if start >= 0 and end > start:
        candidates.append(cleaned[start : end + 1])

    for candidate in candidates:
        for loader in (json.loads, ast.literal_eval):
            try:
                return _coerce_keyword_list(loader(candidate))
            except (ValueError, SyntaxError, TypeError, json.JSONDecodeError):
                continue
    raise ValueError(f"could not parse keyword list from: {text[:500]!r}")


def classify_question(
    question,
    candidates,
    api_key=None,
    model=None,
    base_url=None,
    extra_body=None,
    client=None,
):
    client = client or _build_client(api_key, base_url)
    
    prompt = f"""
You are an expert in visual perception and long-term knowledge reasoning.
Task: Generate 3-5 high-quality "Visual Entities" (keywords) to help a video model locate the specific frames needed to distinguish between the given candidates.

Question: {question}
Candidates: {candidates}

Strategic Reasoning Instructions:
1. Identify the 'Core Objects' mentioned in the candidates.
2. For each object, translate it into its 'Visual Signature' (shape, color, or distribution) based on common world knowledge. 
3. Focus on 'Discriminative Features': What visual details would confirm one candidate over the others?
4. Ensure the keywords cover all potential evidence needed to answer the question.

Output Requirement:
- Return ONLY a valid JSON array of strings, for example ["red car", "road", "driver"].
- Each keyword should be a short, visually descriptive phrase.
- DO NOT provide any conversation or explanation.

Output:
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
    
    content = response.choices[0].message.content
    try:
        return _parse_keyword_output(content)
    except ValueError as first_error:
        repair_prompt = f"""Convert the following output into a valid JSON array of 3-5 short visual keyword strings.
Return ONLY the JSON array. Do not add Markdown or explanation.

Raw output:
{str(content)[:6000]}
"""
        repair_request = {
            "model": model or os.getenv("REMEM_LLM_MODEL", "gpt-4o"),
            "messages": [{"role": "user", "content": repair_prompt}],
        }
        if extra_body:
            repair_request["extra_body"] = extra_body
        repaired = client.chat.completions.create(**repair_request)
        try:
            return _parse_keyword_output(repaired.choices[0].message.content)
        except ValueError as second_error:
            raise ValueError(
                f"entity keyword parsing failed after repair: {second_error}"
            ) from first_error
