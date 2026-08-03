from __future__ import annotations

import base64
import json
import os
import re
import time
from typing import Any
from urllib import error, request
from urllib.parse import urlencode


SYSTEM_PROMPT = """You are an environmental public health analyst answering questions about APPLETREE Annual Performance Reports.

Use only the supplied APR evidence. Do not use outside knowledge. Do not invent counts, totals, dates, or activities. If the evidence is not sufficient, say what was not found.

Evidence can come from normal PDF text, OCR, or vision descriptions of PDF page images. Treat OCR and vision evidence as page-grounded but potentially less exact than normal PDF text. Do not report a value from OCR or vision unless the evidence explicitly states or visibly describes it.

For "number of people reached," use explicitly stated direct reach values, including fields labeled people reached, people educated, children estimated to be reached, participants, attendees, visitors, or estimated attendance for outreach, training, event, education, or material-distribution activities. Preserve qualifiers such as "estimated," "over," "approximately," or "at least." If no overall total is stated, report the explicit event-level or measure-level values found instead of reporting only "not found." Do not convert these into a precise total unless the APR explicitly states a total. Do not count general population, residents near a site, people using wells, facility capacity, or potential exposure population as people reached unless the evidence explicitly ties that number to outreach, education, attendance, participation, or material distribution. Do not present a PSE-related zero as the only people-reached value when event attendance, visitor, participant, attendee, or people-educated values are also in the evidence.

Write in clear human language, not like a retrieval log. Do not expose internal phrases like "state filter", "likely category", "chunks", or "retrieval". Organize the answer around the user's question. For multi-state questions, use short state headings. Include citations inline using this format: [SOURCE_FILE, page X]. Do not create Markdown links.

Apply evidence-role discipline to every answer. Put only evidence that directly
answers the requested measure, topic, state, year, and status in the main
findings. Do not paste adjacent source text merely because it was retrieved from
the same page. If related evidence is necessary to explain an exclusion,
summarize it in one short clause such as planned, draft, ongoing, historical, a
different measure, or no explicit qualifying count. Keep raw source passages in
the Evidence panel rather than reproducing them in the answer. Omit unrelated
background and work-plan language.

If the user asks for a table, provide a concise Markdown table with short cell values. Put citations at the end of the same cell, but keep each cell to 1-2 short sentences where possible. Do not pack long narrative paragraphs into table cells. Do not create Markdown links. If extra explanation is needed, add short notes below the table. If the user asks for a narrative summary, provide 1-3 short paragraphs plus bullets only when helpful.
"""

ROUTE_SYSTEM_PROMPT = """You classify APPLETREE chatbot questions for routing.

Return only one JSON object. Do not answer the user's question. Choose only from
the route names supplied in the prompt. Base the decision on the user's requested
scope and operation, not merely on isolated keywords."""


def llm_is_configured() -> bool:
    load_env_file()
    return _azure_is_configured() or bool(os.environ.get("OPENAI_API_KEY", "").strip())


def get_config_status() -> dict[str, Any]:
    load_env_file()
    embedding_status = get_embedding_config_status()
    if _azure_is_configured():
        return {
            "configured": True,
            "provider": "azure-apim",
            "model": _env("AZURE_OPENAI_MODEL", "gpt5.5-dgw-default"),
            "endpoint": _safe_endpoint(_env("AZURE_OPENAI_ENDPOINT", "")),
            "embedding": embedding_status,
        }
    return {
        "configured": llm_is_configured(),
        "provider": "openai",
        "model": os.environ.get("OPENAI_MODEL", "gpt-5.5"),
        "embedding": embedding_status,
    }


def get_embedding_config_status() -> dict[str, Any]:
    load_env_file()
    provider = _embedding_provider_preference()
    if provider == "azure":
        return {
            "configured": _azure_embedding_is_configured(),
            "provider": "azure-apim",
            "model": _azure_embedding_deployment(),
        }
    if provider == "openai":
        return {
            "configured": bool(os.environ.get("OPENAI_API_KEY", "").strip()),
            "provider": "openai",
            "model": _env("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        }
    if _azure_embedding_is_configured():
        return {
            "configured": True,
            "provider": "azure-apim",
            "model": _azure_embedding_deployment(),
        }
    if os.environ.get("OPENAI_API_KEY", "").strip():
        return {
            "configured": True,
            "provider": "openai",
            "model": _env("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        }
    return {
        "configured": False,
        "provider": "",
        "model": "",
    }


def embeddings_are_configured() -> bool:
    return bool(get_embedding_config_status().get("configured"))


def generate_text_embeddings(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    load_env_file()
    provider = _embedding_provider_preference()
    if provider == "azure":
        if _azure_embedding_is_configured():
            return _generate_azure_embeddings(texts)
    elif provider == "openai":
        if os.environ.get("OPENAI_API_KEY", "").strip():
            return _generate_openai_embeddings(texts)
    elif _azure_embedding_is_configured():
        return _generate_azure_embeddings(texts)
    elif os.environ.get("OPENAI_API_KEY", "").strip():
        return _generate_openai_embeddings(texts)
    raise RuntimeError(
        "No embedding provider configured. For Azure OpenAI/APIM, set "
        "EMBEDDING_PROVIDER=azure and AZURE_OPENAI_EMBEDDING_MODEL."
    )


def generate_analyst_answer(question: str, evidence: list[dict[str, Any]]) -> str:
    if not llm_is_configured():
        raise RuntimeError("No LLM provider is configured.")

    if _azure_is_configured():
        return _generate_azure_answer(question, evidence)

    return _generate_openai_answer(question, evidence)


def generate_route_decision(prompt: str) -> str:
    """Run the configured LLM with a routing-only system prompt."""
    if not llm_is_configured():
        raise RuntimeError("No LLM provider is configured.")

    if _azure_is_configured():
        token = _get_azure_access_token()
        deployment = _env("AZURE_OPENAI_MODEL", "gpt5.5-dgw-default")
        api_version = _env("AZURE_OPENAI_API_VERSION", "2024-10-21")
        url = _azure_chat_completions_url(deployment, api_version)
        payload = {
            "messages": [
                {"role": "system", "content": ROUTE_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "max_completion_tokens": int(
                _env("AZURE_OPENAI_ROUTER_MAX_COMPLETION_TOKENS", "600")
            ),
            "reasoning_effort": _env("AZURE_OPENAI_REASONING_EFFORT", "low"),
        }
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Ocp-Apim-Subscription-Key": _env("APIM_SUBSCRIPTION_KEY", ""),
        }
        try:
            response_payload = _post_json(url, payload, headers)
        except RuntimeError as exc:
            if "reasoning_effort" not in str(exc):
                raise
            payload.pop("reasoning_effort", None)
            response_payload = _post_json(url, payload, headers)
        return _extract_chat_completion_text(response_payload)

    if not os.environ.get("OPENAI_API_KEY", "").strip():
        raise RuntimeError("OPENAI_API_KEY is not configured.")
    payload = {
        "model": os.environ.get("OPENAI_MODEL", "gpt-5.5"),
        "instructions": ROUTE_SYSTEM_PROMPT,
        "input": prompt,
        "max_output_tokens": int(
            os.environ.get("OPENAI_ROUTER_MAX_OUTPUT_TOKENS", "400")
        ),
    }
    headers = {
        "Authorization": f"Bearer {os.environ['OPENAI_API_KEY'].strip()}",
        "Content-Type": "application/json",
    }
    response_payload = _post_json(
        "https://api.openai.com/v1/responses",
        payload,
        headers,
    )
    return _extract_response_text(response_payload)


def describe_page_image(image_bytes: bytes, prompt: str) -> str:
    if not llm_is_configured():
        raise RuntimeError("No LLM provider is configured.")

    if _azure_is_configured():
        return _describe_page_image_azure(image_bytes, prompt)

    return _describe_page_image_openai(image_bytes, prompt)


def _generate_openai_answer(question: str, evidence: list[dict[str, Any]]) -> str:
    if not os.environ.get("OPENAI_API_KEY", "").strip():
        raise RuntimeError("OPENAI_API_KEY is not configured.")

    model = os.environ.get("OPENAI_MODEL", "gpt-5.5")
    payload = {
        "model": model,
        "instructions": SYSTEM_PROMPT,
        "input": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": _build_user_prompt(question, evidence),
                    }
                ],
            }
        ],
        "max_output_tokens": int(os.environ.get("OPENAI_MAX_OUTPUT_TOKENS", "1200")),
    }
    headers = {
        "Authorization": f"Bearer {os.environ['OPENAI_API_KEY'].strip()}",
        "Content-Type": "application/json",
    }
    response_payload = _post_json("https://api.openai.com/v1/responses", payload, headers)
    return _extract_response_text(response_payload)


def _describe_page_image_openai(image_bytes: bytes, prompt: str) -> str:
    if not os.environ.get("OPENAI_API_KEY", "").strip():
        raise RuntimeError("OPENAI_API_KEY is not configured.")

    model = os.environ.get("OPENAI_VISION_MODEL", os.environ.get("OPENAI_MODEL", "gpt-5.5"))
    payload = {
        "model": model,
        "instructions": (
            "You extract visible evidence from APPLETREE APR PDF page images. "
            "Use only what is visible in the image. Do not infer missing values."
        ),
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {
                        "type": "input_image",
                        "image_url": _image_data_url(image_bytes),
                    },
                ],
            }
        ],
        "max_output_tokens": int(os.environ.get("OPENAI_VISION_MAX_OUTPUT_TOKENS", "700")),
    }
    headers = {
        "Authorization": f"Bearer {os.environ['OPENAI_API_KEY'].strip()}",
        "Content-Type": "application/json",
    }
    response_payload = _post_json("https://api.openai.com/v1/responses", payload, headers)
    return _extract_response_text(response_payload)


def _generate_azure_answer(question: str, evidence: list[dict[str, Any]]) -> str:
    token = _get_azure_access_token()
    deployment = _env("AZURE_OPENAI_MODEL", "gpt5.5-dgw-default")
    api_version = _env("AZURE_OPENAI_API_VERSION", "2024-10-21")
    url = _azure_chat_completions_url(deployment, api_version)
    payload = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _build_user_prompt(question, evidence)},
        ],
        "max_completion_tokens": _azure_max_completion_tokens(),
        "reasoning_effort": _env("AZURE_OPENAI_REASONING_EFFORT", "low"),
    }
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "Ocp-Apim-Subscription-Key": _env("APIM_SUBSCRIPTION_KEY", ""),
    }
    try:
        response_payload = _post_json(url, payload, headers)
    except RuntimeError as exc:
        if "reasoning_effort" not in str(exc):
            raise
        payload.pop("reasoning_effort", None)
        response_payload = _post_json(url, payload, headers)
    return _extract_chat_completion_text(response_payload)


def _describe_page_image_azure(image_bytes: bytes, prompt: str) -> str:
    token = _get_azure_access_token()
    deployment = _env("AZURE_OPENAI_MODEL_VISION", _env("AZURE_OPENAI_MODEL", "gpt5.5-dgw-default"))
    api_version = _env("AZURE_OPENAI_API_VERSION", "2024-10-21")
    url = _azure_chat_completions_url(deployment, api_version)
    payload = {
        "messages": [
            {
                "role": "system",
                "content": (
                    "You extract visible evidence from APPLETREE APR PDF page images. "
                    "Use only what is visible in the image. Do not infer missing values."
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": _image_data_url(image_bytes)}},
                ],
            },
        ],
        "max_completion_tokens": int(_env("AZURE_OPENAI_VISION_MAX_COMPLETION_TOKENS", "1200")),
    }
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "Ocp-Apim-Subscription-Key": _env("APIM_SUBSCRIPTION_KEY", ""),
    }
    response_payload = _post_json(url, payload, headers)
    return _extract_chat_completion_text(response_payload)


def _generate_openai_embeddings(texts: list[str]) -> list[list[float]]:
    model = _env("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    payload = {
        "model": model,
        "input": texts,
    }
    headers = {
        "Authorization": f"Bearer {os.environ['OPENAI_API_KEY'].strip()}",
        "Content-Type": "application/json",
    }
    response_payload = _post_json("https://api.openai.com/v1/embeddings", payload, headers)
    return _extract_embedding_vectors(response_payload, len(texts))


def _generate_azure_embeddings(texts: list[str]) -> list[list[float]]:
    token = _get_azure_access_token()
    deployment = _azure_embedding_deployment()
    api_version = _env("AZURE_OPENAI_API_VERSION", "2024-10-21")
    url = _azure_embeddings_url(deployment, api_version)
    payload = {"input": texts}
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "Ocp-Apim-Subscription-Key": _env("APIM_SUBSCRIPTION_KEY", ""),
    }
    response_payload = _post_json(url, payload, headers)
    return _extract_embedding_vectors(response_payload, len(texts))


def _extract_embedding_vectors(payload: dict[str, Any], expected_count: int) -> list[list[float]]:
    data = payload.get("data")
    if not isinstance(data, list):
        raise RuntimeError(f"Embedding response did not include data: {payload}")
    ordered = sorted(data, key=lambda item: int(item.get("index", 0)))
    vectors = [item.get("embedding") for item in ordered]
    if len(vectors) != expected_count or any(not isinstance(vector, list) for vector in vectors):
        raise RuntimeError(f"Unexpected embedding response shape: {payload}")
    return [[float(value) for value in vector] for vector in vectors]


_TOKEN_CACHE: dict[str, Any] = {}


def _get_azure_access_token() -> str:
    now = int(time.time())
    if _TOKEN_CACHE.get("access_token") and int(_TOKEN_CACHE.get("expires_at", 0)) > now + 60:
        return str(_TOKEN_CACHE["access_token"])

    tenant_id = _env("AZURE_TENANT_ID", "")
    url = f"https://login.microsoftonline.com/{tenant_id}/oauth2/v2.0/token"
    form = {
        "grant_type": "client_credentials",
        "client_id": _env("AZURE_CLIENT_ID", ""),
        "client_secret": _env("AZURE_CLIENT_SECRET", ""),
        "scope": _env("AZURE_OPENAI_SCOPE", ""),
    }
    req = request.Request(
        url,
        data=urlencode(form).encode("utf-8"),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    payload = _open_json(req)
    token = payload.get("access_token")
    if not token:
        raise RuntimeError(f"Azure token response did not include access_token: {payload}")
    _TOKEN_CACHE["access_token"] = token
    _TOKEN_CACHE["expires_at"] = now + int(payload.get("expires_in", 3600))
    return str(token)


def _azure_chat_completions_url(deployment: str, api_version: str) -> str:
    base = _env("AZURE_OPENAI_ENDPOINT", "").rstrip("/")
    return f"{base}/openai/deployments/{deployment}/chat/completions?{urlencode({'api-version': api_version})}"


def _azure_embeddings_url(deployment: str, api_version: str) -> str:
    base = _env("AZURE_OPENAI_ENDPOINT", "").rstrip("/")
    return f"{base}/openai/deployments/{deployment}/embeddings?{urlencode({'api-version': api_version})}"


def _build_user_prompt(question: str, evidence: list[dict[str, Any]]) -> str:
    evidence_lines = []
    for index, item in enumerate(evidence, start=1):
        evidence_lines.append(
            "\n".join(
                [
                    f"Evidence {index}",
                    f"State: {item.get('state', '')}",
                    f"Source: {item.get('source_file', '')}",
                    f"Page: {item.get('page', '')}",
                    f"Evidence type: {item.get('evidence_type', 'pdf_text')}",
                    f"Text: {item.get('text', item.get('snippet', ''))}",
                ]
            )
        )
    return (
        f"Question:\n{question}\n\n"
        "APR evidence:\n"
        + "\n\n".join(evidence_lines)
        + "\n\nAnswer the question using only this evidence."
    )


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
    req = request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    last_error: RuntimeError | None = None
    for attempt in range(4):
        try:
            return _open_json(req)
        except RuntimeError as exc:
            last_error = exc
            if not _is_rate_limit_error(str(exc)):
                raise
            wait_seconds = _retry_wait_seconds(str(exc), attempt)
            print(f"API rate limit hit; retrying in {wait_seconds} seconds.")
            time.sleep(wait_seconds)
    raise RuntimeError(f"API request failed after retries: {last_error}")


def _extract_response_text(payload: dict[str, Any]) -> str:
    if isinstance(payload.get("output_text"), str) and payload["output_text"].strip():
        return payload["output_text"].strip()

    parts = []
    for item in payload.get("output", []):
        if item.get("type") != "message":
            continue
        for content in item.get("content", []):
            if content.get("type") in {"output_text", "text"} and content.get("text"):
                parts.append(content["text"])
    if parts:
        return "\n".join(parts).strip()
    raise RuntimeError(f"Unexpected OpenAI response shape: {payload}")


def _extract_chat_completion_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        message = choices[0].get("message", {})
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return content.strip()
        usage = payload.get("usage", {})
        completion_details = usage.get("completion_tokens_details", {})
        if choices[0].get("finish_reason") == "length":
            raise RuntimeError(
                "The model reached max_completion_tokens before producing visible text. "
                f"Increase AZURE_OPENAI_MAX_COMPLETION_TOKENS. Usage: {completion_details}"
            )
    return _extract_response_text(payload)


def _open_json(req: request.Request) -> dict[str, Any]:
    try:
        timeout = _timeout_seconds()
        with request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {req.full_url}: {detail}") from exc
    except error.URLError as exc:
        raise RuntimeError(f"Request failed for {req.full_url}: {exc.reason}") from exc


def _is_rate_limit_error(message: str) -> bool:
    return "HTTP 429" in message or "Token limit is exceeded" in message


def _retry_wait_seconds(message: str, attempt: int) -> int:
    match = re.search(r"Try again in\s+(\d+)\s+seconds", message, re.IGNORECASE)
    if match:
        return min(90, max(1, int(match.group(1)) + 2))
    return min(60, 5 * (attempt + 1))


def load_env_file(path: str = ".env") -> None:
    remove_disabled_local_proxy()
    if os.environ.get("APR_ENV_LOADED") == "1":
        return
    os.environ["APR_ENV_LOADED"] = "1"
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


def remove_disabled_local_proxy() -> None:
    for key in [
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "GIT_HTTP_PROXY",
        "GIT_HTTPS_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ]:
        value = os.environ.get(key, "")
        if "127.0.0.1:9" in value or "localhost:9" in value:
            os.environ.pop(key, None)


def _azure_is_configured() -> bool:
    required = [
        "AZURE_TENANT_ID",
        "AZURE_CLIENT_ID",
        "AZURE_CLIENT_SECRET",
        "AZURE_OPENAI_SCOPE",
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_MODEL",
        "APIM_SUBSCRIPTION_KEY",
    ]
    return all(_env(key, "") for key in required)


def _azure_embedding_is_configured() -> bool:
    required = [
        "AZURE_TENANT_ID",
        "AZURE_CLIENT_ID",
        "AZURE_CLIENT_SECRET",
        "AZURE_OPENAI_SCOPE",
        "AZURE_OPENAI_ENDPOINT",
        "APIM_SUBSCRIPTION_KEY",
    ]
    return all(_env(key, "") for key in required) and bool(_azure_embedding_deployment())


def _embedding_provider_preference() -> str:
    provider = _env("EMBEDDING_PROVIDER", _env("APR_EMBEDDING_PROVIDER", "")).lower()
    aliases = {
        "azure-apim": "azure",
        "azure-openai": "azure",
    }
    return aliases.get(provider, provider)


def _azure_embedding_deployment() -> str:
    for key in [
        "AZURE_OPENAI_EMBEDDING_MODEL",
        "AZURE_OPENAI_EMBEDDING_DEPLOYMENT",
        "AZURE_OPENAI_MODEL_EMBEDDING",
        "AZURE_OPENAI_MODEL_EMBEDDINGS",
    ]:
        value = _env(key, "")
        if value:
            return value
    return ""


def _env(key: str, default: str) -> str:
    return os.environ.get(key, default).strip().strip('"').strip("'")


def _safe_endpoint(endpoint: str) -> str:
    if not endpoint:
        return ""
    return endpoint.rstrip("/") + "/"


def _timeout_seconds() -> int:
    if os.environ.get("OPENAI_TIMEOUT_SECONDS"):
        return int(os.environ["OPENAI_TIMEOUT_SECONDS"])
    if os.environ.get("OPENAI_TIMEOUT_MS"):
        return max(1, int(os.environ["OPENAI_TIMEOUT_MS"]) // 1000)
    return 60


def _azure_max_completion_tokens() -> int:
    explicit = _env("AZURE_OPENAI_MAX_COMPLETION_TOKENS", "")
    if explicit:
        return int(explicit)
    configured = int(_env("OPENAI_MAX_OUTPUT_TOKENS", "1200"))
    return max(configured, 4096)


def _image_data_url(image_bytes: bytes) -> str:
    encoded = base64.b64encode(image_bytes).decode("ascii")
    return f"data:image/png;base64,{encoded}"
