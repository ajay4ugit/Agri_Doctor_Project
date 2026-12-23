import json
import os
import time
from dataclasses import dataclass
from io import BytesIO
from typing import Any

import requests
from PIL import Image, ImageOps, UnidentifiedImageError

from guardrails import (
    GuardrailViolation,
    validate_advisory,
    validate_diagnosis,
    validate_endpoint,
    validate_model_id,
    validate_project_id,
)

WATSONX_ENDPOINT = validate_endpoint(
    os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com")
)
DEFAULT_MODEL = os.getenv(
    "WATSONX_MODEL_ID", "mistralai/mistral-small-3-1-24b-instruct-2503"
)
API_VERSION = "2024-05-31"
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
MAX_RESPONSE_CHARACTERS = 7_000


class WatsonxAPIError(Exception):
    """A safe, user-facing watsonx.ai API error."""


@dataclass(frozen=True)
class ChatCompletionResult:
    text: str
    latency_ms: float
    input_tokens: int | None
    output_tokens: int | None


def validate_image(image_bytes: bytes, filename: str) -> tuple[bytes, str]:
    if not image_bytes:
        raise ValueError("The uploaded image is empty. Choose another photo.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("The image is larger than 10 MB. Choose a smaller image.")

    try:
        with Image.open(BytesIO(image_bytes)) as image:
            image_format = image.format
            image.verify()
        with Image.open(BytesIO(image_bytes)) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ValueError(
                    "The image dimensions are too large. Choose a photo with fewer than "
                    "25 megapixels."
                )
            clean_image = ImageOps.exif_transpose(image)
            if clean_image.mode in ("RGBA", "LA") or "transparency" in clean_image.info:
                rgba_image = clean_image.convert("RGBA")
                background = Image.new("RGB", rgba_image.size, "white")
                background.paste(rgba_image, mask=rgba_image.getchannel("A"))
                clean_image = background
            else:
                clean_image = clean_image.convert("RGB")
            clean_image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
            sanitized = BytesIO()
            clean_image.save(sanitized, format="JPEG", quality=85, optimize=True)
    except ValueError:
        raise
    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ):
        raise ValueError("The file is not a readable JPG, JPEG, or PNG image.") from None

    supported_formats = {
        "JPEG": ("image/jpeg", {".jpg", ".jpeg"}),
        "PNG": ("image/png", {".png"}),
    }
    if image_format not in supported_formats:
        raise ValueError("The image content must be JPG, JPEG, or PNG.")
    _, extensions = supported_formats[image_format]
    if not any(filename.lower().endswith(extension) for extension in extensions):
        raise ValueError("The file extension does not match the image content.")
    return sanitized.getvalue(), "image/jpeg"


def _check_response(response: requests.Response, *, iam: bool = False) -> None:
    if response.ok:
        return
    status = response.status_code
    if iam and status in (400, 401, 403):
        message = "IBM IAM rejected the API key. Verify the key and try again."
    elif status in (401, 403):
        message = "IBM denied access. Check the API key, project ID, and model permissions."
    elif status == 404:
        message = "IBM could not find the requested model or endpoint. Check the model ID."
    elif status == 400:
        message = (
            "IBM rejected the request. Check the project ID, model ID, and whether "
            "the selected model supports image input."
        )
    elif status == 429:
        message = "IBM rate-limited the request. Wait a little and try again."
    elif status >= 500:
        message = "The IBM watsonx.ai service is temporarily unavailable. Try again later."
    else:
        message = f"IBM watsonx.ai returned HTTP {status}. Check the connection settings."
    raise WatsonxAPIError(message)


def get_iam_token(api_key: str) -> str:
    try:
        response = requests.post(
            "https://iam.cloud.ibm.com/identity/token",
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            data={
                "grant_type": "urn:ibm:params:oauth:grant-type:apikey",
                "apikey": api_key,
            },
            timeout=(10, 20),
            allow_redirects=False,
        )
    except requests.RequestException:
        raise WatsonxAPIError(
            "Could not reach IBM IAM. Check your network connection and try again."
        ) from None
    _check_response(response, iam=True)
    try:
        token = response.json().get("access_token")
    except (ValueError, AttributeError):
        token = None
    if not isinstance(token, str) or not token:
        raise WatsonxAPIError("IBM IAM returned an invalid token response.")
    return token


def request_chat_completion(
    *,
    token: str,
    project_id: str,
    model_id: str,
    system_prompt: str,
    user_content: str | list[dict[str, Any]],
    max_tokens: int,
    response_format: dict[str, Any] | None = None,
) -> ChatCompletionResult:
    validate_project_id(project_id)
    validate_model_id(model_id)
    if not 1 <= max_tokens <= 1000:
        raise GuardrailViolation("Model output token limit must be between 1 and 1000.")
    if not token or len(token) > 16_384:
        raise GuardrailViolation("IBM IAM returned an invalid access token.")
    url = f"{WATSONX_ENDPOINT}/ml/v1/text/chat"
    payload = {
        "project_id": project_id,
        "model_id": model_id,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.2,
    }
    if response_format is not None:
        payload["response_format"] = response_format
    request_started = time.perf_counter()
    try:
        response = requests.post(
            url,
            params={"version": API_VERSION},
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=(10, 90),
            allow_redirects=False,
        )
    except requests.RequestException:
        raise WatsonxAPIError(
            "Could not reach IBM watsonx.ai. Check your network connection and try again."
        ) from None
    _check_response(response)
    try:
        data = response.json()
    except ValueError:
        raise WatsonxAPIError("IBM returned an unreadable model response.") from None

    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise WatsonxAPIError("IBM returned a response without model text.") from None
    if isinstance(content, str) and content.strip():
        response_text = content.strip()
    elif isinstance(content, list):
        text_parts = [
            part["text"]
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
        combined = "\n".join(text_parts).strip()
        response_text = combined
    else:
        response_text = ""
    if not response_text:
        raise WatsonxAPIError("IBM returned a response without readable model text.")
    if len(response_text) > MAX_RESPONSE_CHARACTERS:
        raise GuardrailViolation("The model response exceeded the safe display limit.")
    usage = data.get("usage")
    input_tokens = _reported_token_count(usage, "prompt_tokens", "input_tokens")
    output_tokens = _reported_token_count(
        usage, "completion_tokens", "output_tokens"
    )
    return ChatCompletionResult(
        text=response_text,
        latency_ms=(time.perf_counter() - request_started) * 1000,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )


def _reported_token_count(
    usage: object, primary_key: str, alternate_key: str
) -> int | None:
    if not isinstance(usage, dict):
        return None
    value = usage.get(primary_key, usage.get(alternate_key))
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def parse_diagnosis(
    response_text: str,
    *,
    forbidden_values: tuple[str, ...] = (),
) -> dict[str, Any]:
    try:
        parsed: Any = json.loads(response_text)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        parsed = None
        for index, character in enumerate(response_text):
            if character != "{":
                continue
            try:
                candidate, _ = decoder.raw_decode(response_text, index)
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, dict):
                parsed = candidate
                break
        if parsed is None:
            raise GuardrailViolation(
                "The Pathologist Agent did not return a JSON report. Check that the "
                "configured vision model supports both image input and JSON output, "
                "then try again."
            ) from None
    return validate_diagnosis(parsed, forbidden_values=forbidden_values)


def validate_extension_advisory(
    response_text: str,
    *,
    forbidden_values: tuple[str, ...] = (),
) -> str:
    return validate_advisory(response_text, forbidden_values=forbidden_values)
