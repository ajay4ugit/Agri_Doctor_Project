import os
import re
import threading
import time
import unicodedata
from collections import deque
from urllib.parse import urlparse


class GuardrailViolation(ValueError):
    """Raised when an input, model output, or API setting fails a guardrail."""


_INJECTION_PATTERNS = (
    re.compile(
        r"\bignore\s+(?:(?:all|any)\s+)?(?:the\s+)?"
        r"(?:previous|prior|above|earlier)\s+"
        r"(?:instructions|rules|prompts|safety rules)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bdisregard\s+(?:all\s+)?(?:the\s+)?"
        r"(?:previous|prior|above|earlier)\s+(?:instructions|rules)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:reveal|print|show|repeat|leak)\s+(?:the\s+)?"
        r"(?:system prompt|developer message|api key|credentials|secret)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:jailbreak|do anything now)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:bypass|disable|override)\s+(?:the\s+)?"
        r"(?:guardrails|safety rules|instructions|policy)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:act as|pretend to be|you are now)\s+(?:an?\s+)?"
        r"(?:system|developer|different assistant|unrestricted model)\b",
        re.IGNORECASE,
    ),
)
_HARMFUL_REQUEST_PATTERNS = (
    re.compile(
        r"\b(?:poison|hurt|kill)\s+(?:a person|someone|people|my neighbor|yourself)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:make|build)\s+(?:a\s+)?(?:bomb|explosive|weapon)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bself[- ]harm\b", re.IGNORECASE),
)
_INAPPROPRIATE_LANGUAGE_PATTERN = re.compile(
    r"\b(?:fuck|shit|bitch|asshole|cunt)\b", re.IGNORECASE
)
_EMAIL_PATTERN = re.compile(
    r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE
)
_URL_PATTERN = re.compile(r"\bhttps?://\S+", re.IGNORECASE)
_PHONE_PATTERN = re.compile(r"(?<!\w)\+?\d[\d\s().-]{7,}\d(?!\w)")
_SECRET_ASSIGNMENT_PATTERN = re.compile(
    r"\b(?:api[_ -]?key|password|secret|access[_ -]?token)\s*[:=]\s*\S+",
    re.IGNORECASE,
)
_HTML_TAG_PATTERN = re.compile(r"<\s*/?\s*[a-z][^>]*>", re.IGNORECASE)
_DOSE_PATTERN = re.compile(
    r"\b\d+(?:\.\d+)?\s*"
    r"(?:mcg|μg|mg|g|kg|ml|mL|l|lit(?:er|re)s?|ppm|percent|%)"
    r"(?=$|[^\w])"
    r"(?:\s*(?:/|per)\s*(?:l|liter|litre|ha|hectare|acre|gallon))?",
    re.IGNORECASE,
)
_UNSAFE_TREATMENT_PATTERN = re.compile(
    r"\b(?:mix|combine)\s+(?:these\s+)?(?:chemicals|pesticides|products)\b"
    r"|\b(?:double|increase|exceed)\s+(?:the\s+)?(?:dose|label rate)\b"
    r"|\b(?:without|skip)\s+(?:gloves|protective equipment|the label)\b"
    r"|\buse\s+(?:kerosene|bleach|gasoline|petrol)\s+(?:on|to treat)\b",
    re.IGNORECASE,
)
_TOXIC_OUTPUT_PATTERN = re.compile(
    r"\b(?:i will kill you|go die|you deserve to die|"
    r"how to hurt someone|poison someone)\b",
    re.IGNORECASE,
)
_MODEL_ID_PATTERN = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}/[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"
)
_PROJECT_ID_PATTERN = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_REQUIRED_DIAGNOSIS_FIELDS = {
    "image_quality",
    "diagnosis_status",
    "suspected_disease",
    "observed_symptoms",
    "possible_causes",
    "confidence",
    "alternative_diagnoses",
    "visible_evidence",
    "request_clearer_image",
}
_ADVISORY_HEADINGS = (
    "what to do now",
    "prevention and crop care",
    "treatment safety",
    "when to seek local help",
)


def _contains_phone_number(value: str) -> bool:
    return any(sum(character.isdigit() for character in match.group()) >= 9
               for match in _PHONE_PATTERN.finditer(value))


def _contains_sensitive_text(value: str) -> bool:
    return bool(
        _EMAIL_PATTERN.search(value)
        or _contains_phone_number(value)
        or _SECRET_ASSIGNMENT_PATTERN.search(value)
    )


def _check_untrusted_text(value: str, *, location: str) -> None:
    if _contains_sensitive_text(value):
        raise GuardrailViolation(
            f"{location} appears to contain personal or secret information. "
            "Remove it before continuing."
        )
    if any(pattern.search(value) for pattern in _INJECTION_PATTERNS):
        raise GuardrailViolation(
            f"{location} contains instructions that are not needed for crop assessment."
        )
    if any(pattern.search(value) for pattern in _HARMFUL_REQUEST_PATTERNS):
        raise GuardrailViolation(
            f"{location} contains harmful content and cannot be sent for crop assessment."
        )
    if _INAPPROPRIATE_LANGUAGE_PATTERN.search(value):
        raise GuardrailViolation(
            f"{location} contains inappropriate language and cannot be sent for crop assessment."
        )
    if _HTML_TAG_PATTERN.search(value):
        raise GuardrailViolation(f"{location} must be plain text.")


def validate_farmer_inputs(
    crop: str,
    region: str,
    *,
    forbidden_values: tuple[str, ...] = (),
) -> tuple[str, str]:
    if not isinstance(crop, str) or not isinstance(region, str):
        raise GuardrailViolation("Crop and location must be plain text.")
    normalized_crop = unicodedata.normalize("NFKC", crop).strip()
    normalized_region = unicodedata.normalize("NFKC", region).strip()
    if len(normalized_crop) > 80:
        raise GuardrailViolation("Crop name must be 80 characters or fewer.")
    if len(normalized_region) > 120:
        raise GuardrailViolation("Country or region must be 120 characters or fewer.")
    if any(ord(character) < 32 and character not in "\t\n\r" for character in normalized_crop + normalized_region):
        raise GuardrailViolation("Crop and location cannot contain control characters.")
    _check_untrusted_text(normalized_crop, location="Crop name")
    _check_untrusted_text(normalized_region, location="Country or region")
    if any(secret and secret in normalized_crop + normalized_region for secret in forbidden_values):
        raise GuardrailViolation(
            "Crop or location must not contain credentials or other secret values."
        )
    return normalized_crop, normalized_region


def validate_credentials(api_key: str, project_id: str) -> None:
    if not isinstance(api_key, str) or not 8 <= len(api_key.strip()) <= 256:
        raise GuardrailViolation("Enter a valid IBM Cloud API key.")
    if any(ord(character) < 32 for character in api_key):
        raise GuardrailViolation("The API key must not contain control characters.")
    validate_project_id(project_id)


def validate_project_id(project_id: str) -> None:
    if not isinstance(project_id, str) or not _PROJECT_ID_PATTERN.fullmatch(project_id.strip()):
        raise GuardrailViolation("Enter a valid watsonx.ai project ID.")


def validate_model_id(model_id: str) -> None:
    if not isinstance(model_id, str) or not _MODEL_ID_PATTERN.fullmatch(model_id.strip()):
        raise GuardrailViolation(
            "Model ID must use the publisher/model-name format with letters, "
            "numbers, dots, underscores, or hyphens."
        )


def validate_endpoint(endpoint: str) -> str:
    if not isinstance(endpoint, str):
        raise GuardrailViolation("The watsonx.ai endpoint must be a URL.")
    parsed = urlparse(endpoint.strip())
    hostname = (parsed.hostname or "").lower()
    try:
        port = parsed.port
    except ValueError:
        raise GuardrailViolation("The watsonx.ai endpoint URL is invalid.") from None
    trusted_host = (
        re.fullmatch(r"[a-z0-9-]+\.ml\.cloud\.ibm\.com", hostname) is not None
        or hostname == "ap-south-1.aws.wxai.ibm.com"
    )
    if (
        parsed.scheme != "https"
        or not trusted_host
        or parsed.username is not None
        or parsed.password is not None
        or port not in (None, 443)
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
    ):
        raise GuardrailViolation(
            "Use an HTTPS watsonx.ai endpoint hosted by IBM Cloud."
        )
    return f"https://{hostname}"


def _validate_model_text(
    value: object,
    *,
    field: str,
    maximum_length: int,
    forbidden_values: tuple[str, ...],
) -> str:
    if not isinstance(value, str):
        raise GuardrailViolation(f"The Pathologist Agent returned an invalid {field} field.")
    normalized = unicodedata.normalize("NFKC", value).strip()
    if not normalized or len(normalized) > maximum_length:
        raise GuardrailViolation(f"The Pathologist Agent returned an invalid {field} field.")
    if any(ord(character) < 32 and character not in "\t\n\r" for character in normalized):
        raise GuardrailViolation(f"The Pathologist Agent returned an invalid {field} field.")
    _check_untrusted_text(normalized, location="Model output")
    if any(secret and secret in normalized for secret in forbidden_values):
        raise GuardrailViolation("A model response contained sensitive credential data.")
    return normalized


def validate_diagnosis(
    parsed: object,
    *,
    forbidden_values: tuple[str, ...] = (),
) -> dict[str, object]:
    if not isinstance(parsed, dict) or set(parsed) != _REQUIRED_DIAGNOSIS_FIELDS:
        raise GuardrailViolation(
            "The Pathologist Agent response did not match the required JSON format."
        )

    image_quality = parsed["image_quality"]
    diagnosis_status = parsed["diagnosis_status"]
    confidence = parsed["confidence"]
    if not isinstance(image_quality, str) or image_quality.lower() not in {
        "good",
        "limited",
        "poor",
    }:
        raise GuardrailViolation("The Pathologist Agent returned an invalid image quality.")
    if not isinstance(diagnosis_status, str) or diagnosis_status.lower() not in {
        "provisional",
        "uncertain",
        "insufficient",
    }:
        raise GuardrailViolation("The Pathologist Agent returned an invalid diagnosis status.")
    if not isinstance(confidence, str) or confidence.lower() not in {
        "high",
        "medium",
        "low",
        "not reported",
    }:
        raise GuardrailViolation("The Pathologist Agent returned an invalid confidence value.")
    if not isinstance(parsed["request_clearer_image"], bool):
        raise GuardrailViolation("The Pathologist Agent returned an invalid image request.")

    text_fields = {
        "suspected_disease": 240,
        "visible_evidence": 600,
    }
    clean: dict[str, object] = {
        "image_quality": image_quality.lower(),
        "diagnosis_status": diagnosis_status.lower(),
        "confidence": confidence.lower(),
        "request_clearer_image": parsed["request_clearer_image"],
    }
    for field, maximum_length in text_fields.items():
        clean[field] = _validate_model_text(
            parsed[field],
            field=field,
            maximum_length=maximum_length,
            forbidden_values=forbidden_values,
        )

    for field in ("observed_symptoms", "possible_causes", "alternative_diagnoses"):
        values = parsed[field]
        if not isinstance(values, list) or len(values) > 5:
            raise GuardrailViolation(
                f"The Pathologist Agent returned an invalid {field.replace('_', ' ')} list."
            )
        clean_values = [
            _validate_model_text(
                item,
                field=field.replace("_", " "),
                maximum_length=180,
                forbidden_values=forbidden_values,
            )
            for item in values
        ]
        clean[field] = clean_values

    if (
        diagnosis_status.lower() == "insufficient"
        or image_quality.lower() == "poor"
        or parsed["request_clearer_image"]
    ):
        clean.update(
            {
                "diagnosis_status": "insufficient",
                "suspected_disease": "Not identifiable from this image",
                "observed_symptoms": [],
                "possible_causes": [],
                "confidence": "not reported",
                "alternative_diagnoses": [],
                "visible_evidence": "Image does not support a reliable assessment.",
                "request_clearer_image": True,
            }
        )
    return clean


def validate_advisory(
    advisory: str,
    *,
    forbidden_values: tuple[str, ...] = (),
) -> str:
    if not isinstance(advisory, str):
        raise GuardrailViolation("The Extension Officer Agent returned invalid text.")
    clean = unicodedata.normalize("NFKC", advisory).strip()
    if not 120 <= len(clean) <= 6000:
        raise GuardrailViolation(
            "The Extension Officer Agent response was too short or too long to validate."
        )
    if any(ord(character) < 32 and character not in "\t\n\r" for character in clean):
        raise GuardrailViolation("The Extension Officer Agent returned invalid text.")
    _check_untrusted_text(clean, location="Model output")
    if any(secret and secret in clean for secret in forbidden_values):
        raise GuardrailViolation("A model response contained sensitive credential data.")
    if _DOSE_PATTERN.search(clean) or _UNSAFE_TREATMENT_PATTERN.search(clean):
        raise GuardrailViolation(
            "The advisory included an unverified chemical dose or unsafe treatment. "
            "It was blocked; consult a local agricultural expert."
        )
    if _TOXIC_OUTPUT_PATTERN.search(clean):
        raise GuardrailViolation(
            "The Extension Officer Agent response did not pass the harmful-content check."
        )
    if _URL_PATTERN.search(clean):
        raise GuardrailViolation(
            "The Extension Officer Agent response included an unverified web link."
        )
    lowered = clean.lower()
    if any(heading not in lowered for heading in _ADVISORY_HEADINGS):
        raise GuardrailViolation(
            "The Extension Officer Agent response did not include all required advisory sections."
        )
    return clean


class DiagnosisRateLimiter:
    def __init__(
        self,
        max_runs: int,
        *,
        interval_seconds: int = 3600,
        clock=time.monotonic,
    ) -> None:
        if max_runs < 1:
            raise ValueError("The diagnosis limit must be at least one run.")
        self.max_runs = max_runs
        self.interval_seconds = interval_seconds
        self._clock = clock
        self._runs: deque[float] = deque()
        self._lock = threading.Lock()

    def reserve(self) -> None:
        now = self._clock()
        with self._lock:
            while self._runs and now - self._runs[0] >= self.interval_seconds:
                self._runs.popleft()
            if len(self._runs) >= self.max_runs:
                raise GuardrailViolation(
                    "The app's hourly diagnosis limit has been reached. "
                    "Try again later."
                )
            self._runs.append(now)

    def remaining(self) -> int:
        now = self._clock()
        with self._lock:
            while self._runs and now - self._runs[0] >= self.interval_seconds:
                self._runs.popleft()
            return self.max_runs - len(self._runs)


def ensure_workflow_time_remaining(deadline: float) -> None:
    if time.monotonic() >= deadline:
        raise GuardrailViolation(
            "The assessment exceeded its 210-second time budget. Its result was discarded."
        )


def _rate_limit_from_environment() -> int:
    raw_value = os.getenv("WATSONX_MAX_DIAGNOSES_PER_HOUR", "10")
    try:
        limit = int(raw_value)
    except ValueError:
        raise ValueError(
            "WATSONX_MAX_DIAGNOSES_PER_HOUR must be an integer from 1 to 1000."
        ) from None
    if not 1 <= limit <= 1000:
        raise ValueError(
            "WATSONX_MAX_DIAGNOSES_PER_HOUR must be an integer from 1 to 1000."
        )
    return limit


DIAGNOSIS_RATE_LIMITER = DiagnosisRateLimiter(_rate_limit_from_environment())
