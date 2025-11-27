"""
Core functionality for menu data extraction.
Shared between CLI and GUI interfaces.
"""

import base64
import json
import shutil
import time
import logging
from datetime import datetime
from pathlib import Path
import os

from dotenv import load_dotenv
import hashlib

load_dotenv()

IMAGES_DIR = Path("images")
PROMPTS_DIR = Path("prompts")
ANSWERS_DIR = Path("answers")
PROMPT_BACKUPS_DIR = Path("prompt_backups")
PROCESSED_IMAGES_DIR = Path("processed_images")
logger = logging.getLogger(__name__)
# Cache key: (path, mtime, size, max_dimension) -> (b64, mime_type)
# Limited to prevent unbounded memory growth
_ENCODE_CACHE: dict[tuple[Path, float, int, int | None], tuple[str, str]] = {}
_ENCODE_CACHE_MAX_SIZE = 50

# Ensure directories exist
ANSWERS_DIR.mkdir(exist_ok=True)
PROMPT_BACKUPS_DIR.mkdir(exist_ok=True)
PROCESSED_IMAGES_DIR.mkdir(exist_ok=True)


def get_image_files() -> list[Path]:
    """Get all image files from subdirectories in images/."""
    images = []
    if not IMAGES_DIR.exists():
        return images
    for subdir in IMAGES_DIR.iterdir():
        if subdir.is_dir():
            for img in subdir.iterdir():
                if img.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".gif"):
                    images.append(img)
    return sorted(images)


def get_prompt_files() -> list[Path]:
    """Get all prompt files."""
    if not PROMPTS_DIR.exists():
        return []
    return sorted(PROMPTS_DIR.glob("*.txt"))


def get_prompt_backups() -> list[Path]:
    """Get all prompt backup files, sorted by date (newest first)."""
    if not PROMPT_BACKUPS_DIR.exists():
        return []
    return sorted(PROMPT_BACKUPS_DIR.glob("*.txt"), reverse=True)


def load_prompt(prompt_file: Path) -> str:
    """Load prompt from file."""
    return prompt_file.read_text().strip()


def save_prompt(prompt_file: Path, content: str) -> None:
    """Save prompt to file."""
    prompt_file.write_text(content)


def deskew_image(image: "np.ndarray") -> "np.ndarray":
    """
    Deskew an image by detecting and correcting its skew angle.

    Args:
        image: Input image as a numpy array (BGR or grayscale).

    Returns:
        Deskewed image as a numpy array.
    """
    import cv2
    import numpy as np
    from deskew import determine_skew

    if len(image.shape) == 3:
        grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        grayscale = image

    angle = determine_skew(grayscale)

    if angle is None:
        logger.debug("deskew_image: determine_skew returned None")
        return image

    logger.debug("deskew_image: detected angle=%.2f", angle)

    if abs(angle) < 0.5:  # Skip tiny angles
        return image

    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    cos = np.abs(rotation_matrix[0, 0])
    sin = np.abs(rotation_matrix[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))

    rotation_matrix[0, 2] += (new_w / 2) - center[0]
    rotation_matrix[1, 2] += (new_h / 2) - center[1]

    return cv2.warpAffine(
        image, rotation_matrix, (new_w, new_h), borderValue=(255, 255, 255)
    )


def save_deskewed_image(
    image_path: Path,
    max_dimension: int | None = None,
) -> Path | None:
    """
    Deskew and optionally resize an image, saving it to the processed_images directory.

    Returns the path to the processed file, or None on failure.
    """
    try:
        import cv2
    except ImportError:
        return None

    if not image_path.exists():
        return None

    suffix = image_path.suffix.lower()
    target_suffix = suffix if suffix in (".jpg", ".jpeg", ".png", ".webp") else ".jpg"

    processed_dir = PROCESSED_IMAGES_DIR / image_path.parent.name
    processed_dir.mkdir(parents=True, exist_ok=True)
    processed_path = processed_dir / f"{image_path.stem}_deskewed{target_suffix}"

    src_stat = image_path.stat()
    if processed_path.exists():
        dst_stat = processed_path.stat()
        if dst_stat.st_mtime >= src_stat.st_mtime and dst_stat.st_size > 0:
            return processed_path

    image = cv2.imread(str(image_path))
    if image is None:
        return None

    processed = deskew_image(image)
    if max_dimension and max(processed.shape[:2]) > max_dimension:
        scale = max_dimension / max(processed.shape[:2])
        new_w = int(processed.shape[1] * scale)
        new_h = int(processed.shape[0] * scale)
        processed = cv2.resize(processed, (new_w, new_h), interpolation=cv2.INTER_AREA)

    if target_suffix == ".png":
        cv2.imwrite(str(processed_path), processed, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    else:
        cv2.imwrite(str(processed_path), processed, [cv2.IMWRITE_JPEG_QUALITY, 95])

    try:
        os.utime(processed_path, (src_stat.st_atime, src_stat.st_mtime))
    except OSError:
        pass

    return processed_path



def encode_image(
    image_path: Path,
    apply_deskew: bool = True,
    max_dimension: int | None = None,
) -> tuple[str, str]:
    """
    Encode image to base64 and determine MIME type.
    Optionally applies deskewing and resizing before encoding.

    Args:
        image_path: Path to the image file.
        apply_deskew: Whether to deskew the image before encoding.
        max_dimension: Maximum width/height; image will be scaled down if larger.

    Returns:
        Tuple of (base64_encoded_string, mime_type).
    """
    stat = image_path.stat()
    cache_key = (image_path, stat.st_mtime, stat.st_size, max_dimension)
    cache_hit = _ENCODE_CACHE.get(cache_key)
    if cache_hit:
        return cache_hit

    suffix = image_path.suffix.lower()
    mime_types = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
        ".gif": "image/gif",
    }
    mime_type = mime_types.get(suffix, "image/jpeg")

    if apply_deskew:
        try:
            import cv2

            image = cv2.imread(str(image_path))
            if image is not None:
                processed = deskew_image(image)
                # Resize based on processed image dimensions
                if max_dimension and max(processed.shape[:2]) > max_dimension:
                    scale = max_dimension / max(processed.shape[:2])
                    new_w = int(processed.shape[1] * scale)
                    new_h = int(processed.shape[0] * scale)
                    processed = cv2.resize(processed, (new_w, new_h), interpolation=cv2.INTER_AREA)
                # Encode to bytes
                if suffix in (".png",):
                    _, buffer = cv2.imencode(".png", processed)
                else:
                    _, buffer = cv2.imencode(".jpg", processed, [cv2.IMWRITE_JPEG_QUALITY, 95])
                b64 = base64.b64encode(buffer).decode("utf-8")

                # Limit cache size
                if len(_ENCODE_CACHE) >= _ENCODE_CACHE_MAX_SIZE:
                    for key in list(_ENCODE_CACHE.keys())[:10]:
                        del _ENCODE_CACHE[key]

                _ENCODE_CACHE[cache_key] = (b64, mime_type)
                return b64, mime_type
        except ImportError:
            pass  # Fall back to raw file if cv2/deskew not available

    # Fallback: read raw file (no processing)
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")

    # Limit cache size
    if len(_ENCODE_CACHE) >= _ENCODE_CACHE_MAX_SIZE:
        # Remove oldest entries (first 10)
        for key in list(_ENCODE_CACHE.keys())[:10]:
            del _ENCODE_CACHE[key]

    _ENCODE_CACHE[cache_key] = (b64, mime_type)
    return b64, mime_type


class APIRetryError(Exception):
    """Raised when API call fails after retries."""
    def __init__(self, message: str, retryable: bool = True):
        super().__init__(message)
        self.retryable = retryable


def _coerce_price(value) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip().replace(",", ".")
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            return None
    return None


def validate_menu_items(data) -> tuple[list[dict] | None, list[str]]:
    """
    Ensure extracted data is a list of menu items with required fields.
    Returns (normalized_data, errors).
    """
    errors: list[str] = []

    if not isinstance(data, list) or len(data) == 0:
        return None, ["Expected a non-empty list of menu items"]

    normalized: list[dict] = []
    for idx, item in enumerate(data):
        if not isinstance(item, dict):
            errors.append(f"Item {idx+1}: expected object, got {type(item).__name__}")
            continue

        name = str(item.get("name", "")).strip()
        if not name:
            errors.append(f"Item {idx+1}: name is required")

        price_raw = item.get("price", None)
        price = _coerce_price(price_raw)
        if price_raw not in (None, "") and price is None:
            errors.append(f"Item {idx+1}: price is not numeric")

        notes = item.get("notes", "")
        notes = "" if notes is None else str(notes).strip()

        normalized.append(
            {
                "name": name,
                "price": price,
                "notes": notes,
            }
        )

    return (normalized if not errors else None), errors


def compare_menu_items(expected: list[dict], actual: list[dict]) -> tuple[bool, list[str], list[str]]:
    """
    Compare two menu item lists after validation/normalization.
    Returns (match, errors, warnings).
    - errors: name/price differences (critical)
    - warnings: notes differences (non-critical)
    """
    expected_norm, expected_errors = validate_menu_items(expected)
    actual_norm, actual_errors = validate_menu_items(actual)

    if expected_errors:
        return False, [f"Expected data invalid: {err}" for err in expected_errors], []
    if actual_errors:
        return False, [f"Actual data invalid: {err}" for err in actual_errors], []

    assert expected_norm is not None
    assert actual_norm is not None

    errors: list[str] = []
    warnings: list[str] = []

    if len(expected_norm) != len(actual_norm):
        errors.append(f"Count: saved {len(expected_norm)}, new {len(actual_norm)}")
        return False, errors, warnings

    for idx, (exp, act) in enumerate(zip(expected_norm, actual_norm), 1):
        if exp["name"].strip().lower() != act["name"].strip().lower():
            errors.append(f"#{idx} name: saved '{exp['name']}' → new '{act['name']}'")

        exp_price = exp["price"]
        act_price = act["price"]
        if exp_price is None and act_price is not None:
            errors.append(f"#{idx} price: saved None → new {act_price}")
        elif exp_price is not None and act_price is None:
            errors.append(f"#{idx} price: saved {exp_price} → new None")
        elif exp_price is not None and act_price is not None:
            if abs(exp_price - act_price) > 0.01:
                errors.append(f"#{idx} price: saved {exp_price:.2f} → new {act_price:.2f}")

        exp_notes = exp["notes"].strip()
        act_notes = act["notes"].strip()
        if exp_notes != act_notes:
            warnings.append(f"#{idx} notes differ")

    return len(errors) == 0, errors, warnings


def call_openai(
    prompt: str,
    image_path: Path,
    model: str = "gpt-5.1",
    max_retries: int = 3,
    retry_delay: float = 2.0,
    timeout: float | None = None,
    max_dimension: int | None = None,
    on_retry: "callable | None" = None,
) -> str:
    """
    Send prompt and image to OpenAI and return the response.

    Args:
        prompt: The prompt text
        image_path: Path to the image file
        model: OpenAI model to use
        max_retries: Maximum number of retry attempts
        retry_delay: Base delay between retries (doubles each attempt)
        on_retry: Optional callback(attempt, max_retries, error, wait_time) called before each retry

    Raises:
        APIRetryError: When all retries are exhausted or non-retryable error occurs
    """
    from openai import OpenAI, APIError, RateLimitError, APIConnectionError, APITimeoutError

    client = OpenAI()
    b64_image, mime_type = encode_image(image_path, max_dimension=max_dimension)

    last_error = None
    for attempt in range(max_retries):
        try:
            response = client.responses.create(
                model=model,
                input=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": prompt},
                            {"type": "input_image", "image_url": f"data:{mime_type};base64,{b64_image}"},
                        ],
                    }
                ],
                timeout=timeout,
            )
            return response.output_text

        except RateLimitError as e:
            last_error = e
            wait_time = retry_delay * (2 ** attempt)
            if on_retry:
                on_retry(attempt + 1, max_retries, f"Rate limited: {e}", wait_time)
            time.sleep(wait_time)

        except APITimeoutError as e:
            last_error = e
            wait_time = retry_delay * (2 ** attempt)
            if on_retry:
                on_retry(attempt + 1, max_retries, f"Timeout: {e}", wait_time)
            time.sleep(wait_time)

        except APIConnectionError as e:
            last_error = e
            wait_time = retry_delay * (2 ** attempt)
            if on_retry:
                on_retry(attempt + 1, max_retries, f"Connection error: {e}", wait_time)
            time.sleep(wait_time)

        except APIError as e:
            # Check if it's a server error (5xx) which is retryable
            if hasattr(e, 'status_code') and 500 <= e.status_code < 600:
                last_error = e
                wait_time = retry_delay * (2 ** attempt)
                if on_retry:
                    on_retry(attempt + 1, max_retries, f"Server error ({e.status_code}): {e}", wait_time)
                time.sleep(wait_time)
            else:
                # Client errors (4xx) are not retryable
                raise APIRetryError(f"API error: {e}", retryable=False)

    raise APIRetryError(f"Failed after {max_retries} attempts. Last error: {last_error}", retryable=True)


def parse_json_response(response: str) -> tuple[list[dict] | None, str | None]:
    """
    Parse JSON from response, handling various LLM output formats.
    Returns (data, error_message).
    """
    import re

    if not response:
        return None, "Empty response"

    text = response.strip()

    # Strategy 1: Handle markdown code blocks (```json or ```)
    if "```" in text:
        # Find content between ``` markers
        match = re.search(r"```(?:json)?\s*\n?(.*?)```", text, re.DOTALL)
        if match:
            text = match.group(1).strip()

    # Strategy 2: Find JSON array anywhere in text
    if not text.startswith("["):
        # Look for [ at the start of a line
        lines = text.split("\n")
        for i, line in enumerate(lines):
            stripped = line.strip()
            if stripped.startswith("["):
                text = "\n".join(lines[i:])
                break

    # Strategy 3: Find the outermost [ and ] if still not valid
    if not text.startswith("["):
        start = text.find("[")
        if start != -1:
            # Find matching closing bracket
            depth = 0
            end = -1
            for i, ch in enumerate(text[start:], start):
                if ch == "[":
                    depth += 1
                elif ch == "]":
                    depth -= 1
                    if depth == 0:
                        end = i + 1
                        break
            if end > start:
                text = text[start:end]

    # Strategy 4: Handle trailing text after JSON
    # Find the end of the JSON array
    if text.startswith("["):
        depth = 0
        for i, ch in enumerate(text):
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    text = text[:i + 1]
                    break

    try:
        data = json.loads(text)
        if not isinstance(data, list):
            return None, f"Expected JSON array, got {type(data).__name__}"
        return data, None
    except json.JSONDecodeError as e:
        # Provide helpful error with preview
        preview = text[:150].replace("\n", "\\n")
        if len(text) > 150:
            preview += "..."
        return None, f"JSON parse error: {e.msg}. Preview: {preview}"


def get_test_case_path(image_path: Path) -> Path:
    """Get the path for storing a test case for an image."""
    subdir = image_path.parent.name
    return ANSWERS_DIR / subdir / f"{image_path.stem}.json"


def get_test_case_meta_path(image_path: Path) -> Path:
    """Get the path for storing metadata about which prompts worked."""
    subdir = image_path.parent.name
    return ANSWERS_DIR / subdir / f"{image_path.stem}.meta.json"


def has_test_case(image_path: Path) -> bool:
    """Check if an image has a saved test case."""
    return get_test_case_path(image_path).exists()


def load_test_case(image_path: Path) -> list[dict] | None:
    """Load existing test case for an image."""
    path = get_test_case_path(image_path)
    if path.exists():
        return json.loads(path.read_text())
    return None


def save_test_case(image_path: Path, data: list[dict], prompt_file: Path) -> Path:
    """Save a correct answer as a test case."""
    test_case_path = get_test_case_path(image_path)
    test_case_path.parent.mkdir(parents=True, exist_ok=True)

    test_case_path.write_text(json.dumps(data, indent=2, ensure_ascii=False))

    prompt_text = prompt_file.read_text() if prompt_file.exists() else ""
    prompt_hash = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest() if prompt_text else ""

    # Update metadata with working prompt
    meta_path = get_test_case_meta_path(image_path)
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
    else:
        meta = {"working_prompts": [], "image_path": str(image_path)}

    prompt_name = prompt_file.name
    if prompt_name not in meta["working_prompts"]:
        meta["working_prompts"].append(prompt_name)
    meta["last_updated"] = datetime.now().isoformat()
    if prompt_hash:
        meta["prompt_hash"] = prompt_hash

    meta_path.write_text(json.dumps(meta, indent=2))

    return test_case_path


def backup_prompt(prompt_file: Path) -> Path:
    """Create a timestamped backup of the prompt file."""
    PROMPT_BACKUPS_DIR.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_name = f"{prompt_file.stem}_{timestamp}{prompt_file.suffix}"
    backup_path = PROMPT_BACKUPS_DIR / backup_name

    shutil.copy(prompt_file, backup_path)
    return backup_path


def load_all_test_cases() -> list[tuple[Path, list[dict]]]:
    """Load all existing test cases."""
    test_cases = []

    if not ANSWERS_DIR.exists():
        return test_cases

    for subdir in ANSWERS_DIR.iterdir():
        if subdir.is_dir():
            for json_file in subdir.glob("*.json"):
                if json_file.name.endswith(".meta.json"):
                    continue

                # Prefer image path recorded in metadata if present
                meta_path = json_file.with_suffix(".meta.json")
                candidate_image: Path | None = None
                if meta_path.exists():
                    try:
                        meta = json.loads(meta_path.read_text())
                        recorded_path = meta.get("image_path")
                        if recorded_path:
                            recorded = Path(recorded_path)
                            if recorded.exists():
                                candidate_image = recorded
                    except Exception:
                        candidate_image = None

                if candidate_image is None:
                    image_subdir = IMAGES_DIR / subdir.name
                    if image_subdir.exists():
                        for img in image_subdir.iterdir():
                            if img.stem == json_file.stem and img.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".gif"):
                                candidate_image = img
                                break

                if candidate_image and candidate_image.exists():
                    try:
                        data = json.loads(json_file.read_text())
                    except Exception:
                        continue
                    test_cases.append((candidate_image, data))

    return test_cases


def get_image_status_summary() -> dict:
    """Get summary of image processing status."""
    images = get_image_files()
    with_test_case = [img for img in images if has_test_case(img)]
    without_test_case = [img for img in images if not has_test_case(img)]

    return {
        "total": len(images),
        "completed": len(with_test_case),
        "pending": len(without_test_case),
        "completed_images": with_test_case,
        "pending_images": without_test_case,
    }


def get_short_image_name(image_path: Path, max_name_len: int = 25) -> str:
    """Get a short display name for an image."""
    name = image_path.name
    if len(name) > max_name_len:
        name = name[:max_name_len - 3] + "..."
    return f"{image_path.parent.name}/{name}"


def load_test_case_meta(image_path: Path) -> dict | None:
    """Load metadata for a test case."""
    meta_path = get_test_case_meta_path(image_path)
    if meta_path.exists():
        try:
            return json.loads(meta_path.read_text())
        except Exception:
            return None
    return None


def save_test_case_meta(image_path: Path, meta: dict) -> None:
    """Save metadata for a test case."""
    meta_path = get_test_case_meta_path(image_path)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2))


def update_regression_status(image_path: Path, status: str, prompt_hash: str) -> None:
    """Update the regression status for an image in its metadata.

    Args:
        image_path: Path to the image
        status: 'passing', 'failing', or 'needs_test'
        prompt_hash: Hash of the prompt used for the test
    """
    meta = load_test_case_meta(image_path) or {"image_path": str(image_path)}
    meta["regression_status"] = status
    meta["regression_prompt_hash"] = prompt_hash
    meta["regression_tested_at"] = datetime.now().isoformat()
    save_test_case_meta(image_path, meta)


def load_all_regression_status(current_prompt_hash: str) -> dict[str, str]:
    """Load regression status for all test cases.

    Returns a dict mapping image path (str) to status ('passing', 'failing', 'needs_test').
    If the prompt hash doesn't match the current one, status is 'needs_test'.
    """
    status_map = {}

    if not ANSWERS_DIR.exists():
        return status_map

    for subdir in ANSWERS_DIR.iterdir():
        if subdir.is_dir():
            for meta_file in subdir.glob("*.meta.json"):
                try:
                    meta = json.loads(meta_file.read_text())
                    image_path = meta.get("image_path")
                    if not image_path:
                        continue

                    saved_prompt_hash = meta.get("regression_prompt_hash", "")
                    saved_status = meta.get("regression_status", "needs_test")

                    # If prompt changed, mark as needing test
                    if saved_prompt_hash != current_prompt_hash:
                        status_map[image_path] = "needs_test"
                    else:
                        status_map[image_path] = saved_status
                except Exception:
                    continue

    return status_map
