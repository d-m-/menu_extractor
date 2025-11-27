#!/usr/bin/env python3
"""
Gradio GUI for menu data extraction.
Streamlined interface focused on rapid prompt iteration with guided workflow.
"""

import hashlib
from pathlib import Path

import gradio as gr

from menu_extractor_core import (
    PROMPTS_DIR,
    PROCESSED_IMAGES_DIR,
    get_image_files,
    get_prompt_files,
    get_prompt_backups,
    load_prompt,
    save_prompt,
    call_openai,
    parse_json_response,
    validate_menu_items,
    compare_menu_items,
    has_test_case,
    load_test_case,
    save_test_case,
    backup_prompt,
    load_all_test_cases,
    get_image_status_summary,
    get_short_image_name,
    update_regression_status,
    load_all_regression_status,
    save_deskewed_image,
    APIRetryError,
)


def get_first_pending_or_first_image():
    """Pick the next pending image if any, otherwise the first available."""
    images = get_image_files()
    if not images:
        return None
    pending = [img for img in images if not has_test_case(img)]
    return pending[0] if pending else images[0]


def get_image_choices():
    """Get image choices for dropdown with status indicators."""
    images = get_image_files()
    choices = []
    for img in images:
        status = "✓" if has_test_case(img) else "○"
        label = f"{status} {img.parent.name}/{img.name[:30]}"
        choices.append((label, str(img)))
    return choices


def get_prompt_choices():
    """Get prompt file choices."""
    prompts = get_prompt_files()
    return [(p.name, str(p)) for p in prompts]


def get_backup_choices():
    """Get prompt backup choices."""
    backups = get_prompt_backups()
    return [(b.name, str(b)) for b in backups[:20]]


def select_image_for_display(show_deskewed: bool, original_path: str | None, deskewed_path: str | None) -> str | None:
    """Pick which image to show based on toggle and availability."""
    if show_deskewed and deskewed_path:
        return deskewed_path
    return original_path


def load_image_and_data(image_path_str, max_dimension=None):
    """Load image and its existing test case if any."""
    if not image_path_str:
        return None, [], "No image selected - choose one from the dropdown above", None, None

    image_path = Path(image_path_str)
    if not image_path.exists():
        return None, [], f"⚠ Image not found: {image_path.name}", None, None

    deskewed_path = save_deskewed_image(image_path, max_dimension=max_dimension)

    existing = load_test_case(image_path)

    if existing:
        table_data = format_table_data(existing)
        status = f"✓ Has test case ({len(existing)} items)"
        data = existing
    else:
        table_data = []
        status = ""
        data = None

    return str(image_path), table_data, status, data, str(deskewed_path) if deskewed_path else None


def format_table_data(data: list[dict]) -> list[list]:
    """Format menu data for dataframe display."""
    rows = []

    for i, item in enumerate(data, 1):
        name = str(item.get("name", ""))
        price = item.get("price", "")
        notes = str(item.get("notes", "") or "")

        if isinstance(price, (int, float)):
            price = f"{price:.2f}"
        elif price is None:
            price = ""

        rows.append([i, name, str(price), notes])

    return rows


def run_extraction(image_path_str, prompt_text, model, timeout, max_dimension):
    """Run OpenAI extraction on the image."""
    if not image_path_str:
        return [], "⚠ Select an image first", None

    if not prompt_text or not prompt_text.strip():
        return [], "⚠ Prompt is empty - open Prompt Editor to add one", None

    image_path = Path(image_path_str)
    if not image_path.exists():
        return [], f"⚠ Image not found: {image_path.name}", None

    retry_messages = []

    def on_retry(attempt, max_retries, error, wait_time):
        retry_messages.append(f"Retry {attempt}/{max_retries}: {error}")

    try:
        timeout_val = float(timeout) if timeout and timeout > 0 else None
        max_dim_val = int(max_dimension) if max_dimension and max_dimension > 0 else None

        response = call_openai(
            prompt_text,
            image_path,
            model,
            timeout=timeout_val,
            max_dimension=max_dim_val,
            on_retry=on_retry,
        )
        data, error = parse_json_response(response)

        if data is None:
            # More helpful error message
            if "Empty response" in str(error):
                return [], "⚠ API returned empty response - try again", None
            return [], f"⚠ Could not parse response: {error[:80]}", None

        validated, validation_errors = validate_menu_items(data)
        if validation_errors:
            errors = "; ".join(validation_errors[:2])
            return [], f"⚠ Data validation failed: {errors}", None

        if validated is None:
            return [], "⚠ Validation returned no data", None

        table_data = format_table_data(validated)
        retry_note = f" (after {len(retry_messages)} retries)" if retry_messages else ""
        status = f"✓ Extracted {len(validated)} items{retry_note}"
        return table_data, status, validated

    except APIRetryError as e:
        retry_info = f" after {len(retry_messages)} attempts" if retry_messages else ""
        msg = str(e)
        # Simplify common errors
        if "rate" in msg.lower():
            return [], f"⚠ Rate limited{retry_info} - wait and try again", None
        if "timeout" in msg.lower():
            return [], f"⚠ Request timed out{retry_info} - try again", None
        if "connection" in msg.lower():
            return [], f"⚠ Connection failed{retry_info} - check your network", None
        return [], f"⚠ API error{retry_info}: {msg[:60]}", None

    except Exception as e:
        err_msg = str(e)
        if "api_key" in err_msg.lower():
            return [], "⚠ OpenAI API key not configured - check .env file", None
        return [], f"⚠ Unexpected error: {err_msg[:80]}", None


def approve_result(image_path_str, prompt_path_str, extracted_data, prompt_text=None):
    """Save the extracted data as a test case."""
    if not image_path_str:
        return "⚠ No image selected"
    if not extracted_data:
        return "⚠ No data to save - click Extract first"

    image_path = Path(image_path_str)
    prompt_path = Path(prompt_path_str) if prompt_path_str else PROMPTS_DIR / "01.txt"

    if prompt_text is not None:
        try:
            save_prompt(prompt_path, prompt_text)
        except Exception as e:
            return f"⚠ Save failed: {str(e)[:60]}"

    try:
        saved_path = save_test_case(image_path, extracted_data, prompt_path)
        return f"✓ Saved: {saved_path.name}"
    except PermissionError:
        return "⚠ Permission denied - check file permissions"
    except Exception as e:
        return f"⚠ Save failed: {str(e)[:60]}"


def get_next_pending_image(current_path_str):
    """Get the next image without a test case."""
    images = get_image_files()
    pending = [img for img in images if not has_test_case(img)]

    if not pending:
        return None, "All done!"

    if current_path_str:
        current = Path(current_path_str)
        try:
            idx = pending.index(current)
            next_img = pending[(idx + 1) % len(pending)]
        except ValueError:
            next_img = pending[0]
    else:
        next_img = pending[0]

    return str(next_img), f"{len(pending)} pending"


def get_prompt_hash(prompt_text: str) -> str:
    """Get a hash of the prompt text for change detection."""
    if not prompt_text:
        return ""
    return hashlib.md5(prompt_text.strip().encode()).hexdigest()[:12]


def get_status_summary(regression_status: dict | None = None):
    """Get overall status summary with regression test status.

    Status categories:
    - pending: no test case saved yet
    - needs_test: has test case, but not tested with current prompt
    - passing: tested with current prompt, passes
    - failing: tested with current prompt, fails (includes warnings)
    """
    summary = get_image_status_summary()

    if regression_status is None:
        regression_status = {}

    # Count by regression status
    passing = 0
    failing = 0
    needs_test = 0

    for img in summary['completed_images']:
        img_key = str(img)
        status = regression_status.get(img_key)
        if status == 'passing':
            passing += 1
        elif status in ('failing', 'warning'):
            failing += 1
        else:
            needs_test += 1

    pending_value = summary.get('pending', 0)
    pending_count = pending_value if isinstance(pending_value, int) else len(pending_value)

    parts = []
    if passing:
        parts.append(f"**{passing}** passing")
    if failing:
        parts.append(f"**{failing}** failing")
    if needs_test:
        parts.append(f"**{needs_test}** need test")
    if pending_count:
        parts.append(f"**{pending_count}** pending")

    return " · ".join(parts) if parts else "No images"


def get_image_counter_html(current_path_str: str | None) -> str:
    """Generate image counter HTML showing current position."""
    images = get_image_files()
    if not images or not current_path_str:
        return "<span class='image-counter'>-/-</span>"

    try:
        current = Path(current_path_str)
        idx = images.index(current) + 1
    except (ValueError, TypeError):
        idx = 0

    return f"<span class='image-counter'>{idx}/{len(images)}</span>"


def get_workflow_html(step: int) -> str:
    """Generate workflow indicator HTML with given step active."""
    steps = [
        (1, "View Image"),
        (2, "Extract Data"),
        (3, "Review & Approve"),
    ]
    html = '<div id="workflow-steps" style="display:flex; gap:16px; margin-bottom:12px; flex-wrap:wrap;">'
    for num, label in steps:
        if num < step:
            cls = "step-done"
        elif num == step:
            cls = "step-active"
        else:
            cls = "step-pending"
        html += f'<span class="workflow-step {cls}" data-step="{num}"><span class="step-number">{num}</span> {label}</span>'
    html += '</div>'
    return html


def build_regression_html(results: list, paths: dict) -> str:
    """Build HTML table for regression results with View/Accept buttons."""
    if not results:
        return "<div id='regression-results'><p style='color:#888;font-size:12px;'>All tests passing</p></div>"

    rows_html = ""
    for short_name, issue in results:
        full_path = paths.get(short_name, "")
        escaped_path = full_path.replace("'", "\\'")
        rows_html += f"""
        <tr>
            <td class="reg-name">{short_name}</td>
            <td class="reg-issue">{issue}</td>
            <td class="reg-actions">
                <button class="reg-btn reg-view" onclick="window.regAction('view', '{escaped_path}')">View</button>
                <button class="reg-btn reg-accept" onclick="window.regAction('accept', '{escaped_path}')">Accept</button>
            </td>
        </tr>"""

    return f"""<div id='regression-results'>
        <table class="reg-table">
            <thead><tr><th>Image</th><th>Issue</th><th>Actions</th></tr></thead>
            <tbody>{rows_html}</tbody>
        </table>
    </div>"""


def run_regression_single(prompt_text, prompt_hash, image_path, expected_data, model, timeout_val, max_dim_val):
    """Run a single regression test. Returns (status, issue, extracted_data).
    Notes differences are ignored - only name/price matter.
    Also persists the result to metadata.
    """
    try:
        response = call_openai(
            prompt_text,
            image_path,
            model,
            timeout=timeout_val,
            max_dimension=max_dim_val,
        )
        data, error = parse_json_response(response)
        if data is None:
            update_regression_status(image_path, 'failing', prompt_hash)
            return 'failing', f"Parse: {str(error)[:50]}", None

        ok, errors, _warnings = compare_menu_items(expected_data, data)
        # Ignore warnings (notes differences) - only errors matter
        if ok:
            update_regression_status(image_path, 'passing', prompt_hash)
            return 'passing', None, data
        else:
            update_regression_status(image_path, 'failing', prompt_hash)
            reason = errors[0] if errors else "Mismatch"
            return 'failing', f"✗ {reason}", data
    except APIRetryError as e:
        update_regression_status(image_path, 'failing', prompt_hash)
        return 'failing', f"API: {str(e)[:50]}", None
    except Exception as e:
        update_regression_status(image_path, 'failing', prompt_hash)
        return 'failing', f"Error: {str(e)[:50]}", None


def run_regression_ui_generator(prompt_text, model, timeout, max_dimension, current_regression_status):
    """Generator that runs regression tests one-by-one, yielding after each.

    Yields (results_so_far, summary, image_paths, extracted_data_map, issues_map, regression_status, status_summary, prompt_hash) after each test.
    - results: [[short_name, issue], ...] for display (only failing tests)
    - image_paths: {short_name: full_path} for navigation
    - extracted_data_map: {full_path: extracted_data} for accepting new results
    - issues_map: {full_path: issue_text} for preserving issue messages
    """
    if not prompt_text or not prompt_text.strip():
        yield ([], "⚠ No prompt text - edit prompt first", {}, {}, {}, current_regression_status or {}, get_status_summary(current_regression_status), "")
        return

    prompt_hash = get_prompt_hash(prompt_text)

    cases = load_all_test_cases()
    if not cases:
        yield ([], "No test cases found", {}, {}, {}, current_regression_status or {}, get_status_summary(current_regression_status), prompt_hash)
        return

    timeout_val = float(timeout) if timeout and timeout > 0 else None
    max_dim_val = int(max_dimension) if max_dimension and max_dimension > 0 else None

    results = []
    image_paths = {}
    extracted_data_map = {}  # full_path -> extracted data (for Accept button)
    issues_map = {}  # full_path -> issue text (for preserving messages)
    regression_status = dict(current_regression_status) if current_regression_status else {}
    passed = 0
    failed = 0
    total = len(cases)

    for i, (image_path, expected_data) in enumerate(cases):
        short_name = get_short_image_name(image_path)
        full_path = str(image_path)
        image_paths[short_name] = full_path

        status, issue, extracted = run_regression_single(
            prompt_text, prompt_hash, image_path, expected_data, model, timeout_val, max_dim_val
        )

        regression_status[full_path] = status

        if extracted:
            extracted_data_map[full_path] = extracted

        if status == 'passing':
            passed += 1
        else:
            failed += 1
            issues_map[full_path] = issue
            results.append([short_name, issue])

        # Build summary
        summary = f"✓ {passed} / ✗ {failed} of {total}"

        yield (results.copy(), summary, image_paths.copy(), extracted_data_map.copy(),
               issues_map.copy(), regression_status.copy(), get_status_summary(regression_status), prompt_hash)

    # Final summary
    summary = f"✓ {passed}/{total} passed"
    if failed:
        summary += f" | ✗ {failed} failed"

    yield (results, summary, image_paths, extracted_data_map, issues_map, regression_status, get_status_summary(regression_status), prompt_hash)


def create_app():
    """Create the Gradio interface."""

    custom_css = """
    /* Hidden inputs for JS-to-Python communication */
    .hidden-input, #regression-action, #regression-action-path {
        position: absolute !important;
        left: -9999px !important;
        width: 1px !important;
        height: 1px !important;
        overflow: hidden !important;
        opacity: 0 !important;
        pointer-events: none !important;
        clip: rect(0, 0, 0, 0) !important;
    }

    /* Overall app styling - use full width, smaller fonts */
    .gradio-container {
        max-width: 100% !important;
        padding: 8px 16px !important;
        font-size: 13px !important;
    }
    .gradio-container h1 { font-size: 1.4em !important; margin: 0 !important; }
    .gradio-container h3 { font-size: 1.1em !important; margin: 8px 0 4px 0 !important; }
    .gradio-container button { font-size: 12px !important; padding: 6px 12px !important; }
    .gradio-container input, .gradio-container textarea, .gradio-container select { font-size: 12px !important; }
    .gradio-container label { font-size: 11px !important; }

    /* Image section - large and zoomable */
    #main-image {
        height: 55vh !important;
        min-height: 350px;
        max-height: 600px;
        border: 1px solid #e0e0e0;
        border-radius: 6px;
        background: #f8f8f8;
        overflow: hidden;
        position: relative;
    }
    #main-image img {
        width: 100% !important;
        height: 100% !important;
        object-fit: contain !important;
        cursor: grab;
        transform-origin: 0 0;
        transition: none !important;
    }
    #main-image img.zoomed {
        cursor: move;
        width: auto !important;
        height: auto !important;
        max-width: none !important;
        max-height: none !important;
        object-fit: none !important;
    }
    .dark #main-image {
        border-color: #444;
        background: #1a1a1a;
    }
    /* Zoom level indicator */
    #zoom-indicator {
        position: absolute;
        bottom: 8px;
        right: 8px;
        background: rgba(0,0,0,0.6);
        color: white;
        padding: 3px 8px;
        border-radius: 4px;
        font-size: 11px;
        font-family: monospace;
        pointer-events: none;
        opacity: 0;
        transition: opacity 0.2s ease;
    }
    #zoom-indicator.visible {
        opacity: 1;
    }

    /* Data table - compact with wrapping text */
    #data-table {
        width: 100% !important;
        max-height: 280px;
        overflow-y: auto;
        overflow-x: hidden !important;
    }
    #data-table table {
        width: 100% !important;
        table-layout: fixed !important;
        font-size: 11px !important;
    }
    #data-table th, #data-table td,
    #data-table .cell-wrap, #data-table .cell-wrap span,
    #data-table [data-testid="cell"] {
        padding: 3px 5px !important;
        line-height: 1.3 !important;
        white-space: normal !important;
        word-wrap: break-word !important;
        word-break: break-word !important;
        overflow-wrap: break-word !important;
        vertical-align: top !important;
        overflow: visible !important;
        text-overflow: clip !important;
        max-width: none !important;
    }
    /* Column widths - target colgroup and headers */
    #data-table col:nth-child(1), #data-table th:nth-child(1), #data-table td:nth-child(1) { width: 34px !important; min-width: 34px !important; max-width: 34px !important; text-align: center !important; }
    #data-table col:nth-child(2), #data-table th:nth-child(2), #data-table td:nth-child(2) { width: 40% !important; }
    #data-table col:nth-child(3), #data-table th:nth-child(3), #data-table td:nth-child(3) { width: 70px !important; min-width: 70px !important; max-width: 70px !important; text-align: right !important; }
    #data-table col:nth-child(4), #data-table th:nth-child(4), #data-table td:nth-child(4) { width: auto !important; }

    /* Regression results HTML table */
    #regression-html-container {
        max-height: 250px;
        overflow-y: auto;
    }
    .reg-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 11px;
    }
    .reg-table th, .reg-table td {
        padding: 6px 8px;
        text-align: left;
        border-bottom: 1px solid #e0e0e0;
    }
    .reg-table th {
        background: #f5f5f5;
        font-weight: 600;
        font-size: 10px;
        text-transform: uppercase;
        color: #666;
    }
    .reg-table tr:hover { background: #f9f9f9; }
    .reg-name { width: 30%; word-break: break-word; }
    .reg-issue { width: 50%; color: #c62828; word-break: break-word; }
    .reg-actions { width: 20%; white-space: nowrap; text-align: right; }
    .reg-btn {
        padding: 3px 8px;
        font-size: 10px;
        border: 1px solid #ccc;
        border-radius: 3px;
        cursor: pointer;
        margin-left: 4px;
    }
    .reg-btn:hover { background: #e8e8e8; }
    .reg-view { background: #fff; }
    .reg-accept { background: #4CAF50; color: white; border-color: #4CAF50; }
    .reg-accept:hover { background: #43a047; }
    .dark .reg-table th { background: #333; color: #aaa; }
    .dark .reg-table td { border-color: #444; }
    .dark .reg-table tr:hover { background: #2a2a2a; }
    .dark .reg-btn { background: #333; border-color: #555; color: #ddd; }
    .dark .reg-accept { background: #2e7d32; border-color: #2e7d32; }

    /* Prompt editor */
    #prompt-editor textarea {
        font-family: 'SF Mono', 'Consolas', 'Monaco', monospace !important;
        font-size: 11px !important;
        line-height: 1.5 !important;
        padding: 8px !important;
        border-radius: 6px !important;
        background: #fafafa !important;
    }
    .dark #prompt-editor textarea {
        background: #1e1e1e !important;
    }
    #prompt-editor {
        transition: box-shadow 0.3s ease;
    }
    #prompt-editor:focus-within {
        box-shadow: 0 0 0 2px rgba(76, 175, 80, 0.3);
        border-radius: 6px;
    }

    /* Status text */
    .status-text {
        font-family: monospace;
        font-size: 11px;
    }

    /* Primary actions */
    .action-buttons button {
        min-height: 36px !important;
        font-weight: 600 !important;
        font-size: 12px !important;
    }

    /* Navigation bar */
    .nav-bar {
        background: #f5f5f5;
        border-radius: 6px;
        padding: 6px 10px;
        margin-bottom: 6px;
    }
    .dark .nav-bar {
        background: #2a2a2a;
    }

    /* Keyboard hints */
    .kbd {
        display: inline-block;
        background: #eee;
        border: 1px solid #ccc;
        border-radius: 3px;
        padding: 1px 6px;
        font-family: monospace;
        font-size: 11px;
        color: #555;
        margin: 0 2px;
    }
    .dark .kbd { background: #333; border-color: #555; color: #aaa; }
    .hint-text { font-size: 12px; color: #777; }

    /* Guided workflow - step indicator */
    .workflow-step {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 12px;
        border-radius: 16px;
        font-size: 13px;
        font-weight: 500;
        transition: all 0.2s ease;
    }
    .step-number {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 20px;
        height: 20px;
        border-radius: 50%;
        font-size: 11px;
        font-weight: 700;
    }
    .step-active .step-number { background: #4CAF50; color: white; }
    .step-active { background: #E8F5E9; color: #2E7D32; }
    .step-pending .step-number { background: #e0e0e0; color: #666; }
    .step-pending { background: #f5f5f5; color: #666; }
    .step-done .step-number { background: #81C784; color: white; }
    .step-done { background: #C8E6C9; color: #388E3C; }
    .dark .step-pending { background: #333; color: #999; }
    .dark .step-active { background: #1B5E20; color: #A5D6A7; }
    .dark .step-done { background: #2E7D32; color: #A5D6A7; }

    /* Loading spinner animation */
    @keyframes spin {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }
    .loading-indicator {
        display: inline-block;
        width: 14px;
        height: 14px;
        border: 2px solid #ccc;
        border-top-color: #4CAF50;
        border-radius: 50%;
        animation: spin 0.8s linear infinite;
        margin-right: 8px;
        vertical-align: middle;
    }

    /* Success/error status colors */
    .status-success { color: #2E7D32 !important; }
    .status-error { color: #C62828 !important; }
    .status-info { color: #1565C0 !important; }

    /* Extraction status dynamic styling */
    #extraction-status input {
        font-weight: 500 !important;
        transition: color 0.2s ease;
    }

    /* Auto-focus effect for Extract button when new image loaded */
    .pulse-once {
        animation: pulse 0.5s ease-out;
    }
    @keyframes pulse {
        0% { box-shadow: 0 0 0 0 rgba(76, 175, 80, 0.5); }
        100% { box-shadow: 0 0 0 10px rgba(76, 175, 80, 0); }
    }

    /* Item count badge in results */
    .item-count-badge {
        display: inline-block;
        background: #4CAF50;
        color: white;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 12px;
        font-weight: 600;
        margin-left: 8px;
    }

    /* Dark mode enhancements */
    .dark .nav-bar {
        background: #252525 !important;
        border: 1px solid #333;
    }
    .dark .hint-text { color: #888 !important; }
    .dark .kbd {
        background: #333 !important;
        border-color: #444 !important;
        color: #aaa !important;
    }
    .dark #extraction-status input {
        background: transparent !important;
    }
    .dark #lightbox-hint {
        background: rgba(0,0,0,0.8) !important;
    }
    /* Dark mode workflow steps */
    .dark .step-pending .step-number { background: #444; color: #888; }
    .dark .step-active .step-number { background: #4CAF50; color: white; }
    .dark .step-done .step-number { background: #66BB6A; color: white; }
    /* Dark mode buttons */
    .dark .action-buttons button[variant="secondary"] {
        border-color: #444 !important;
    }

    /* Image counter */
    .image-counter-wrap {
        display: flex;
        align-items: center;
        justify-content: center;
        min-width: 70px;
    }
    .image-counter {
        font-family: 'SF Mono', monospace;
        font-size: 13px;
        color: #666;
        background: #eee;
        padding: 4px 10px;
        border-radius: 12px;
        white-space: nowrap;
    }
    .dark .image-counter {
        background: #333;
        color: #aaa;
    }

    /* Smooth transitions for UI elements */
    button {
        transition: all 0.15s ease !important;
    }
    button:active {
        transform: scale(0.97) !important;
    }
    .workflow-step {
        transition: all 0.2s ease;
    }
    #main-image img {
        transition: opacity 0.2s ease;
    }
    #data-table {
        transition: opacity 0.15s ease;
    }

    /* Subtle hover effects */
    .nav-bar button:hover {
        filter: brightness(1.05);
    }
    .action-buttons button:hover {
        filter: brightness(1.05);
    }

    /* Mobile/tablet responsiveness */
    @media (max-width: 768px) {
        .gradio-container { padding: 8px !important; }
        #main-image { height: 40vh !important; min-height: 250px; }
        .nav-bar { flex-wrap: wrap; gap: 8px; }
        .nav-bar > div:first-child { width: 100%; }
        .action-buttons { flex-wrap: wrap; }
        .action-buttons button { min-width: 100px !important; }
        #data-table { font-size: 12px !important; }
        #data-table th, #data-table td { padding: 6px 8px !important; }
        .hint-text { display: none; }
        #workflow-steps { justify-content: center; }
        .workflow-step { font-size: 11px; padding: 3px 8px; }
    }

    @media (max-width: 480px) {
        #main-image { height: 35vh !important; }
        .action-buttons button { width: 100% !important; }
        #shortcut-modal > div { margin: 16px; padding: 16px; }
    }
    """

    with gr.Blocks(
        title="Menu Extractor",
        theme=gr.themes.Soft(),
        css=custom_css,
    ) as demo:
        # State
        extracted_data_state = gr.State(None)
        deskewed_image_state = gr.State(None)
        current_prompt_path = gr.State(str(PROMPTS_DIR / "01.txt"))
        regression_paths_state = gr.State({})  # Maps short_name -> full_path for regression results
        regression_extracted_state = gr.State({})  # Maps full_path -> extracted data for Accept
        regression_issues_state = gr.State({})  # Maps full_path -> issue text for preserving messages
        regression_status_state = gr.State({})  # Maps image_path -> 'passing'/'failing'
        prompt_hash_state = gr.State("")  # Hash of current prompt for change detection


        # Header with title and progress
        with gr.Row():
            gr.Markdown("# Menu Extractor")
            status_display = gr.Markdown(get_status_summary())

        # ===== NAVIGATION BAR =====
        with gr.Row(elem_classes=["nav-bar"]):
            image_dropdown = gr.Dropdown(
                choices=get_image_choices(),
                label=None,
                filterable=True,
                allow_custom_value=False,
                scale=5,
                container=False,
            )
            image_counter = gr.HTML(
                value="<span class='image-counter'>-/-</span>",
                elem_classes=["image-counter-wrap"],
            )
            prev_btn = gr.Button("← Prev", size="sm", scale=1, min_width=80)
            next_btn = gr.Button("Next →", size="sm", scale=1, min_width=80)
            next_pending_btn = gr.Button("Skip to Pending", size="sm", scale=1, variant="primary", min_width=120)

        # ===== MAIN CONTENT: Image (left) + Table (right) =====
        with gr.Row():
            # LEFT COLUMN: Image
            with gr.Column(scale=1):
                image_preview = gr.Image(
                    label=None,
                    height="55vh",
                    show_download_button=False,
                    interactive=False,
                    show_fullscreen_button=True,
                    elem_id="main-image",
                    container=False,
                )
                with gr.Row():
                    image_status = gr.Textbox(
                        show_label=False,
                        interactive=False,
                        lines=1,
                        container=False,
                        elem_classes=["status-text"],
                        scale=3,
                    )
                    deskew_toggle = gr.Checkbox(
                        label="Show deskewed image",
                        value=True,
                        container=False,
                        scale=1,
                    )
                gr.HTML('<span class="hint-text">Scroll to zoom, drag to pan, double-click to reset</span>')

            # RIGHT COLUMN: Table + Actions
            with gr.Column(scale=1):
                # Workflow guidance
                workflow_indicator = gr.HTML(
                    value="""
                    <div id="workflow-steps" style="display:flex; gap:16px; margin-bottom:12px; flex-wrap:wrap;">
                        <span class="workflow-step step-active" data-step="1"><span class="step-number">1</span> View Image</span>
                        <span class="workflow-step step-pending" data-step="2"><span class="step-number">2</span> Extract Data</span>
                        <span class="workflow-step step-pending" data-step="3"><span class="step-number">3</span> Review & Approve</span>
                    </div>
                    """,
                    elem_id="workflow-indicator",
                )

                # Data table
                result_table = gr.Dataframe(
                    headers=["#", "Name", "€", "Notes"],
                    datatype=["number", "str", "str", "str"],
                    col_count=(4, "fixed"),
                    row_count=(10, "dynamic"),
                    interactive=False,
                    elem_id="data-table",
                    wrap=True,
                )

                # Actions row
                with gr.Row(elem_classes=["action-buttons"]):
                    extract_btn = gr.Button("Extract", variant="primary", scale=2)
                    approve_btn = gr.Button("Approve", variant="primary", scale=1)
                    reject_btn = gr.Button("Reject & Edit Prompt", variant="secondary", scale=1)

                extraction_status = gr.Textbox(
                    show_label=False,
                    interactive=False,
                    lines=1,
                    container=False,
                    elem_classes=["status-text"],
                    elem_id="extraction-status",
                )

        # Keyboard shortcuts hint
        gr.HTML("""
        <div class="hint-text" style="margin-top:8px;">
            Shortcuts: <span class="kbd">E</span> Extract
            <span class="kbd">A</span> Approve
            <span class="kbd">S</span> Skip to pending
            <span class="kbd">←</span><span class="kbd">→</span> Nav
            <span class="kbd">?</span> Help
        </div>
        <div id="shortcut-modal" style="display:none; position:fixed; top:0; left:0; width:100%; height:100%; background:rgba(0,0,0,0.7); z-index:9999; justify-content:center; align-items:center;">
            <div style="background:white; padding:24px 32px; border-radius:12px; max-width:500px; box-shadow:0 8px 32px rgba(0,0,0,0.3);">
                <h3 style="margin:0 0 16px 0; font-size:18px;">Keyboard Shortcuts</h3>
                <div style="display:grid; grid-template-columns:auto 1fr; gap:8px 16px; font-size:14px;">
                    <span class="kbd">E</span><span>Extract data from image</span>
                    <span class="kbd">A</span><span>Approve and save result</span>
                    <span class="kbd">S</span><span>Skip to next pending image</span>
                    <span class="kbd">←</span> / <span class="kbd">→</span><span>Previous/Next image</span>
                    <span class="kbd">Ctrl+S</span><span>Save prompt changes</span>
                    <span class="kbd">?</span><span>Show this help</span>
                </div>
                <h4 style="margin:20px 0 12px 0; font-size:15px; color:#666;">Image Zoom:</h4>
                <div style="display:grid; grid-template-columns:auto 1fr; gap:8px 16px; font-size:14px;">
                    <span>Scroll wheel</span><span>Zoom in/out</span>
                    <span class="kbd">+</span> / <span class="kbd">-</span><span>Zoom in/out</span>
                    <span class="kbd">0</span> / <span class="kbd">Esc</span><span>Reset zoom</span>
                    <span>Drag</span><span>Pan when zoomed</span>
                    <span>Double-click</span><span>Reset zoom</span>
                </div>
                <div style="text-align:center; margin-top:20px;">
                    <button onclick="document.getElementById('shortcut-modal').style.display='none'" style="padding:8px 24px; border:none; background:#4CAF50; color:white; border-radius:6px; cursor:pointer; font-size:14px;">Got it</button>
                </div>
            </div>
        </div>
        """)

        # ===== PROMPT SECTION (Always visible) =====
        gr.Markdown("### Prompt")
        prompt_editor = gr.Textbox(
            show_label=False,
            lines=8,
            max_lines=12,
            elem_id="prompt-editor",
            value=load_prompt(PROMPTS_DIR / "01.txt") if (PROMPTS_DIR / "01.txt").exists() else "",
        )
        with gr.Row():
            save_prompt_btn = gr.Button("Save Prompt", size="sm")
            prompt_status = gr.Textbox(
                show_label=False,
                interactive=False,
                lines=1,
                scale=3,
                container=False,
                elem_classes=["status-text"],
            )

        # ===== SETTINGS SECTION (Accordion) =====
        with gr.Accordion("Settings", open=False):
            with gr.Row():
                model_dropdown = gr.Dropdown(
                    choices=["gpt-5.1", "gpt-5.1-mini", "gpt-5.1-nano"],
                    value="gpt-5.1",
                    label="Model",
                )
                timeout_number = gr.Number(value=120, label="Timeout (s)", precision=0)
                max_dim_number = gr.Number(value=2048, label="Max dimension", precision=0)

            with gr.Row():
                prompt_dropdown = gr.Dropdown(
                    choices=get_prompt_choices(),
                    value=str(PROMPTS_DIR / "01.txt") if (PROMPTS_DIR / "01.txt").exists() else None,
                    label="Prompt File",
                )
                backup_dropdown = gr.Dropdown(
                    choices=get_backup_choices(),
                    label="Load Backup",
                )

        # ===== REGRESSION TESTS SECTION =====
        gr.Markdown("### Regression Tests")
        with gr.Row():
            regression_btn = gr.Button("Run Regression Tests", variant="secondary")
            regression_result = gr.Textbox(label="Result", interactive=False, lines=1, scale=2)

        regression_html = gr.HTML(
            value="<div id='regression-results'><p style='color:#888;font-size:12px;'>No regression tests run yet</p></div>",
            elem_id="regression-html-container",
        )
        # Hidden components for button actions - rendered but visually hidden via elem_classes
        regression_action = gr.Textbox(elem_id="regression-action", container=False, show_label=False, elem_classes=["hidden-input"])
        regression_action_path = gr.Textbox(elem_id="regression-action-path", container=False, show_label=False, elem_classes=["hidden-input"])

        # ===== EVENT HANDLERS =====

        def on_image_select(image_path_str, show_deskewed, max_dimension):
            if not image_path_str:
                return None, [], "No image selected", None, "", get_workflow_html(1), get_image_counter_html(None), None
            img_path, table, status, data, deskewed_path = load_image_and_data(image_path_str, max_dimension)
            # If has data, start at step 3, otherwise step 1
            step = 3 if data else 1
            preview_path = select_image_for_display(show_deskewed, img_path, deskewed_path)
            return preview_path, table, status, data, "", get_workflow_html(step), get_image_counter_html(image_path_str), deskewed_path

        image_dropdown.change(
            on_image_select,
            inputs=[image_dropdown, deskew_toggle, max_dim_number],
            outputs=[image_preview, result_table, image_status, extracted_data_state, extraction_status, workflow_indicator, image_counter, deskewed_image_state],
        ).then(None, None, None, js="() => { setTimeout(window.fixTableStyles, 50); }")

        def on_prompt_file_select(prompt_path_str):
            if prompt_path_str and Path(prompt_path_str).exists():
                text = load_prompt(Path(prompt_path_str))
                new_hash = get_prompt_hash(text)
                new_status = load_all_regression_status(new_hash)
                return (
                    text,
                    prompt_path_str,
                    "",
                    new_hash,
                    new_status,
                    get_status_summary(new_status),
                )
            return "", prompt_path_str, "Prompt file not found", "", {}, get_status_summary({})

        prompt_dropdown.change(
            on_prompt_file_select,
            inputs=[prompt_dropdown],
            outputs=[prompt_editor, current_prompt_path, prompt_status, prompt_hash_state, regression_status_state, status_display],
        )

        def on_backup_select(backup_path_str):
            if backup_path_str and Path(backup_path_str).exists():
                text = load_prompt(Path(backup_path_str))
                new_hash = get_prompt_hash(text)
                new_status = load_all_regression_status(new_hash)
                return (
                    text,
                    f"Loaded: {Path(backup_path_str).name}",
                    new_hash,
                    new_status,
                    get_status_summary(new_status),
                )
            return gr.skip(), "Backup not found", gr.skip(), gr.skip(), gr.skip()

        backup_dropdown.change(
            on_backup_select,
            inputs=[backup_dropdown],
            outputs=[prompt_editor, prompt_status, prompt_hash_state, regression_status_state, status_display],
        )

        def on_toggle_deskew(show_deskewed, original_path, deskewed_path):
            return select_image_for_display(show_deskewed, original_path, deskewed_path)

        deskew_toggle.change(
            on_toggle_deskew,
            inputs=[deskew_toggle, image_dropdown, deskewed_image_state],
            outputs=[image_preview],
        )

        def on_max_dim_change(max_dimension, current_image, show_deskewed):
            if not current_image:
                return gr.skip(), gr.skip()
            img_path, _table, _status, _data, deskewed_path = load_image_and_data(current_image, max_dimension)
            preview_path = select_image_for_display(show_deskewed, img_path, deskewed_path)
            return preview_path, deskewed_path

        max_dim_number.change(
            on_max_dim_change,
            inputs=[max_dim_number, image_dropdown, deskew_toggle],
            outputs=[image_preview, deskewed_image_state],
        )

        def on_extract(image_path_str, prompt_text, model, timeout, max_dimension):
            table, status, data = run_extraction(image_path_str, prompt_text, model, timeout, max_dimension)
            # Move to step 3 if extraction succeeded, stay at step 2 if failed
            step = 3 if data else 2
            return table, status, data, get_workflow_html(step)

        extract_btn.click(
            on_extract,
            inputs=[image_dropdown, prompt_editor, model_dropdown, timeout_number, max_dim_number],
            outputs=[result_table, extraction_status, extracted_data_state, workflow_indicator],
        ).then(None, None, None, js="() => { setTimeout(window.fixTableStyles, 50); }")

        def on_approve(image_path_str, prompt_path_str, data, prompt_text, model, timeout, max_dimension, regression_status, show_deskewed):
            status = approve_result(image_path_str, prompt_path_str, data, prompt_text)

            if not status.startswith("✓"):
                return status, gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()

            next_img, pending_info = get_next_pending_image(image_path_str)
            status_summary = get_status_summary(regression_status)
            choices = get_image_choices()

            if next_img:
                img_path, _, img_status, _, deskewed_path = load_image_and_data(next_img, max_dimension)
                # Auto-extract for the next image
                table, extract_status, next_data = run_extraction(next_img, prompt_text, model, timeout, max_dimension)
                step = 3 if next_data else 2
                combined_status = f"{status} → {pending_info}"
                if next_data:
                    combined_status += f" — Extracted {len(next_data)} items"
                else:
                    combined_status += f" — {extract_status}"
                preview_path = select_image_for_display(show_deskewed, img_path, deskewed_path)
                return (
                    combined_status,
                    gr.Dropdown(value=next_img, choices=choices),
                    preview_path,
                    table,
                    img_status,
                    status_summary,
                    next_data,
                    get_workflow_html(step),
                    deskewed_path,
                )
            else:
                return (
                    f"{status} - All done! Run regression tests to verify",
                    gr.Dropdown(value=image_path_str, choices=choices),
                    gr.skip(),
                    [],
                    "All images have test cases!",
                    status_summary,
                    None,
                    get_workflow_html(3),
                    None,
                )

        approve_btn.click(
            on_approve,
            inputs=[image_dropdown, current_prompt_path, extracted_data_state, prompt_editor, model_dropdown, timeout_number, max_dim_number, regression_status_state, deskew_toggle],
            outputs=[extraction_status, image_dropdown, image_preview, result_table, image_status, status_display, extracted_data_state, workflow_indicator, deskewed_image_state],
        ).then(None, None, None, js="() => { setTimeout(window.fixTableStyles, 50); }")

        def on_reject(prompt_path_str, prompt_text):
            if not prompt_path_str:
                return "No prompt file", gr.update()

            prompt_path = Path(prompt_path_str)
            if not prompt_path.exists():
                return f"Not found: {prompt_path}", gr.update()

            # Save current prompt before backing up (if we have text)
            if prompt_text:
                save_prompt(prompt_path, prompt_text)
            backup_path = backup_prompt(prompt_path)

            # Update dropdown with new choices and clear selection
            return f"Backed up: {backup_path.name} - Edit prompt and re-extract", gr.update(choices=get_backup_choices(), value=None)

        reject_btn.click(
            on_reject,
            inputs=[current_prompt_path, prompt_editor],
            outputs=[prompt_status, backup_dropdown],
        ).then(None, None, None, js="() => { document.getElementById('prompt-editor')?.scrollIntoView({ behavior: 'smooth', block: 'center' }); document.querySelector('#prompt-editor textarea')?.focus(); }")

        def on_save_prompt(prompt_path_str, prompt_text):
            if not prompt_path_str:
                return "No prompt file selected"
            if prompt_text is None:
                # Textbox not yet interacted with - reload from file
                prompt_path = Path(prompt_path_str)
                if prompt_path.exists():
                    return f"Prompt not modified - nothing to save"
                return "No prompt text to save"
            prompt_path = Path(prompt_path_str)
            try:
                save_prompt(prompt_path, prompt_text)
                return f"✓ Saved: {prompt_path.name}"
            except Exception as e:
                return f"Save failed: {e}"

        save_prompt_btn.click(
            on_save_prompt,
            inputs=[current_prompt_path, prompt_editor],
            outputs=[prompt_status],
        )

        def on_prompt_change(prompt_text, current_hash, current_regression_status):
            """Detect prompt changes and invalidate regression results."""
            new_hash = get_prompt_hash(prompt_text)
            if new_hash != current_hash and current_hash != "":
                # Prompt changed - clear all regression status
                return new_hash, {}, get_status_summary({})
            elif current_hash == "":
                # First load - just set the hash
                return new_hash, current_regression_status, gr.skip()
            return gr.skip(), gr.skip(), gr.skip()

        prompt_editor.change(
            on_prompt_change,
            inputs=[prompt_editor, prompt_hash_state, regression_status_state],
            outputs=[prompt_hash_state, regression_status_state, status_display],
        )

        def on_next_pending(current, show_deskewed, max_dimension):
            next_img, info = get_next_pending_image(current)
            if next_img:
                img_path, table, status, data, deskewed_path = load_image_and_data(next_img, max_dimension)
                step = 3 if data else 1
                preview_path = select_image_for_display(show_deskewed, img_path, deskewed_path)
                return next_img, preview_path, table, status, data, info, get_workflow_html(step), get_image_counter_html(next_img), deskewed_path
            return gr.skip(), gr.skip(), [], info, None, info, get_workflow_html(1), gr.skip(), None

        next_pending_btn.click(
            on_next_pending,
            inputs=[image_dropdown, deskew_toggle, max_dim_number],
            outputs=[image_dropdown, image_preview, result_table, image_status, extracted_data_state, extraction_status, workflow_indicator, image_counter, deskewed_image_state],
        ).then(None, None, None, js="() => { setTimeout(window.fixTableStyles, 50); }")

        def navigate_images(current, direction, show_deskewed, max_dimension):
            choices = get_image_choices()
            if not choices:
                return gr.skip(), gr.skip(), [], "No images", None, get_workflow_html(1), get_image_counter_html(None), None

            paths = [c[1] for c in choices]
            try:
                idx = paths.index(current) if current else 0
                new_idx = (idx + direction) % len(paths)
            except (ValueError, TypeError):
                new_idx = 0

            new_path = paths[new_idx]
            img_path, table, status, data, deskewed_path = load_image_and_data(new_path, max_dimension)
            step = 3 if data else 1
            preview_path = select_image_for_display(show_deskewed, img_path, deskewed_path)
            return new_path, preview_path, table, status, data, get_workflow_html(step), get_image_counter_html(new_path), deskewed_path

        prev_btn.click(
            lambda x, show, dim: navigate_images(x, -1, show, dim),
            inputs=[image_dropdown, deskew_toggle, max_dim_number],
            outputs=[image_dropdown, image_preview, result_table, image_status, extracted_data_state, workflow_indicator, image_counter, deskewed_image_state],
        ).then(None, None, None, js="() => { setTimeout(window.fixTableStyles, 50); }")

        next_btn.click(
            lambda x, show, dim: navigate_images(x, 1, show, dim),
            inputs=[image_dropdown, deskew_toggle, max_dim_number],
            outputs=[image_dropdown, image_preview, result_table, image_status, extracted_data_state, workflow_indicator, image_counter, deskewed_image_state],
        ).then(None, None, None, js="() => { setTimeout(window.fixTableStyles, 50); }")

        def on_regression(prompt_text, model, timeout, max_dimension, current_regression_status):
            """Generator for live-updating regression tests."""
            for results, summary, paths, extracted_map, issues_map, new_status, status_summary, new_prompt_hash in run_regression_ui_generator(
                prompt_text, model, timeout, max_dimension, current_regression_status
            ):
                html = build_regression_html(results, paths)
                yield html, summary, paths, extracted_map, issues_map, new_status, status_summary, new_prompt_hash

        regression_btn.click(
            on_regression,
            inputs=[prompt_editor, model_dropdown, timeout_number, max_dim_number, regression_status_state],
            outputs=[regression_html, regression_result, regression_paths_state, regression_extracted_state, regression_issues_state, regression_status_state, status_display, prompt_hash_state],
        )

        def on_regression_action(action_raw, path, paths_map, extracted_map, issues_map, regression_status, prompt_path_str, prompt_hash, prompt_text, show_deskewed, max_dimension):
            """Handle View or Accept button clicks from regression table."""
            if not action_raw or not path:
                return (gr.skip(),) * 15

            # Parse action (format: "action_timestamp")
            action = action_raw.split("_")[0] if "_" in action_raw else action_raw

            if action == "view":
                img_path, table, status, data, deskewed_path = load_image_and_data(path, max_dimension)
                step = 3 if data else 1
                preview_path = select_image_for_display(show_deskewed, img_path, deskewed_path)
                return (
                    path,  # image_dropdown
                    preview_path,  # image_preview
                    table,  # result_table
                    status,  # image_status
                    data,  # extracted_data_state
                    get_workflow_html(step),  # workflow_indicator
                    get_image_counter_html(path),  # image_counter
                    deskewed_path,  # deskewed_image_state
                    gr.skip(),  # regression_html
                    gr.skip(),  # regression_result
                    gr.skip(),  # status_display
                    gr.skip(),  # regression_status_state
                    gr.skip(),  # regression_paths_state
                    gr.skip(),  # regression_extracted_state
                    gr.skip(),  # regression_issues_state
                )

            elif action == "accept":
                extracted_data = extracted_map.get(path)
                if not extracted_data:
                    return (gr.skip(),) * 15

                prompt_path = Path(prompt_path_str) if prompt_path_str else PROMPTS_DIR / "01.txt"
                if prompt_text is not None:
                    try:
                        save_prompt(prompt_path, prompt_text)
                    except Exception as e:
                        return (
                            gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(),
                            gr.skip(),  # deskewed_image_state
                            gr.skip(),  # regression_html
                            gr.skip(),  # regression_result
                            f"⚠ Save failed: {str(e)[:60]}",
                            gr.skip(), gr.skip(), gr.skip(), gr.skip(),
                        )

                # Save the new test case
                image_path = Path(path)
                save_test_case(image_path, extracted_data, prompt_path)

                # Update regression status to passing and persist to metadata
                update_regression_status(image_path, 'passing', prompt_hash)

                new_status = dict(regression_status)
                new_status[path] = 'passing'

                # Update all state maps to remove the accepted item
                new_paths = {k: v for k, v in paths_map.items() if v != path and new_status.get(v) != 'passing'}
                new_extracted = {k: v for k, v in extracted_map.items() if k != path}
                new_issues = {k: v for k, v in issues_map.items() if k != path}
                total_tests = len(new_status)
                failed = sum(1 for v in new_status.values() if v != 'passing')
                passed = total_tests - failed
                summary_text = f"✓ {passed}/{total_tests} passed"
                if failed:
                    summary_text += f" | ✗ {failed} failed"

                # Rebuild HTML with preserved issue messages
                new_results = []
                for short_name, full_path in new_paths.items():
                    issue = new_issues.get(full_path, "✗ Failed")
                    new_results.append([short_name, issue])

                html = build_regression_html(new_results, new_paths)

                return (
                    gr.skip(),  # image_dropdown
                    gr.skip(),  # image_preview
                    gr.skip(),  # result_table
                    gr.skip(),  # image_status
                    gr.skip(),  # extracted_data_state
                    gr.skip(),  # workflow_indicator
                    gr.skip(),  # image_counter
                    gr.skip(),  # deskewed_image_state
                    html,  # regression_html
                    summary_text,  # regression_result
                    get_status_summary(new_status),  # status_display
                    new_status,  # regression_status_state
                    new_paths,  # regression_paths_state
                    new_extracted,  # regression_extracted_state
                    new_issues,  # regression_issues_state
                )

            return (gr.skip(),) * 15

        regression_action.change(
            on_regression_action,
            inputs=[regression_action, regression_action_path, regression_paths_state, regression_extracted_state, regression_issues_state, regression_status_state, current_prompt_path, prompt_hash_state, prompt_editor, deskew_toggle, max_dim_number],
            outputs=[image_dropdown, image_preview, result_table, image_status, extracted_data_state, workflow_indicator, image_counter, deskewed_image_state, regression_html, regression_result, status_display, regression_status_state, regression_paths_state, regression_extracted_state, regression_issues_state],
        ).then(None, None, None, js="() => { setTimeout(window.fixTableStyles, 50); }")

        def init_session():
            first = get_first_pending_or_first_image()

            # Load prompt and compute hash
            prompt_path = PROMPTS_DIR / "01.txt"
            prompt_text = load_prompt(prompt_path) if prompt_path.exists() else ""
            initial_prompt_hash = get_prompt_hash(prompt_text)

            # Load persisted regression status based on current prompt
            initial_regression_status = load_all_regression_status(initial_prompt_hash)

            preview_max_dim = 2048

            if first:
                img_path, table, status, data, deskewed_path = load_image_and_data(str(first), preview_max_dim)
                step = 3 if data else 1
                preview_path = select_image_for_display(True, img_path, deskewed_path)
                return (
                    str(first), preview_path, table, status, data, "",
                    get_status_summary(initial_regression_status),
                    get_workflow_html(step), get_image_counter_html(str(first)),
                    initial_regression_status, initial_prompt_hash, deskewed_path,
                )
            return (
                None, None, [], "No images found", None, "",
                get_status_summary(initial_regression_status),
                get_workflow_html(1), get_image_counter_html(None),
                initial_regression_status, initial_prompt_hash, None,
            )

        demo.load(
            init_session,
            None,
            outputs=[image_dropdown, image_preview, result_table, image_status, extracted_data_state, extraction_status, status_display, workflow_indicator, image_counter, regression_status_state, prompt_hash_state, deskewed_image_state],
        ).then(None, None, None, js="() => { setTimeout(window.fixTableStyles, 100); }")

        # Keyboard shortcuts and direct image zoom
        demo.load(
            None,
            None,
            None,
            js="""
            () => {
                // Fix table column widths and text wrapping
                window.fixTableStyles = () => {
                    const table = document.querySelector('#data-table table');
                    if (!table) return;

                    table.style.tableLayout = 'fixed';

                    // Set column widths via colgroup
                    let colgroup = table.querySelector('colgroup');
                    if (!colgroup) {
                        colgroup = document.createElement('colgroup');
                        table.insertBefore(colgroup, table.firstChild);
                    }
                    colgroup.innerHTML = `
                        <col style="width: 24px;">
                        <col style="width: 40%;">
                        <col style="width: 70px;">
                        <col style="width: auto;">
                    `;

                    // Force text wrapping on all cells
                    table.querySelectorAll('td, th').forEach(cell => {
                        cell.style.whiteSpace = 'normal';
                        cell.style.wordBreak = 'break-word';
                        cell.style.overflow = 'visible';
                        cell.style.textOverflow = 'clip';
                        cell.style.padding = '3px 5px';
                        cell.style.verticalAlign = 'top';
                        cell.style.lineHeight = '1.3';
                    });
                };

                // Run on load and periodically for first few seconds
                setTimeout(window.fixTableStyles, 100);
                setTimeout(window.fixTableStyles, 500);
                setTimeout(window.fixTableStyles, 1000);

                // Regression table button handler
                window.regAction = (action, path) => {
                    // Gradio textboxes render as either input or textarea
                    const actionInput = document.querySelector('#regression-action input, #regression-action textarea');
                    const pathInput = document.querySelector('#regression-action-path input, #regression-action-path textarea');
                    console.log('regAction called:', action, path);
                    console.log('actionInput:', actionInput);
                    console.log('pathInput:', pathInput);
                    if (actionInput && pathInput) {
                        // Set path value first and trigger input event
                        pathInput.value = path;
                        pathInput.dispatchEvent(new Event('input', { bubbles: true }));
                        pathInput.dispatchEvent(new Event('change', { bubbles: true }));
                        // Small delay to ensure path is set first, then trigger action
                        setTimeout(() => {
                            actionInput.value = action + '_' + Date.now(); // Unique value to trigger change
                            actionInput.dispatchEvent(new Event('input', { bubbles: true }));
                            actionInput.dispatchEvent(new Event('change', { bubbles: true }));
                        }, 50);
                    } else {
                        console.error('Could not find regression action inputs');
                    }
                    // Scroll to top for view action
                    if (action === 'view') {
                        window.scrollTo({top: 0, behavior: 'smooth'});
                    }
                };

                // Direct image zoom state
                let zoomLevel = 1;
                const MIN_ZOOM = 1;
                const MAX_ZOOM = 5;
                const ZOOM_STEP = 0.15;
                let isDragging = false;
                let startX, startY, offsetX = 0, offsetY = 0;
                let currentImg = null;
                let zoomIndicatorTimeout = null;

                const showZoomIndicator = () => {
                    let indicator = document.getElementById('zoom-indicator');
                    if (!indicator) {
                        const container = document.getElementById('main-image');
                        if (container) {
                            indicator = document.createElement('div');
                            indicator.id = 'zoom-indicator';
                            container.appendChild(indicator);
                        }
                    }
                    if (indicator) {
                        indicator.textContent = zoomLevel === 1 ? '1×' : `${zoomLevel.toFixed(1)}×`;
                        indicator.classList.add('visible');
                        clearTimeout(zoomIndicatorTimeout);
                        zoomIndicatorTimeout = setTimeout(() => {
                            indicator.classList.remove('visible');
                        }, 1500);
                    }
                };

                const applyZoom = () => {
                    if (!currentImg) return;
                    const container = document.getElementById('main-image');
                    if (!container) return;

                    if (zoomLevel > 1) {
                        currentImg.classList.add('zoomed');
                        // Use translate then scale for proper positioning
                        currentImg.style.transform = `translate(${offsetX}px, ${offsetY}px) scale(${zoomLevel})`;
                        currentImg.style.cursor = isDragging ? 'grabbing' : 'move';
                    } else {
                        currentImg.classList.remove('zoomed');
                        currentImg.style.transform = '';
                        currentImg.style.cursor = 'zoom-in';
                        offsetX = 0;
                        offsetY = 0;
                    }
                    showZoomIndicator();
                };

                const resetZoom = () => {
                    zoomLevel = 1;
                    offsetX = 0;
                    offsetY = 0;
                    applyZoom();
                };

                const clampOffset = () => {
                    if (!currentImg) return;
                    const container = document.getElementById('main-image');
                    if (!container) return;

                    const containerRect = container.getBoundingClientRect();
                    const imgRect = currentImg.getBoundingClientRect();

                    // Calculate how much the image extends beyond container when zoomed
                    const scaledWidth = currentImg.naturalWidth * zoomLevel;
                    const scaledHeight = currentImg.naturalHeight * zoomLevel;

                    // Allow panning but keep image partially visible
                    const maxX = Math.max(0, (scaledWidth - containerRect.width) / 2 + 50);
                    const maxY = Math.max(0, (scaledHeight - containerRect.height) / 2 + 50);

                    offsetX = Math.max(-maxX, Math.min(maxX, offsetX));
                    offsetY = Math.max(-maxY, Math.min(maxY, offsetY));
                };

                const setupImageZoom = () => {
                    const img = document.querySelector('#main-image img');
                    if (!img || img.dataset.zoomSetup) return;

                    img.dataset.zoomSetup = 'true';
                    currentImg = img;

                    // Reset zoom when image changes
                    resetZoom();

                    // Mouse wheel zoom centered on mouse position
                    img.addEventListener('wheel', (e) => {
                        e.preventDefault();
                        e.stopPropagation();

                        const delta = e.deltaY > 0 ? -ZOOM_STEP : ZOOM_STEP;
                        const newZoom = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, zoomLevel + delta));

                        if (newZoom !== zoomLevel) {
                            // Get mouse position relative to container center
                            const container = document.getElementById('main-image');
                            const containerRect = container.getBoundingClientRect();
                            const mouseX = e.clientX - containerRect.left - containerRect.width / 2;
                            const mouseY = e.clientY - containerRect.top - containerRect.height / 2;

                            // Adjust offset to zoom toward mouse position
                            const zoomRatio = newZoom / zoomLevel;
                            offsetX = offsetX * zoomRatio - mouseX * (zoomRatio - 1);
                            offsetY = offsetY * zoomRatio - mouseY * (zoomRatio - 1);

                            zoomLevel = newZoom;
                            clampOffset();
                            applyZoom();
                        }
                    }, { passive: false });

                    // Double-click to reset
                    img.addEventListener('dblclick', (e) => {
                        e.preventDefault();
                        resetZoom();
                    });

                    // Drag to pan
                    img.addEventListener('mousedown', (e) => {
                        if (zoomLevel > 1) {
                            isDragging = true;
                            startX = e.clientX - offsetX;
                            startY = e.clientY - offsetY;
                            img.style.cursor = 'grabbing';
                            e.preventDefault();
                        }
                    });

                    img.addEventListener('mousemove', (e) => {
                        if (isDragging && zoomLevel > 1) {
                            offsetX = e.clientX - startX;
                            offsetY = e.clientY - startY;
                            clampOffset();
                            applyZoom();
                        }
                    });

                    img.addEventListener('mouseup', () => {
                        if (isDragging) {
                            isDragging = false;
                            if (currentImg) currentImg.style.cursor = 'move';
                        }
                    });

                    img.addEventListener('mouseleave', () => {
                        if (isDragging) {
                            isDragging = false;
                            if (currentImg) currentImg.style.cursor = 'move';
                        }
                    });
                };

                // Watch for image changes
                const imageContainer = document.getElementById('main-image');
                if (imageContainer) {
                    const observer = new MutationObserver(() => {
                        const newImg = imageContainer.querySelector('img');
                        if (newImg && newImg !== currentImg) {
                            if (newImg.dataset.zoomSetup) {
                                delete newImg.dataset.zoomSetup;
                            }
                            setupImageZoom();
                        }
                    });
                    observer.observe(imageContainer, { childList: true, subtree: true });

                    // Also watch for src changes
                    const srcObserver = new MutationObserver(() => {
                        resetZoom();
                    });
                    const img = imageContainer.querySelector('img');
                    if (img) {
                        srcObserver.observe(img, { attributes: true, attributeFilter: ['src'] });
                    }
                }
                setupImageZoom();

                // Style extraction status based on content
                const styleExtractionStatus = () => {
                    const statusInput = document.querySelector('#extraction-status input');
                    if (statusInput) {
                        const value = statusInput.value || '';
                        if (value.startsWith('✓')) {
                            statusInput.style.color = '#2E7D32';
                        } else if (value.startsWith('⚠')) {
                            statusInput.style.color = '#C62828';
                        } else {
                            statusInput.style.color = '';
                        }
                    }
                };

                const statusContainer = document.getElementById('extraction-status');
                if (statusContainer) {
                    const statusObserver = new MutationObserver(styleExtractionStatus);
                    statusObserver.observe(statusContainer, { childList: true, subtree: true, characterData: true, attributes: true });
                    styleExtractionStatus();
                }

                // Keyboard shortcuts
                const findBtn = (text) => {
                    const btns = document.querySelectorAll('button');
                    for (const btn of btns) {
                        if (btn.textContent.includes(text)) return btn;
                    }
                    return null;
                };

                document.addEventListener('keydown', (e) => {
                    const tag = e.target.tagName.toLowerCase();
                    const isTyping = tag === 'textarea' || (tag === 'input' && e.target.type === 'text');

                    // Escape to reset zoom
                    if (e.key === 'Escape' && zoomLevel > 1) {
                        resetZoom();
                        return;
                    }

                    if (e.ctrlKey && e.key === 'Enter') {
                        e.preventDefault();
                        findBtn('Extract')?.click();
                    }

                    if (e.ctrlKey && e.key === 'a' && !e.shiftKey) {
                        e.preventDefault();
                        findBtn('Approve')?.click();
                    }

                    if (e.ctrlKey && e.key === 's') {
                        e.preventDefault();
                        findBtn('Save Prompt')?.click();
                    }

                    if (!isTyping && !e.ctrlKey && !e.metaKey) {
                        if (e.key === 'ArrowLeft') {
                            e.preventDefault();
                            findBtn('Prev')?.click();
                        }
                        if (e.key === 'ArrowRight') {
                            e.preventDefault();
                            findBtn('Next →')?.click();
                        }
                        if (e.key === 'e' || e.key === 'E') {
                            e.preventDefault();
                            findBtn('Extract')?.click();
                        }
                        if (e.key === 'a' || e.key === 'A') {
                            e.preventDefault();
                            findBtn('Approve')?.click();
                        }
                        if (e.key === 's' || e.key === 'S') {
                            e.preventDefault();
                            findBtn('Skip to Pending')?.click();
                        }
                        if (e.key === '?') {
                            e.preventDefault();
                            const modal = document.getElementById('shortcut-modal');
                            if (modal) modal.style.display = 'flex';
                        }
                        // +/- for zoom
                        if (e.key === '+' || e.key === '=') {
                            e.preventDefault();
                            zoomLevel = Math.min(MAX_ZOOM, zoomLevel + ZOOM_STEP);
                            applyZoom();
                        }
                        if (e.key === '-' || e.key === '_') {
                            e.preventDefault();
                            zoomLevel = Math.max(MIN_ZOOM, zoomLevel - ZOOM_STEP);
                            applyZoom();
                        }
                        if (e.key === '0') {
                            e.preventDefault();
                            resetZoom();
                        }
                    }
                });

                // Close modal on click outside
                const modal = document.getElementById('shortcut-modal');
                if (modal) {
                    modal.addEventListener('click', (e) => {
                        if (e.target === modal) modal.style.display = 'none';
                    });
                }
            }
            """
        )

    return demo


if __name__ == "__main__":
    app = create_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
    )
