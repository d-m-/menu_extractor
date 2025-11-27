# Menu Extractor - Agent Instructions

## Project Overview

This is a CLI/GUI tool for extracting structured menu data from restaurant photos using OpenAI's vision API. The core workflow is: extract → review → approve/refine prompt → regression test.

## Architecture

```
menu_extractor_core.py   # Shared business logic (API calls, file I/O, data structures)
menu_extractor_cli.py    # Command-line interface using Rich
menu_extractor_gui.py    # Web interface using Gradio
```

## Key Files

- `prompts/01.txt` - Main extraction prompt (edit to improve accuracy)
- `images/` - Menu photos in subdirectories (one per restaurant)
- `answers/` - Saved test cases as JSON
- `prompt_backups/` - Timestamped prompt versions

## Code Conventions

- Use `Path` from pathlib for all file operations
- Core module functions return tuples for error handling: `(data, error_message)`
- API errors use the custom `APIRetryError` exception with `retryable` flag
- GUI and CLI import shared logic from core module

## Common Tasks

### Adding a new model option
Edit the `model` parameter default in `call_openai()` and update CLI argparse / GUI dropdown.

### Modifying the output JSON schema
Update `parse_json_response()` in core and `format_table_data()` in both CLI and GUI.

### Adding new prompt files
Just add `.txt` files to `prompts/`. They'll appear in the GUI dropdown automatically.

### Changing retry behavior
Modify `call_openai()` parameters: `max_retries`, `retry_delay`. The function uses exponential backoff.

## Testing Changes

```bash
# Quick smoke test
python menu_extractor_cli.py --list

# Test extraction on one image
python menu_extractor_cli.py --image images/<subdir>/<file>.jpg

# Run regression against saved test cases
python menu_extractor_cli.py --regression
```

## Dependencies

- `openai` - API client
- `rich` - CLI formatting
- `gradio` - Web GUI
- `python-dotenv` - Environment variables

## Environment

Requires `OPENAI_API_KEY` in `.env` file or environment.
