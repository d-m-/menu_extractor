# Menu Extractor

Extract structured data from restaurant menu photos using OpenAI's vision models.

This tool helps you build a dataset of menu items by iteratively refining prompts until the extraction is accurate, then saving correct results as test cases for regression testing.

## Setup

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Configure API key
cp .env.example .env
# Edit .env and add your OpenAI API key
```

## Directory Structure

```
images/           # Menu photos organized in subdirectories
  ChIJ.../        # Each subdirectory contains images from one restaurant
    photo1.jpg
    photo2.jpg
prompts/          # Prompt templates
  01.txt          # Main extraction prompt
answers/          # Saved test cases (auto-created)
prompt_backups/   # Timestamped prompt backups (auto-created)
```

## Usage

### CLI

```bash
# List all images and their status
python menu_extractor_cli.py --list

# Process all pending images interactively
python menu_extractor_cli.py

# Process a specific image
python menu_extractor_cli.py --image images/ChIJ.../photo.jpg

# Run regression tests
python menu_extractor_cli.py --regression

# Use a different prompt or model
python menu_extractor_cli.py --prompt prompts/02.txt --model gpt-4o
```

**Interactive mode controls:**
- `y` - Approve result and save as test case
- `n` - Reject result, backup prompt for editing
- `s` - Skip this image
- `q` - Quit

**On API errors:**
- `r` - Retry the request
- `s` - Skip to next image
- `q` - Quit

### GUI (Browser)

```bash
python menu_extractor_gui.py
# Opens at http://localhost:7860
```

The GUI provides a single-page interface with:
- Image selector with completion status
- Live image preview
- Results table
- In-browser prompt editing
- Approve/Reject buttons

## Workflow

1. **Initial extraction**: Run the tool on an image
2. **Review**: Check if the extracted data matches the menu photo
3. **Approve or refine**:
   - If correct: approve to save as test case
   - If wrong: reject, edit the prompt to add rules, retry
4. **Regression test**: After improving the prompt, test against all saved cases

## Output Format

Each test case is saved as JSON:

```json
[
  {"name": "Pizza Margherita", "price": 12.90, "notes": "tomato, mozzarella, basil"},
  {"name": "Pasta Carbonara", "price": 14.50, "notes": "egg, pecorino, guanciale"}
]
```

Metadata tracking which prompts worked is stored in `.meta.json` files.

## API Error Handling

The tool automatically retries on:
- Rate limits (with exponential backoff)
- Timeouts
- Connection errors
- Server errors (5xx)

Non-retryable errors (4xx client errors) skip to the next image.
