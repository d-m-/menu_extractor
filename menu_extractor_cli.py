#!/usr/bin/env python3
"""
CLI interface for menu data extraction.
"""

import argparse
import subprocess
import platform
import sys
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.table import Table
from rich.prompt import Prompt, Confirm

from menu_extractor_core import (
    PROMPTS_DIR,
    get_image_files,
    get_prompt_files,
    load_prompt,
    call_openai,
    parse_json_response,
    validate_menu_items,
    compare_menu_items,
    get_test_case_path,
    save_test_case,
    backup_prompt,
    load_all_test_cases,
    APIRetryError,
)

console = Console()


def display_results(data: list[dict]) -> None:
    """Display extracted menu data as a table."""
    table = Table(title="Extracted Menu Items")
    table.add_column("#", style="dim")
    table.add_column("Name", style="cyan")
    table.add_column("Price", style="green", justify="right")
    table.add_column("Notes", style="yellow")

    for i, item in enumerate(data, 1):
        name = str(item.get("name", ""))
        price = item.get("price", "")
        notes = str(item.get("notes", ""))

        if isinstance(price, (int, float)):
            price = f"{price:.2f}"

        if len(notes) > 50:
            notes = notes[:47] + "..."

        table.add_row(str(i), name, str(price), notes)

    console.print(table)
    console.print(f"\n[dim]Total items: {len(data)}[/dim]")


def open_image(image_path: Path) -> None:
    """Open image in the default system viewer."""
    system = platform.system()
    devnull = subprocess.DEVNULL
    try:
        if system == "Darwin":
            subprocess.Popen(["open", str(image_path)], stderr=devnull, stdout=devnull)
        elif system == "Linux":
            subprocess.Popen(["xdg-open", str(image_path)], stderr=devnull, stdout=devnull)
        elif system == "Windows":
            subprocess.Popen(["start", "", str(image_path)], shell=True)
    except Exception as e:
        console.print(f"[dim]Could not open image: {e}[/dim]")


def run_regression_tests(
    prompt_file: Path,
    model: str = "gpt-5.1",
    timeout: float | None = None,
    max_dimension: int | None = None,
    log_fn: "callable | None" = None,
) -> tuple[int, int, list[Path]]:
    """Run the prompt against all existing test cases."""
    test_cases = load_all_test_cases()

    if not test_cases:
        console.print("[yellow]No existing test cases found.[/yellow]")
        return 0, 0, []

    prompt = load_prompt(prompt_file)
    passed = 0
    failed = 0
    failed_images = []

    console.print(f"\n[bold]Running regression tests against {len(test_cases)} test cases...[/bold]\n")

    for image_path, expected_data in test_cases:
        console.print(f"Testing: [cyan]{image_path.parent.name}/{image_path.name}[/cyan]... ", end="")

        try:
            response = call_openai(
                prompt,
                image_path,
                model,
                timeout=timeout,
                max_dimension=max_dimension,
            )
            result, error = parse_json_response(response)

            if result is None:
                console.print(f"[red]FAIL (parse error)[/red]")
                failed += 1
                failed_images.append(image_path)
                continue

            match, errors, _warnings = compare_menu_items(expected_data, result)
            # Ignore warnings (notes differences) - only name/price matter
            if match:
                console.print("[green]PASS[/green]")
                passed += 1
            else:
                detail = errors[0] if errors else "Data mismatch"
                console.print(f"[red]FAIL[/red] ({detail})")
                # Show a couple more differences for quick debugging
                for extra in errors[1:3]:
                    console.print(f"   [dim]- {extra}[/dim]")
                failed += 1
                failed_images.append(image_path)
                if log_fn:
                    log_fn(f"REGRESSION_FAIL {image_path}: {detail}")

        except Exception as e:
            console.print(f"[red]ERROR: {e}[/red]")
            failed += 1
            failed_images.append(image_path)
            if log_fn:
                log_fn(f"REGRESSION_ERROR {image_path}: {e}")

    return passed, failed, failed_images


def interactive_review(
    image_path: Path,
    prompt_file: Path,
    model: str = "gpt-5.1",
    timeout: float | None = None,
    max_dimension: int | None = None,
    log_fn: "callable | None" = None,
) -> bool | None:
    """
    Interactive review loop for a single image.
    Returns True if saved, False if quit, None if skipped.
    """
    prompt = load_prompt(prompt_file)
    open_image(image_path)

    def on_retry(attempt, max_retries, error, wait_time):
        console.print(f"[yellow]Retry {attempt}/{max_retries}: {error}[/yellow]")
        console.print(f"[dim]Waiting {wait_time:.1f}s...[/dim]")
        if log_fn:
            log_fn(f"RETRY {image_path} {error} wait={wait_time:.1f}s")

    while True:
        console.print(f"\n[bold]Processing:[/bold] {image_path}")
        console.print(f"[dim]Using prompt: {prompt_file}[/dim]\n")

        with console.status("Calling OpenAI API..."):
            try:
                response = call_openai(
                    prompt,
                    image_path,
                    model,
                    timeout=timeout,
                    max_dimension=max_dimension,
                    on_retry=on_retry,
                )
            except APIRetryError as e:
                console.print(f"[red]API Error: {e}[/red]")
                if log_fn:
                    log_fn(f"API_RETRY_ERROR {image_path}: {e}")
                if e.retryable:
                    choice = Prompt.ask(
                        "What would you like to do?",
                        choices=["r", "s", "q"],
                        default="r"
                    )
                    if choice == "r":
                        continue  # Retry
                    elif choice == "s":
                        console.print("[yellow]Skipping this image.[/yellow]")
                        return None  # Skip
                    else:
                        return False  # Quit
                else:
                    console.print("[red]Non-retryable error. Skipping.[/red]")
                    return None
            except Exception as e:
                console.print(f"[red]Unexpected error: {e}[/red]")
                if log_fn:
                    log_fn(f"UNEXPECTED {image_path}: {e}")
                choice = Prompt.ask(
                    "What would you like to do?",
                    choices=["r", "s", "q"],
                    default="s"
                )
                if choice == "r":
                    continue
                elif choice == "s":
                    return None
                else:
                    return False

        data, error = parse_json_response(response)

        if data is None:
            console.print(f"[red]{error}[/red]")
            if log_fn:
                log_fn(f"PARSE_ERROR {image_path}: {error}")
            if not Confirm.ask("Failed to parse response. Retry?"):
                return False
            continue

        validated, validation_errors = validate_menu_items(data)
        if validation_errors:
            console.print("[red]Validation errors:[/red]")
            for err in validation_errors:
                console.print(f" - {err}")
            if log_fn:
                log_fn(f"VALIDATION_ERROR {image_path}: {'; '.join(validation_errors)}")
            if not Confirm.ask("Validation failed. Retry?"):
                return False
            continue

        assert validated is not None
        display_results(validated)

        choice = Prompt.ask(
            "\nIs this correct?",
            choices=["y", "n", "s", "q"],
            default="y"
        )

        if choice == "y":
            saved_path = save_test_case(image_path, validated, prompt_file)
            console.print(f"[green]Saved test case to: {saved_path}[/green]")
            return True

        elif choice == "q":
            return False

        elif choice == "s":
            console.print("[yellow]Skipping this image.[/yellow]")
            return None  # Skip, not quit

        else:  # choice == "n"
            backup_path = backup_prompt(prompt_file)
            console.print(f"[dim]Backup saved to: {backup_path}[/dim]")
            console.print(f"\n[bold]Please edit the prompt file:[/bold] {prompt_file}")
            console.print("[dim]Add rules to improve extraction accuracy.[/dim]")
            Prompt.ask("Press Enter when ready to retry")
            prompt = load_prompt(prompt_file)


def main():
    parser = argparse.ArgumentParser(description="Extract menu data from images using OpenAI vision")
    parser.add_argument("--prompt", "-p", type=Path, default=PROMPTS_DIR / "01.txt",
                        help="Path to prompt file")
    parser.add_argument("--image", "-i", type=Path, help="Process a specific image")
    parser.add_argument("--model", "-m", default="gpt-5.1", help="OpenAI model to use")
    parser.add_argument("--regression", "-r", action="store_true",
                        help="Run regression tests against all saved test cases")
    parser.add_argument("--list", "-l", action="store_true", help="List available images")
    parser.add_argument("--timeout", type=float, default=30.0, help="Request timeout in seconds (0 disables)")
    parser.add_argument("--max-dimension", type=int, default=1600,
                        help="Max image dimension before downscaling (0 disables)")
    parser.add_argument("--log-file", type=Path, help="Optional log file for structured events")
    parser.add_argument("--log-format", choices=["text", "json"], default="text", help="Log format when using --log-file")

    args = parser.parse_args()

    timeout = None if args.timeout is not None and args.timeout <= 0 else args.timeout
    max_dim = None if args.max_dimension is not None and args.max_dimension <= 0 else args.max_dimension

    def log_fn(message: str):
        if not args.log_file:
            return
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().isoformat()
        if args.log_format == "json":
            import json
            payload = {"ts": timestamp, "msg": message}
            with open(args.log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(payload) + "\n")
        else:
            with open(args.log_file, "a", encoding="utf-8") as f:
                f.write(f"{timestamp} {message}\n")

    if args.list:
        images = get_image_files()
        completed = sum(1 for img in images if get_test_case_path(img).exists())
        console.print(f"\n[bold]Found {len(images)} images ({completed} with test cases):[/bold]\n")
        for img in images:
            test_case = get_test_case_path(img)
            status = "[green]✓[/green]" if test_case.exists() else "[dim]○[/dim]"
            console.print(f"  {status} {img.parent.name}/{img.name}")
        return

    if not args.prompt.exists():
        console.print(f"[red]Prompt file not found: {args.prompt}[/red]")
        available = get_prompt_files()
        if available:
            console.print("Available prompts:")
            for p in available:
                console.print(f" - {p}")
        sys.exit(1)

    if args.regression:
        passed, failed, failed_images = run_regression_tests(
            args.prompt,
            args.model,
            timeout=timeout,
            max_dimension=max_dim,
            log_fn=log_fn,
        )
        console.print(f"\n[bold]Results:[/bold] {passed} passed, {failed} failed")
        if failed_images:
            console.print("\n[red]Failed images:[/red]")
            for img in failed_images:
                console.print(f"  - {img.parent.name}/{img.name}")
        return

    if args.image:
        if not args.image.exists():
            console.print(f"[red]Image not found: {args.image}[/red]")
            sys.exit(1)

        success = interactive_review(
            args.image,
            args.prompt,
            args.model,
            timeout=timeout,
            max_dimension=max_dim,
            log_fn=log_fn,
        )

        if success and Confirm.ask("\nRun regression tests with updated prompt?"):
            run_regression_tests(
                args.prompt,
                args.model,
                timeout=timeout,
                max_dimension=max_dim,
                log_fn=log_fn,
            )
    else:
        images = get_image_files()
        pending = [img for img in images if not get_test_case_path(img).exists()]

        if not pending:
            console.print("[green]All images have test cases![/green]")
            if Confirm.ask("Run regression tests?"):
                run_regression_tests(
                    args.prompt,
                    args.model,
                    timeout=timeout,
                    max_dimension=max_dim,
                    log_fn=log_fn,
                )
            return

        console.print(f"\n[bold]Found {len(pending)} images without test cases[/bold]\n")

        for i, image_path in enumerate(pending, 1):
            console.print(f"\n[bold]Image {i}/{len(pending)}[/bold]")
            result = interactive_review(
                image_path,
                args.prompt,
                args.model,
                timeout=timeout,
                max_dimension=max_dim,
                log_fn=log_fn,
            )

            if result is False:  # User chose to quit
                break

            if result is True and i < len(pending):  # Saved, ask to continue
                if not Confirm.ask("Continue to next image?"):
                    break
            # result is None means skipped, auto-continue to next

        test_cases = load_all_test_cases()
        if len(test_cases) > 1 and Confirm.ask("\nRun regression tests with current prompt?"):
            run_regression_tests(
                args.prompt,
                args.model,
                timeout=timeout,
                max_dimension=max_dim,
                log_fn=log_fn,
            )


if __name__ == "__main__":
    main()
