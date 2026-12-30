"""Console commands and response formatting. See THIRD_PARTY_NOTICES.md."""
from pathlib import Path
import tempfile
import webbrowser

from chat_console import KeyReader, col_default, col_error, col_info, print_error, print_info
from chat_python import (
    bubblewrap_help, extract_longest_codeblock, find_bubblewrap,
    find_wayland_display, find_wayland_matplotlib_backend, run_python_sandboxed,
)
from chat_util import get_sample_sources, sample_question

from .svg import extract_svg


def get_last_assistant_response(context: list[tuple[str, str | None]], fallback: str) -> str:
    for _, assistant_response in reversed(context):
        if assistant_response:
            return assistant_response
    return fallback


def write_svg_to_temp(svg: str) -> Path:
    path = Path(tempfile.gettempdir()) / "extracted_svg.svg"
    path.write_text(svg, encoding = "utf-8")
    return path


def edit_bans(read_input_fn, args, banned_strings):
    lines = []
    for value in banned_strings:
        lines.append(f'"{value}"')
    initial = "\n".join(lines)
    response = read_input_fn(args, "Banned strings", True, initial)
    updated = []
    for line in response.splitlines():
        value = line.strip()
        if len(value) > 2 and value.startswith('"') and value.endswith('"'):
            updated.append(value[1:-1])
    return updated


def show_commands():
    print_info("\n".join([
        "/b <source>        Random benchmark question",
        "/ban               Edit banned strings list",
        "/cat               Run Catbench 1.0",
        "/cc                Copy last code block to clipboard",
        "/cc <n>            Copy nth-last code block to clipboard",
        "/clear             Clear context",
        "/e                 Edit and resume last model response",
        "/gm                Generator metrics",
        "/load              Load stored session from ~/chat_py_session.json",
        "/load <filename>   Load stored session from file",
        "/mli               Toggle multiline input",

        "/nihs <num>        Insert an approximately <num> token long needle-in-haystack prompt",
        "/ppt               Print page table",
        "/probs             Set number of probs recorded (0 to disable), adds overhead",
        "/python            Extract and run the longest code block in a bwrap sandbox",
        "/r                 Rewind and repeat last prompt",
        "/save              Save current session to ~/chat_py_session.json",
        "/save <filename>   Save current session to file",
        "/save_ids          Save last input IDs to last_ids.safetensors",
        "/sp                Edit system prompt",
        "/svg               Extract SVG from last response and open in browser",
        "/t                 Tokenize context",
        "/think             Toggle reasoning mode",
        "/tps               Toggle tokens/second output",
        "/vra               VRAM accounting per device, with deltas since the previous /vra",
        "/x                 Exit",
    ]))


def run_response_code(context, response):
    bwrap = find_bubblewrap()
    if not bwrap:
        print_error(bubblewrap_help())
        return

    last_reply = get_last_assistant_response(context, response)
    snippet = extract_longest_codeblock(last_reply)
    if not snippet:
        print_error("No code block found in last response")
        return

    lines = snippet.splitlines()
    numbered = []
    for i, line in enumerate(lines[:10], 1):
        numbered.append(f"{i:>3} | {line}")
    preview = "\n".join(numbered)
    if len(lines) > 10:
        preview += f"\n    | ... ({len(lines) - 10} more lines)"
    wayland = find_wayland_display()
    backend = find_wayland_matplotlib_backend() if wayland else None
    if wayland and backend.name != "Agg":
        display_access = (
            f" - Wayland display access is enabled using matplotlib's {backend.name} backend; "
            "X11 remains unavailable.\n"
        )
    elif wayland:
        display_access = (
            " - Wayland display access is enabled, but no Wayland-native matplotlib backend "
            "was found; matplotlib will remain headless.\n"
        )
    else:
        display_access = " - No Wayland display is available; graphical libraries will run headless.\n"
    warning = (
        f"\n{col_error} WARNING! MODEL-GENERATED PYTHON IS ABOUT TO BE EXECUTED:{col_default}\n"
        f"{preview}\n\n"
        f" - The code will run in a Bubblewrap sandbox with no network, "
        f"read-only access to the current Python environment, and a "
        f"temporary writable directory.\n{display_access}\n"
        f"Press Enter to execute or Esc to cancel"
    )
    print(warning, end = "", flush = True)
    try:
        with KeyReader() as keyreader:
            keypress = keyreader.getkey(timeout = None)
    except KeyboardInterrupt:
        keypress = "\x1b"
    print()

    if keypress not in ("\n", "\r"):
        print_info("Python execution canceled")
        return

    print_info("Running Python snippet in Bubblewrap sandbox\n")
    returncode, error = run_python_sandboxed(snippet)
    if error:
        print_error(error)
    elif returncode:
        print_error(f"Python exited with status {returncode}")
    else:
        print_info("Python exited successfully")


def open_response_svg(context, response):
    last_reply = get_last_assistant_response(context, response)
    svg = extract_svg(last_reply)
    if not svg and "<svg" in last_reply.lower():
        print_error("Found an SVG start but no complete drawing. Use /e to inspect the response.")
    elif not svg:
        print_error(f"No SVG block found in last response")
    else:
        path = write_svg_to_temp(svg)
        print_info(f"Writing SVG to: {path}")
        webbrowser.open(path.as_uri())


def sample_prompt(args, command, read_input_fn):
    source = command[1] if len(command) > 1 else None
    sources = get_sample_sources()
    if source and source.isnumeric():
        i = int(source)
        source = list(sources)[i - 1] if 1 <= i <= len(sources) else None
    if source not in sources:
        labels = []
        for i, name in enumerate(sources, 1):
            labels.append(f"{i}. {name}")
        print_info("Available sample sources:\n\n" + "\n".join(labels))
        return None
    question = sample_question(source)
    print_info(f"Question from {source}. Press Alt-Enter to submit or Ctrl-C to abort.")
    try:
        return read_input_fn(args, "Prompt", True, question)
    except KeyboardInterrupt:
        print_info("Aborted")
        return None


def print_throughput(result):
    prompt_tokens = result["prompt_tokens"]
    cached_tokens = result["cached_tokens"]
    new_ctx_tokens = prompt_tokens - cached_tokens
    prompt_tps = new_ctx_tokens / result["time_prefill"] if result["time_prefill"] else 0.0
    new_tokens = result["new_tokens"]
    tps = new_tokens / result["time_generate"] if result["time_generate"] else 0.0
    report = f"\nContext: {col_info}{new_ctx_tokens:,}{col_default} new tokens at {col_info}{prompt_tps:.2f}{col_default} t/s"
    report += f" - {col_info}{cached_tokens:,}{col_default} tokens cached"
    report += f" - Generate: {col_info}{new_tokens:,}{col_default} tokens at {col_info}{tps:.2f}{col_default} t/s"
    if "accepted_draft_tokens" in result:
        accepted = result["accepted_draft_tokens"]
        rejected = result["rejected_draft_tokens"]
        drafted = accepted + rejected
        report += f" - Draft: {col_info}{accepted:,}{col_default} / {col_info}{drafted:,}{col_default} accepted"
        if drafted > 0:
            report += f" ({col_info}{accepted/drafted*100.0:.2f}{col_default}%)"
    print(report)


def save_response(args, response):
    content = response
    if content and args.save_svg:
        content = extract_svg(content)
        if content:
            print_info(f"Found SVG: {len(content)} characters")
        else:
            print_error("No SVG block found")
    if content:
        print_info(f"Writing response to: {args.save}")
        with open(args.save, "w") as f:
            f.write(content)
    else:
        print_info("Nothing to write")
