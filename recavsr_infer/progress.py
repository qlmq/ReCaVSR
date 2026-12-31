# Added in this fork (2026-12-22). Licensed under the Apache License, Version 2.0,
# like the rest of ReCaVSR (see LICENSE). Adapted from the RelayVSR fork's
# refvsr_inference/progress.py (Apache License 2.0).
"""Progress lines for a front end, "cancel" on stdin, and how a canceled run ends.

The same file in the RelayVSR, ReCaVSR, SwiftVR and SeedVR forks: change them together.
Only the standard library: the script imports this before PyTorch.
"""

import _thread
import json
import os
import sys
import threading
import traceback

PROGRESS_PREFIX = "@@progress "
# Exit status of a canceled run (Ctrl+C, or "cancel" on stdin with --progress-json).
CANCELED_EXIT_CODE = 130


def print_line(text, stream=None):
    """One write with the newline, so no other output lands inside the line."""
    stream = stream or sys.stdout
    stream.write(text + "\n")
    stream.flush()


def emit_progress(enabled, event, **fields):
    """Print one '@@progress {json}' line (with --progress-json)."""
    if enabled:
        line = json.dumps({"event": event, **fields}, ensure_ascii=False)
        print_line(PROGRESS_PREFIX + line)


def watch_cancel():
    """A "cancel" line on stdin stops the run like Ctrl+C.

    The KeyboardInterrupt is raised in the main thread once it is back in Python
    (after the frame or the import at hand), so the writer removes its temporary file.
    Anything started as a child process must not inherit this stdin: a child polling it
    for key presses can block on this thread's read.
    """
    if sys.stdin is None:
        return

    def watch():
        try:
            for line in sys.stdin:
                if line.strip() == "cancel":
                    _thread.interrupt_main()
                    return
        except (OSError, ValueError):
            pass

    threading.Thread(target=watch, name="cancel-watch", daemon=True).start()


def run(main, args, progress_json):
    """``main(args)``; with ``progress_json``, a "cancel" line on stdin stops it.

    The watch starts before ``main`` imports PyTorch and the models (about 6 s), so a
    cancel right after the start takes effect at once. A canceled run ends with
    CANCELED_EXIT_CODE, its temporary file already removed, without the interpreter's
    cleanup: that would wait for an encoder still at work (SVT-AV1 takes 12 s to stop
    at 4K) and for the page-locked memory to be freed.

    An error ends it with exit status 1 after the traceback. When the error's message has
    more than one line (PyTorch's out of CUDA memory with expandable segments adds the
    driver's log, an encoder its own), a last line "<error's name>: <its first line>"
    says what stopped it, for a front end that shows the last line of stderr.
    """
    try:
        if progress_json:
            watch_cancel()
        main(args)
    except KeyboardInterrupt:
        print_line("\nCanceled", sys.stderr)
        sys.stdout.flush()
        os._exit(CANCELED_EXIT_CODE)
    except Exception as error:
        sys.stdout.flush()
        traceback.print_exc()
        lines = [line.strip() for line in str(error).splitlines() if line.strip()]
        if len(lines) > 1:
            print_line(f"{type(error).__name__}: {lines[0]}", sys.stderr)
        sys.stderr.flush()
        raise SystemExit(1) from None
