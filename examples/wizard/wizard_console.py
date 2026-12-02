"""Keep wizard logs readable when Windows redirects stdout to a pipe."""

import sys


def configure_console():
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and not stream.isatty() and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
