"""Constrain detached image payloads before a reader or cache opens them."""

from pathlib import Path, PureWindowsPath
from typing import Optional

_HEADER_LIMIT = 1024 * 1024


def payload(header: Path) -> Optional[Path]:
    """Resolve one relative payload below its header directory.

    Local images, detached single files and ordinary subdirectories are
    supported. Reject file lists, format specifiers, devices and symlink
    escapes before passing the original header to a third-party decoder.
    """
    ext = header.suffix.lower()
    if ext not in (".mhd", ".mha", ".nhdr", ".nrrd"):
        return None
    meta = ext in (".mhd", ".mha")
    delimiter = b"=" if meta else b":"
    seen = False
    target = None
    with header.open("rb") as stream:
        while True:
            line = stream.readline(_HEADER_LIMIT + 1)
            if stream.tell() > _HEADER_LIMIT:
                raise ValueError("Image header exceeds the metadata limit.")
            if not line or (not meta and not line.strip()):
                break
            if line.lstrip().startswith(b"#"):
                continue
            field, sep, value = line.partition(delimiter)
            key = b"".join(field.lower().split())
            if not sep or key != (b"elementdatafile" if meta else b"datafile"):
                continue
            if seen:
                raise ValueError("Duplicate detached image payload declaration.")
            seen = True
            name = value.strip().decode("utf-8")
            if meta and name.upper() == "LOCAL":
                return None
            win = PureWindowsPath(name)
            if (
                not name
                or name.upper().startswith("LIST")
                or "%" in name
                or ":" in name
                or "\x00" in name
                or "\\" in name
                or win.anchor
                or any(
                    part in ("", "..") or part.rstrip(" .") != part
                    for part in name.split("/")
                    if part != "."
                )
            ):
                raise ValueError("Detached image data must be one relative file under the header.")
            root = header.parent.resolve()
            target = (root / name).resolve()
            if (
                not target.is_relative_to(root)
                or target == header.resolve()
                or not target.is_file()
            ):
                raise ValueError(
                    "Detached image payload must be a file inside its header directory."
                )
    if meta and not seen:
        raise ValueError("Missing MetaImage ElementDataFile header.")
    return target
