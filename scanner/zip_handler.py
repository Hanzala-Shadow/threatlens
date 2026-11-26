import re
import stat
import zipfile
from pathlib import PurePosixPath
from scanner.file_validator import ScanError


def extract_archive(source, destination, *, max_bytes=200 * 1024**2, max_entries=5000, apk=False):
    try:
        with zipfile.ZipFile(source) as archive:
            entries = archive.infolist()
            if len(entries) > max_entries:
                raise ScanError("LIMIT_EXCEEDED", "Archive has too many entries.", 413)
            targets = set()
            plan = []
            for entry in entries:
                name = entry.orig_filename
                parts = name.rstrip("/").split("/")
                mode = entry.external_attr >> 16
                if (not name or "\\" in name or any(ord(c) < 32 for c in name)
                    or name.startswith("/") or re.match(r"^[A-Za-z]:", name)
                    or any(p in ("", ".", "..") or ":" in p for p in parts)
                    or entry.flag_bits & 1
                    or stat.S_IFMT(mode) not in (0, stat.S_IFREG, stat.S_IFDIR)):
                    raise ScanError("INVALID_INPUT", "Archive contains an unsafe entry.", 422)
                target = PurePosixPath(*parts)
                key = str(target).casefold()
                if key in targets:
                    raise ScanError("INVALID_INPUT", "Archive contains duplicate paths.", 422)
                targets.add(key)
                plan.append((entry, target))
            if apk and "AndroidManifest.xml" not in {str(p) for _, p in plan}:
                raise ScanError("INVALID_INPUT", "APK manifest is missing.", 422)
            total = 0
            for entry, relative in plan:
                target = destination.joinpath(*relative.parts)
                if entry.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(entry) as incoming, target.open("xb") as output:
                    while chunk := incoming.read(64 * 1024):
                        total += len(chunk)
                        if total > max_bytes:
                            raise ScanError("LIMIT_EXCEEDED", "Archive exceeds the extraction limit.", 413)
                        output.write(chunk)
    except ScanError:
        raise
    except (OSError, ValueError, RuntimeError, NotImplementedError, zipfile.BadZipFile, EOFError):
        raise ScanError("INVALID_INPUT", "Archive is invalid or unsupported.", 422) from None
