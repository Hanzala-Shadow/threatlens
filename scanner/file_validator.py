import hashlib
import os
import stat
from pathlib import Path

LIMITS = {"apk": 100 * 1024**2, "repo_zip": 50 * 1024**2, "file": 25 * 1024**2}


class ScanError(Exception):
    def __init__(self, code, message, http=200):
        super().__init__(message)
        self.code = code
        self.message = message
        self.http = http


def copy_artifact(root, request, destination):
    descriptors = []
    try:
        directory = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        fd = os.open("/", directory)
        descriptors.append(fd)
        for part in Path(root).absolute().parts[1:] + (request.job_id,):
            fd = os.open(part, directory, dir_fd=fd)
            descriptors.append(fd)
        source = os.open(request.input.artifact_id, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
        descriptors.append(source)
        before = os.fstat(source)
        if not stat.S_ISREG(before.st_mode):
            raise ScanError("INVALID_INPUT", "Artifact must be a regular file.", 422)
        limit = LIMITS[request.input.kind]
        if before.st_size > limit:
            raise ScanError("LIMIT_EXCEEDED", "Artifact exceeds the byte limit.", 413)
        digest = hashlib.sha256()
        total = 0
        with destination.open("xb") as output:
            while chunk := os.read(source, 64 * 1024):
                total += len(chunk)
                if total > limit:
                    raise ScanError("LIMIT_EXCEEDED", "Artifact exceeds the byte limit.", 413)
                digest.update(chunk)
                output.write(chunk)
        after = os.fstat(source)
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise ScanError("INVALID_INPUT", "Artifact changed during processing.", 422)
        return digest.hexdigest()
    except OSError:
        raise ScanError("ARTIFACT_NOT_FOUND", "Artifact is unavailable.") from None
    finally:
        for fd in reversed(descriptors):
            os.close(fd)
