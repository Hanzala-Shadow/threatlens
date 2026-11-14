"""Verify the frozen definitions before starting the offline antivirus daemon."""
import os

from scanner.deployment import verify_clam_snapshot


if __name__ == "__main__":
    os.umask(0o077)
    verify_clam_snapshot()
    os.execv("/usr/local/sbin/clamd", ["/usr/local/sbin/clamd", "--foreground",
        "--config-file=/app/scanner/rules/clamd.conf"])
