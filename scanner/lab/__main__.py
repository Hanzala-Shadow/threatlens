import argparse
from pathlib import Path
import uvicorn
from scanner.lab.server import create_app, jobs_from_env


def main():
    parser = argparse.ArgumentParser(description="Run the local ThreatLens scanner testing page")
    parser.add_argument("--port", type=int, default=8014)
    parser.add_argument("--env-file", type=Path, default=Path("artifacts/docker/stack.env"))
    parser.add_argument("--jobs-root", type=Path)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535 or args.port == 8012:
        parser.error("Choose a separate local port between 1024 and 65535 (default 8014).")
    try:
        jobs = args.jobs_root or jobs_from_env(args.env_file)
        app = create_app(jobs, port=args.port)
    except (OSError, ValueError):
        parser.error("Configure the existing JOBS_DIRECTORY in the private stack env file, or pass --jobs-root.")
    print(f"ThreatLens testing page: http://127.0.0.1:{args.port}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False, log_level="warning")


if __name__ == "__main__":
    main()
