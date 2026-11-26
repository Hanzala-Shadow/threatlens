"""Keep the dedicated static-analysis backend bounded and reap timed-out tools."""
import psutil


def kill_tools():
    children = psutil.Process().children(recursive=True)
    for child in children:
        try:
            child.suspend()
        except psutil.NoSuchProcess:
            pass
    for child in reversed(children):
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass


def worker_abort(worker):
    kill_tools()


def worker_exit(server, worker):
    kill_tools()
