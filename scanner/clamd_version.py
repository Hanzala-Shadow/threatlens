"""Read the running engine's version over its private local socket."""
import socket
import sys


def version(path):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(3)
        client.connect(path)
        client.sendall(b"zVERSION\0")
        response = bytearray()
        while not response.endswith(b"\0"):
            chunk = client.recv(1025 - len(response))
            if not chunk:
                raise ValueError("Incomplete daemon version")
            response.extend(chunk)
            if len(response) > 1024:
                raise ValueError("Daemon version limit")
    return response[:-1].decode("utf-8").strip()


if __name__ == "__main__":
    print(version(sys.argv[1]))
