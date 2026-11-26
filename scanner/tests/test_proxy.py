import asyncio

from scanner import proxy


def test_relay_uses_only_its_fixed_upstream(monkeypatch):
    async def run():
        payload = b"controlled relay request"
        response = b"controlled relay response"

        async def backend(reader, writer):
            assert await reader.readexactly(len(payload)) == payload
            writer.write(response)
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        upstream = await asyncio.start_server(backend, "127.0.0.1", 0)
        upstream_port = upstream.sockets[0].getsockname()[1]
        original = asyncio.open_connection

        async def connect(host, port):
            assert (host, port) == ("scanner", 8012)
            return await original("127.0.0.1", upstream_port)

        monkeypatch.setattr(proxy.asyncio, "open_connection", connect)
        front = await asyncio.start_server(proxy.relay, "127.0.0.1", 0)
        try:
            reader, writer = await original("127.0.0.1", front.sockets[0].getsockname()[1])
            writer.write(payload)
            await writer.drain()
            assert await asyncio.wait_for(reader.read(), 2) == response
            writer.close()
            await writer.wait_closed()
        finally:
            front.close()
            upstream.close()
            await front.wait_closed()
            await upstream.wait_closed()

    asyncio.run(run())


def test_full_relay_does_not_queue_clients(monkeypatch):
    async def run():
        slots = asyncio.Semaphore(1)
        await slots.acquire()
        monkeypatch.setattr(proxy, "slots", slots)
        front = await asyncio.start_server(proxy.relay, "127.0.0.1", 0)
        try:
            reader, writer = await asyncio.open_connection("127.0.0.1", front.sockets[0].getsockname()[1])
            assert await asyncio.wait_for(reader.read(), 2) == b""
            writer.close()
            await writer.wait_closed()
        finally:
            slots.release()
            front.close()
            await front.wait_closed()

    asyncio.run(run())
