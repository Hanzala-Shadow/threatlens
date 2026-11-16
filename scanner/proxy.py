"""Loopback ingress relay with one fixed upstream and no scan data mounts."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress

slots = asyncio.Semaphore(16)


async def relay(reader, writer):
    if slots.locked():
        writer.close()
        return
    async with slots:
        upstream = None
        tasks = []
        try:
            incoming, upstream = await asyncio.wait_for(asyncio.open_connection("scanner", 8012), 5)

            async def transfer(source, target):
                while chunk := await asyncio.wait_for(source.read(16384), 310):
                    target.write(chunk)
                    await target.drain()

            tasks = [asyncio.create_task(transfer(reader, upstream)),
                asyncio.create_task(transfer(incoming, writer))]
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        except (OSError, asyncio.TimeoutError):
            pass
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            for connection in (upstream, writer):
                if connection is not None:
                    connection.close()
                    with suppress(OSError):
                        await connection.wait_closed()


async def main():
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=2))
    server = await asyncio.start_server(relay, "0.0.0.0", 8012, backlog=16)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
