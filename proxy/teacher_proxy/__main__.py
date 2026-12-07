"""Run the teacher proxy: python -m teacher_proxy --config proxy.json"""
from __future__ import annotations

import argparse
import asyncio
import signal

from aiohttp import web

from . import config
from .server import Proxy


async def main(cfg_path: str) -> None:
    cfg = config.load(cfg_path)
    proxy = Proxy(cfg)
    await proxy.start()
    runners = []
    for listener in cfg.listeners:
        # handler_cancellation: an agent that disconnects cancels the held upstream call, teacher call and regeneration
        runner = web.AppRunner(proxy.app(listener), handler_cancellation=True, access_log=None)
        await runner.setup()
        await web.TCPSite(runner, listener.host, listener.port).start()
        runners.append(runner)
        print(f"listening {listener.host}:{listener.port} -> {listener.upstream} (mode={cfg.mode})", flush=True)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    await stop.wait()
    for runner in runners:
        await runner.cleanup()
    await proxy.stop()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    asyncio.run(main(ap.parse_args().config))
