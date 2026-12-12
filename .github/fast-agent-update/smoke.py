"""Run one fast-body turn using the offline passthrough model."""

import asyncio
import os
import tempfile
from contextlib import chdir
from pathlib import Path


async def check_turn():
    from fast_body.agent import fast

    async with fast.run() as brain:
        if (await brain.send("fast-body offline check")).strip() != "fast-body offline check":
            raise RuntimeError("Unexpected response to the passthrough turn")


with tempfile.TemporaryDirectory() as directory, chdir(directory):
    os.environ.update(
        FAST_AGENT_HOME=directory,
        FAST_BODY_PERSONALITIES_DIR=directory,
        FAST_BODY_PERSONALITY="smoke",
        FAST_BODY_SERVERS="",
        HF_HUB_OFFLINE="1",
    )
    Path("smoke.md").write_text("---\ntype: agent\nmodel: passthrough\n---\nEcho the input.\n", encoding="utf-8")
    asyncio.run(asyncio.wait_for(check_turn(), timeout=60))
