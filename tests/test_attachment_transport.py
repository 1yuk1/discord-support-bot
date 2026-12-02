import asyncio
from io import BytesIO

import httpx
import pytest
from PIL import Image

from bot.images import optimize_image_bytes
from bot.llm import _proxy_options


def test_corrupt_png_is_rejected_and_small_fast_path_respects_limit():
    assert optimize_image_bytes(b"not a PNG", "image/png") is None
    buf = BytesIO()
    Image.new("RGB", (5, 5)).save(buf, "PNG")
    assert optimize_image_bytes(buf.getvalue(), "image/png", max_bytes_limit=10) is None
    assert optimize_image_bytes(buf.getvalue(), "image/png")[0] == buf.getvalue()


def test_socks4_builds_sync_and_async_clients_without_network():
    pytest.importorskip("httpx_socks")
    url = "socks4://127.0.0.1:1080"
    with httpx.Client(**_proxy_options(url, asynchronous=False)):
        pass

    async def open_client():
        async with httpx.AsyncClient(**_proxy_options(url, asynchronous=True)):
            pass

    asyncio.run(open_client())
