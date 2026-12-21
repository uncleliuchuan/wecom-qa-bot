import pytest
from httpx import Response

from src.push_client import PushClient


class FakeAsyncClient:
    def __init__(self, responses):
        self.responses = responses
        self._index = 0

    async def get(self, *args, **kwargs):
        resp = self.responses[self._index]
        self._index += 1
        return resp

    async def post(self, *args, **kwargs):
        resp = self.responses[self._index]
        self._index += 1
        return resp

    async def aclose(self):
        pass


@pytest.mark.asyncio
async def test_send_text_success():
    token_resp = Response(200, json={"errcode": 0, "access_token": "token123", "expires_in": 7200})
    send_resp = Response(200, json={"errcode": 0, "errmsg": "ok"})
    client = PushClient("corp", "secret", 1000002, 5.0)
    client._client = FakeAsyncClient([token_resp, send_resp])

    data = await client.send_text("ZhangSan", "hello")
    assert data["errcode"] == 0
