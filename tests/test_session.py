import asyncio

import pytest

from src.session import SessionManager


@pytest.fixture
def manager():
    return SessionManager(ttl=600, max_turns=2, system_prompt="sys")


@pytest.mark.asyncio
async def test_initial_messages(manager):
    msgs = await manager.get_messages("u1")
    assert msgs == [{"role": "system", "content": "sys"}]


@pytest.mark.asyncio
async def test_add_user_and_assistant(manager):
    await manager.add_user_message("u1", "q1")
    await manager.add_assistant_message("u1", "a1")
    msgs = await manager.get_messages("u1")
    assert len(msgs) == 3
    assert msgs[1] == {"role": "user", "content": "q1"}
    assert msgs[2] == {"role": "assistant", "content": "a1"}


@pytest.mark.asyncio
async def test_trim():
    mgr = SessionManager(ttl=600, max_turns=1, system_prompt="sys")
    await mgr.add_user_message("u", "q1")
    await mgr.add_assistant_message("u", "a1")
    await mgr.add_user_message("u", "q2")
    await mgr.add_assistant_message("u", "a2")
    msgs = await mgr.get_messages("u")
    assert len(msgs) == 3
    assert msgs[1]["content"] == "q2"
    assert msgs[2]["content"] == "a2"


@pytest.mark.asyncio
async def test_ttl_cleanup():
    mgr = SessionManager(ttl=0.05, max_turns=2, system_prompt="sys")
    await mgr.add_user_message("u", "q")
    await asyncio.sleep(0.1)
    msgs = await mgr.get_messages("u")
    assert msgs == [{"role": "system", "content": "sys"}]
