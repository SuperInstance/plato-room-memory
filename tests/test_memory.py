"""Tests for plato-room-memory — storage, recall, decay, search and consolidation."""
import time

import pytest

from plato_room_memory import ConsolidatedMemory, Memory, MemoryType, RoomMemory


@pytest.fixture
def memory():
    return RoomMemory()


def test_remember_stores_memory(memory):
    mem = memory.remember("room1", "the fleet uses constraint theory", memory_type="fact")
    assert isinstance(mem, Memory)
    assert mem.id
    assert mem.content == "the fleet uses constraint theory"
    assert mem.memory_type is MemoryType.FACT
    assert mem.room == "room1"


def test_remember_with_importance_and_tags(memory):
    mem = memory.remember("room1", "content", importance=0.9, tags=["plato"])
    assert mem.importance == 0.9
    assert mem.tags == ["plato"]


def test_recall_boosts_importance_and_counts_access(memory):
    mem = memory.remember("room1", "content", importance=0.5)
    recalled = memory.recall("room1", mem.id)
    assert recalled is not None
    assert recalled.access_count == 1
    assert recalled.importance == pytest.approx(0.51)


def test_recall_unknown_returns_none(memory):
    assert memory.recall("room1", "nope") is None


def test_forget_removes_memory(memory):
    mem = memory.remember("room1", "content")
    assert memory.forget("room1", mem.id) is True
    assert memory.forget("room1", mem.id) is False


def test_search_matches_content(memory):
    memory.remember("room1", "constraint theory binds rooms")
    memory.remember("room1", "unrelated content")
    results = memory.search("room1", "constraint")
    assert len(results) == 1
    assert "constraint" in results[0].content


def test_search_matches_tags(memory):
    memory.remember("room1", "unrelated content", tags=["golden"])
    results = memory.search("room1", "golden")
    assert len(results) == 1


def test_search_respects_limit(memory):
    for i in range(5):
        memory.remember("room1", f"constraint number {i}")
    assert len(memory.search("room1", "constraint", limit=2)) == 2


def test_by_type(memory):
    memory.remember("room1", "a", memory_type="fact")
    memory.remember("room1", "b", memory_type="event")
    assert len(memory.by_type("room1", "fact")) == 1


def test_by_importance(memory):
    memory.remember("room1", "low", importance=0.2)
    memory.remember("room1", "high", importance=0.8)
    results = memory.by_importance("room1", min_importance=0.5)
    assert [m.content for m in results] == ["high"]


def test_top_memories_prefers_important(memory):
    memory.remember("room1", "low", importance=0.1)
    memory.remember("room1", "high", importance=0.9)
    assert memory.top_memories("room1", n=1)[0].content == "high"


def test_decay_can_be_disabled():
    quiet = RoomMemory(decay_enabled=False)
    quiet.remember("room1", "content")
    assert quiet.decay("room1") == 0


def test_decay_reduces_importance(memory):
    mem = memory.remember("room1", "content", importance=0.5)
    mem.last_accessed = time.time() - 3600
    assert memory.decay("room1") == 1
    assert mem.importance < 0.5


def test_purge_forgotten(memory):
    memory.remember("room1", "faint", importance=0.005)
    memory.remember("room1", "strong", importance=0.9)
    assert memory.purge_forgotten(threshold=0.01) == 1
    assert memory.stats(room="room1")["memories"] == 1


def test_consolidate_below_threshold(memory):
    for i in range(3):
        memory.remember("room1", f"content {i}")
    assert memory.consolidate("room1") == []


def test_consolidate_groups_low_importance_memories():
    mem = RoomMemory(consolidation_threshold=5)
    for i in range(6):
        m = mem.remember("room1", f"trivial {i}", memory_type="fact", importance=0.1)
    results = mem.consolidate("room1")
    assert len(results) == 1
    assert isinstance(results[0], ConsolidatedMemory)
    assert len(results[0].source_ids) == 6
    assert mem.stats(room="room1")["memories"] == 0


def test_stats(memory):
    memory.remember("room1", "a", memory_type="fact")
    memory.remember("room2", "b", memory_type="event")
    stats = memory.stats()
    assert stats["rooms"] == 2
    assert stats["memories"] == 2
    assert stats["types"] == {"fact": 1, "event": 1}
