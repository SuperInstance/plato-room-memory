"""Room memory — per-room persistent memory with context windowing.
Part of the PLATO framework."""
from .memory import ConsolidatedMemory, Memory, MemoryType, RoomMemory

__version__ = "0.1.0"
__all__ = ["ConsolidatedMemory", "Memory", "MemoryType", "RoomMemory"]
