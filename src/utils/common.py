from dataclasses import dataclass

@dataclass
class DumpSignal:
    reason: str | None = None
