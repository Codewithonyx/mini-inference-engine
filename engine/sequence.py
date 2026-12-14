"""One request as the engine sees it."""
from dataclasses import dataclass, field
from enum import Enum
from itertools import count


@dataclass
class SamplingParams:
    max_tokens: int = 64
    temperature: float = 0.0     # 0 = greedy
    ignore_eos: bool = False     # benchmarks set this so every request generates exactly max_tokens


class Status(Enum):
    WAITING = "waiting"      # not started, or preempted and waiting to be recomputed
    RUNNING = "running"      # has KV blocks and is decoding
    FINISHED = "finished"


_ids = count()


@dataclass
class Sequence:
    prompt: list[int]
    params: SamplingParams
    seq_id: int = field(default_factory=lambda: next(_ids))
    output: list[int] = field(default_factory=list)
    status: Status = Status.WAITING
    block_table: list[int] = field(default_factory=list)  # logical block i -> physical block id
    num_preemptions: int = 0

    @property
    def tokens(self) -> list[int]:
        return self.prompt + self.output

    def __len__(self) -> int:
        return len(self.prompt) + len(self.output)

    def is_done(self, eos_token_id: int | None) -> bool:
        if len(self.output) >= self.params.max_tokens:
            return True
        return (not self.params.ignore_eos and eos_token_id is not None
                and len(self.output) > 0 and self.output[-1] == eos_token_id)
