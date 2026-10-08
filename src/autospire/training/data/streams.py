"""Bounded and global replay shuffling with exact checkpoint continuation."""

import random
from collections.abc import Iterable, Iterator
from itertools import islice
from typing import Any, BinaryIO, Protocol, Self

from autospire.training.data.preflight import Sample, decode_record


class Indexable[T](Protocol):
    def __len__(self) -> int: ...
    def __getitem__(self, index: int) -> T: ...

class IndexedSamples:
    """Disk-backed raw records; only byte offsets and ascensions stay in memory."""
    def __init__(self, file: BinaryIO, records: Iterable[tuple[int, bytes]]) -> None:
        self.file = file
        self.index: list[tuple[int, int, int]] = []
        for ascension, line in records:
            self.index.append((file.tell(), len(line), ascension))
            file.write(line)
        file.flush()

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, index: int) -> Sample:
        offset, length, ascension = self.index[index]
        self.file.seek(offset)
        return decode_record(ascension, self.file.read(length))


class GlobalShuffle[T]:
    """One uniform permutation per epoch, resumable without retaining observations."""
    def __init__(self, source: Indexable[T], rng: random.Random,
                 state: dict[str, Any] | None = None) -> None:
        self.source = source
        self.order = list(range(len(source)))
        self.position = 0
        if state is None:
            rng.shuffle(self.order)
        else:
            order, position = state["order"], state["position"]
            if (state.get("mode") != "global" or len(order) != len(source)
                    or any(type(i) is not int for i in order)
                    or sorted(order) != self.order
                    or type(position) is not int or not 0 <= position <= len(order)):
                raise ValueError("Invalid global shuffle checkpoint")
            self.order = list(order)
            self.position = position

    def __iter__(self) -> Self:
        return self

    def __next__(self) -> T:
        if self.position == len(self.order):
            raise StopIteration
        sample = self.source[self.order[self.position]]
        self.position += 1
        return sample

    def state_dict(self) -> dict[str, Any]:
        return {"mode": "global", "order": list(self.order), "position": self.position}

class ResumableShuffle[T]:
    """Checkpoint buffer indices instead of serializing protocol objects."""
    def __init__(self, source: Iterable[T], size: int, rng: random.Random,
                 state: dict[str, Any] | None = None) -> None:
        if size < 1:
            raise ValueError("shuffle buffer must be positive")
        self.source = iter(source)
        self.size = size
        self.rng = rng
        self.consumed = 0
        self.buffer: list[tuple[int, T]] = []
        self.draining = False
        if state is not None:
            indices, consumed = state["buffer"], state["consumed"]
            if (type(consumed) is not int or consumed < 0
                    or not isinstance(indices, list) or len(indices) > size
                    or any(type(index) is not int or not 0 <= index < consumed for index in indices)
                    or len(set(indices)) != len(indices)
                    or type(state["draining"]) is not bool):
                raise ValueError("Invalid buffered shuffle checkpoint")
            wanted = set(indices)
            found: dict[int, T] = {}
            for index in range(state["consumed"]):
                try:
                    sample = next(self.source)
                except StopIteration as error:
                    raise ValueError("Buffered shuffle checkpoint exceeds source length") from error
                if index in wanted:
                    found[index] = sample
            self.buffer = [(index, found[index]) for index in state["buffer"]]
            self.consumed = state["consumed"]
            self.draining = state["draining"]
            self.rng.setstate(state["rng"])
        else:
            for sample in islice(self.source, size):
                self.buffer.append((self.consumed, sample))
                self.consumed += 1

    def __iter__(self) -> Self:
        return self

    def __next__(self) -> T:
        if not self.buffer:
            raise StopIteration
        if not self.draining:
            try:
                sample = next(self.source)
            except StopIteration:
                self.draining = True
            else:
                index = self.rng.randrange(len(self.buffer))
                _, result = self.buffer[index]
                self.buffer[index] = (self.consumed, sample)
                self.consumed += 1
                return result
        index = self.rng.randrange(len(self.buffer))
        return self.buffer.pop(index)[1]

    def state_dict(self) -> dict[str, Any]:
        return {
            "consumed": self.consumed, "buffer": [index for index, _ in self.buffer],
            "draining": self.draining, "rng": self.rng.getstate(),
        }

def sample_batches[T](samples: Iterable[T], size: int) -> Iterator[list[T]]:
    source = iter(samples)
    while batch := list(islice(source, size)):
        yield batch
