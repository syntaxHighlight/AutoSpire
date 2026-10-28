"""Set metric denominators, including undefined empty-set precision and recall."""

from dataclasses import dataclass


@dataclass
class SetMetrics:
    count: int = 0
    exact: int = 0
    precision_sum: float = 0.
    precision_count: int = 0
    recall_sum: float = 0.
    recall_count: int = 0
    f1_sum: float = 0.
    f1_count: int = 0
    count_error: int = 0
    fallbacks: int = 0

    def add(self, expected: frozenset[str], predicted: frozenset[str], *,
            expected_cancelled: bool = False, predicted_cancelled: bool = False,
            fallback: bool = False) -> None:
        self.count += 1
        self.exact += int(expected == predicted and expected_cancelled == predicted_cancelled)
        overlap = len(expected & predicted)
        if predicted:
            self.precision_sum += overlap / len(predicted)
            self.precision_count += 1
        if expected:
            self.recall_sum += overlap / len(expected)
            self.recall_count += 1
        if expected or predicted:
            self.f1_sum += 2 * overlap / (len(expected) + len(predicted))
            self.f1_count += 1
        self.count_error += abs(len(predicted) - len(expected))
        self.fallbacks += int(fallback)

    def result(self, prefix: str, *, include_fallback: bool = True) -> dict[str, float | int]:
        result: dict[str, float | int] = {
            f'{prefix}_count': self.count, f'{prefix}_precision_count': self.precision_count,
            f'{prefix}_recall_count': self.recall_count, f'{prefix}_f1_count': self.f1_count}
        if include_fallback:
            result[f'{prefix}_fallback_count'] = self.fallbacks
        if self.count:
            result[f'{prefix}_exact_match'] = self.exact / self.count
            result[f'{prefix}_count_error'] = self.count_error / self.count
            if include_fallback:
                result[f'{prefix}_fallback_rate'] = self.fallbacks / self.count
        for name, total, count in (('precision', self.precision_sum, self.precision_count),
                                    ('recall', self.recall_sum, self.recall_count),
                                    ('f1', self.f1_sum, self.f1_count)):
            if count:
                result[f'{prefix}_{name}'] = total / count
        return result
