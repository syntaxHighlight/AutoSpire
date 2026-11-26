from dataclasses import dataclass

import mlx.core as mx
import pytest
from mlx import nn

from model.record_embedding import Field, RecordBatch, RecordEmbedding


@dataclass(frozen=True, slots=True)
class Counter:
    count: int
    enabled: bool


def test_pack_classes_and_sparse_mappings() -> None:
    def doubled_count(record: object) -> int | None:
        return 2 * record.count if isinstance(record, Counter) else None

    encoder = RecordEmbedding([
        Field('count'), Field('enabled', cardinality=2), Field('derived', read=doubled_count),
    ], dim=4)
    batch = encoder.pack([Counter(3, True), {'count': 0, 'enabled': False}, {'count': None}])
    assert [column.tolist() for column in batch.columns] == [[3.0, 0.0, 0.0], [1, 0, 0], [6.0, 0.0, 0.0]]
    assert [column.dtype for column in batch.columns] == [mx.float32, mx.int32, mx.float32]

    encoded = encoder(batch)
    assert encoded.vectors.shape == (3, 4)
    assert encoded.fields.shape == (3, 3, 4)
    assert encoded.present.tolist() == [[True, True, True], [True, True, False], [False, False, False]]
    assert mx.all(mx.where(encoded.present[..., None], 0, encoded.fields) == 0).item()

    empty = encoder(encoder.pack([]))
    mx.eval(empty.vectors)
    assert empty.vectors.shape == (0, 4)
    assert empty.fields.shape == (0, 3, 4)


def test_sparse_fields_do_not_contribute_gradient_for_placeholder_values() -> None:
    encoder = RecordEmbedding([Field('kind', cardinality=3), Field('count')], dim=2)
    encoder.project.weight = mx.ones_like(encoder.project.weight)
    batch = encoder.pack([{'kind': 1, 'count': 2}, {}, {'kind': 1}])

    def loss(model: RecordEmbedding, records: RecordBatch) -> mx.array:
        return model(records).vectors.sum()

    _, grad = nn.value_and_grad(encoder, loss)(encoder, batch)
    assert grad['encoders'][0]['weight'].tolist() == [[0.0, 0.0], [4.0, 4.0], [0.0, 0.0]]
    assert grad['encoders'][1]['weight'].tolist() == [[4.0], [4.0]]
    assert grad['encoders'][1]['bias'].tolist() == [2.0, 2.0]


@pytest.mark.parametrize('value', [-1, 2, '1', 1.5])
def test_category_ids_outside_the_layout_raise_at_pack(value: object) -> None:
    encoder = RecordEmbedding([Field('kind', cardinality=2)], dim=4)
    with pytest.raises(ValueError, match='kind at row 1'):
        encoder.pack([{'kind': 0}, {'kind': value}])


@pytest.mark.parametrize('value', [float('nan'), float('inf'), 10**400])
def test_non_float32_numeric_values_raise_at_pack(value: object) -> None:
    encoder = RecordEmbedding([Field('count')], dim=4)
    with pytest.raises(ValueError, match='count at row 0'):
        encoder.pack([{'count': value}])
