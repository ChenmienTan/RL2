import pytest

pytest.importorskip("torch")
pytest.importorskip("omegaconf")
pytest.importorskip("datasets")
pytest.importorskip("torchdata")
pytest.importorskip("transformers")

from omegaconf import OmegaConf
from RL2.datasets.base import (
    WeightedMixtureDataset,
    _parse_dataset_paths,
    _split_dataset,
    get_dataloaders
)


class FakeDataset:

    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return self.rows[idx]

    def select(self, indices):
        return FakeDataset([self.rows[idx] for idx in indices])


class DummyDataset:

    def __init__(self, config, tokenizer, dataset):
        self.config = config
        self.tokenizer = tokenizer
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]

    def collate_fn(self, batch):
        return list(batch)


def test_parse_dataset_paths_single_and_mixture():

    paths, weights = _parse_dataset_paths(OmegaConf.create({
        "path": "train@data/a.jsonl"
    }))
    assert paths == ["train@data/a.jsonl"]
    assert weights == [1.0]

    paths, weights = _parse_dataset_paths(OmegaConf.create({
        "path": None,
        "paths": ["data/a.jsonl", "data/b.jsonl"],
        "weights": [0.75, 0.25]
    }))
    assert paths == ["data/a.jsonl", "data/b.jsonl"]
    assert weights == [0.75, 0.25]

    paths, weights = _parse_dataset_paths(OmegaConf.create({
        "paths": ["data/a.jsonl", "data/b.jsonl"]
    }))
    assert weights == [1.0, 1.0]


@pytest.mark.parametrize("config", [
    {"path": "a", "paths": ["b"]},
    {"paths": ["a", "b"], "weights": [1.0]},
    {"paths": ["a", "b"], "weights": [1.0, 0.0]},
    {"paths": ["a", "b"], "weights": [1.0, -1.0]},
    {"path": None, "paths": None},
])
def test_parse_dataset_paths_rejects_invalid_config(config):

    with pytest.raises(ValueError):
        _parse_dataset_paths(OmegaConf.create(config))


def test_weighted_mixture_counts_are_proportional_and_deterministic():

    first = FakeDataset([{"source": "a", "idx": i} for i in range(10)])
    second = FakeDataset([{"source": "b", "idx": i} for i in range(30)])

    mixture = WeightedMixtureDataset([first, second], [3.0, 1.0], seed=42)
    assert len(mixture) == 40

    rows = [mixture[i] for i in range(len(mixture))]
    assert sum(row["source"] == "a" for row in rows) == 30
    assert sum(row["source"] == "b" for row in rows) == 10
    assert all(
        0 <= row["idx"] < (10 if row["source"] == "a" else 30)
        for row in rows
    )

    again = WeightedMixtureDataset([first, second], [3.0, 1.0], seed=42)
    assert rows == [again[i] for i in range(len(again))]


def test_weighted_mixture_cycles_smaller_dataset():

    first = FakeDataset([{"source": "a", "idx": i} for i in range(2)])
    second = FakeDataset([{"source": "b", "idx": i} for i in range(2)])

    mixture = WeightedMixtureDataset([first, second], [3.0, 1.0], seed=7)
    rows = [mixture[i] for i in range(len(mixture))]
    assert sum(row["source"] == "a" for row in rows) == 3
    assert sum(row["source"] == "b" for row in rows) == 1


def test_split_dataset_is_deterministic():

    dataset = FakeDataset([{"idx": i} for i in range(10)])
    train_a, test_a = _split_dataset(dataset, 0.2)
    train_b, test_b = _split_dataset(dataset, 0.2)
    assert len(train_a) == 8
    assert len(test_a) == 2
    assert [train_a[i] for i in range(len(train_a))] == [
        train_b[i] for i in range(len(train_b))
    ]
    assert [test_a[i] for i in range(len(test_a))] == [
        test_b[i] for i in range(len(test_b))
    ]
    assert sorted(row["idx"] for row in train_a.rows + test_a.rows) == list(range(10))


def test_get_dataloaders_with_weighted_mixture(tmp_path):

    first_path = tmp_path / "first.jsonl"
    second_path = tmp_path / "second.jsonl"
    first_path.write_text(
        "\n".join(
            '{"source": "a", "idx": %d}' % idx for idx in range(8)
        ) + "\n",
        encoding="utf-8"
    )
    second_path.write_text(
        "\n".join(
            '{"source": "b", "idx": %d}' % idx for idx in range(8)
        ) + "\n",
        encoding="utf-8"
    )

    config = OmegaConf.create({
        "train": {
            "path": None,
            "paths": [str(first_path), str(second_path)],
            "weights": [0.75, 0.25],
            "batch_size": 4
        },
        "test": {
            "path": None,
            "paths": None,
            "weights": None
        },
        "test_ratio": 0.25
    })

    train_loader, test_loader = get_dataloaders(DummyDataset, config, None)
    assert len(train_loader.dataset) == 12
    assert len(test_loader.dataset) == 4

    train_mixture = train_loader.dataset.dataset
    train_rows = [train_mixture[i] for i in range(len(train_mixture))]
    assert sum(row["source"] == "a" for row in train_rows) == 9
    assert sum(row["source"] == "b" for row in train_rows) == 3

    test_mixture = test_loader.dataset.dataset
    test_rows = [test_mixture[i] for i in range(len(test_mixture))]
    assert sum(row["source"] == "a" for row in test_rows) == 3
    assert sum(row["source"] == "b" for row in test_rows) == 1