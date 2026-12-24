from typing import List, Optional, Dict, Sequence, Any, Tuple
from omegaconf import OmegaConf, DictConfig
import os
import datasets
import numpy as np
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from torchdata.stateful_dataloader import StatefulDataLoader
from transformers import AutoTokenizer

def get_tensor_dict(
    states: List[int],
    actions: List[int],
    action_mask: List[int],
    max_length: Optional[int] = None,
    rm: bool = False
) -> Dict[str, torch.Tensor]:

    if not rm:
        states = states[:-1]
        actions = actions[1:]
        action_mask = action_mask[1:]

    if max_length is not None:
        states = states[:max_length]
        actions = actions[:max_length]
        action_mask = action_mask[:max_length]

    tensor_dict = {
        "states": torch.LongTensor(states),
        "eos_mask": torch.LongTensor((len(states) - 1) * [0] + [1]),
        "position_ids": torch.arange(len(states))
    }
    if rm:
        tensor_dict["action_mask"] = torch.LongTensor(
            (len(states) - 1) * [0] + [1]
        ) # rewards of non-terminal tokens are zeros
    else:
        tensor_dict["actions"] = torch.LongTensor(actions)
        tensor_dict["action_mask"] = torch.LongTensor(action_mask)

    return tensor_dict

def pack_tensor_dicts(
    tensor_dicts: Sequence[Dict[str, torch.Tensor]]
) -> Dict[str, torch.Tensor]:
    return {
        k: pad_sequence(
            [td[k] for td in tensor_dicts], True
        )
        for k in tensor_dicts[0].keys()
    }


class BaseDataset(Dataset):
    
    def __init__(
        self,
        config: DictConfig,
        tokenizer: AutoTokenizer,
        dataset: datasets.Dataset
    ):

        self.config = config
        self.tokenizer = tokenizer
        self.dataset = dataset
        
    def _tokenize_prompt_response(
        self, prompt: str, response: str, rm: bool = False
    ) -> Dict[str, torch.Tensor]:
        
        prompt = self.tokenizer.encode(
            prompt, add_special_tokens=False
        )
        response = self.tokenizer.encode(
            response + self.tokenizer.eos_token,
            add_special_tokens=False
        )
        
        states = prompt + response
        actions = len(prompt) * [0] + response
        action_mask = len(prompt) * [0] + len(response) * [1]
        
        return get_tensor_dict(
            states, actions, action_mask, self.config.max_length, rm
        )

    def _tokenize_messages(
        self, messages: List[Dict[str, Any]], rm: bool = False
    ) -> List[Dict[str, torch.Tensor]]:

        prev_text, states, actions, action_mask = "", [], [], []
        tensor_dicts = []
        for turn in range(len(messages)):
            
            is_this_turn_assistant = messages[turn]["role"] == "assistant"
            is_next_turn_assistant = turn + 1 < len(messages) and messages[turn + 1]["role"] == "assistant"

            if not is_this_turn_assistant and not is_next_turn_assistant:
                continue

            text = self.tokenizer.apply_chat_template(
                messages[:turn + 1],
                add_generation_prompt=is_next_turn_assistant,
                tokenize=False
            )

            if text.startswith(prev_text):
        
                state = self.tokenizer.encode(
                    text[len(prev_text):], add_special_tokens=False
                )
                # This is NOT equivalent to 
                #     next_states = apply_chat_template(..., tokenize=True)
                #     state = next_states[len(states):]
                states.extend(state)
                actions.extend(
                    state if is_this_turn_assistant
                    else len(state) * [0]
                )
                action_mask.extend(
                    len(state) * [is_this_turn_assistant]
                )
            
            else:
                assert is_next_turn_assistant

                tensor_dicts.append(
                    get_tensor_dict(
                        states, actions, action_mask, self.config.max_length, rm
                    )
                )
                states = self.tokenizer.encode(
                    text, add_special_tokens=False
                )
                actions = len(states) * [0]
                action_mask = len(states) * [0]

            prev_text = text

        tensor_dicts.append(
            get_tensor_dict(
                states, actions, action_mask, self.config.max_length, rm
            )
        )

        return tensor_dicts

    def __len__(self):
        return len(self.dataset)


class StatefulCycleDataLoader(StatefulDataLoader):

    def __call__(self, batch_size: int) -> List[Dict[str, Any]]:
        """
        Fetch a variable number of data.
        """
        
        if not hasattr(self, "iterator"):
            self.iterator = iter(self)

        data_list = []
        for _ in range(batch_size):
            try:
                data = next(self.iterator)
            except StopIteration:
                self.iterator = iter(self)
                data = next(self.iterator)
            data_list.append(data)
        return data_list


def _parse_dataset_paths(
    config: DictConfig
) -> Tuple[List[str], List[float]]:

    path = config.get("path", None)
    paths = config.get("paths", None)
    if paths is not None and path is not None:
        raise ValueError("Specify only one of `path` or `paths`.")

    if paths is None:
        if path is None:
            raise ValueError("No dataset path configured. Set `path` or `paths`.")
        if OmegaConf.is_list(path) or isinstance(path, (list, tuple)):
            paths = list(path)
        else:
            paths = [path]
    else:
        paths = list(paths)

    if len(paths) == 0:
        raise ValueError("At least one dataset path is required.")
    paths = [str(path) for path in paths]

    weights = config.get("weights", None)
    if weights is None or len(weights) == 0:
        weights = [1.0] * len(paths)
    else:
        weights = [float(weight) for weight in weights]

    if len(weights) != len(paths):
        raise ValueError(
            f"Expected one weight per dataset path ({len(paths)}), "
            f"got {len(weights)}."
        )
    if any(not np.isfinite(weight) or weight <= 0 for weight in weights):
        raise ValueError("Dataset weights must be finite and positive.")
    if sum(weights) <= 0:
        raise ValueError("Dataset weights must have a positive sum.")

    return paths, weights


def _has_dataset_config(config: DictConfig) -> bool:
    return (
        config.get("path", None) is not None
        or config.get("paths", None) is not None
    )


class WeightedMixtureDataset:
    """Deterministic weighted mixture of multiple map-style datasets.

    The mixture has ``sum(len(dataset))`` examples. Each dataset contributes
    a number of examples proportional to its weight; datasets are cycled when
    they need to contribute more examples than they contain.
    """

    def __init__(
        self,
        datasets_: Sequence[Any],
        weights: Sequence[float],
        seed: int = 42
    ):

        if len(datasets_) == 0:
            raise ValueError("WeightedMixtureDataset requires at least one dataset.")
        if len(datasets_) != len(weights):
            raise ValueError(
                f"Number of datasets ({len(datasets_)}) must match "
                f"number of weights ({len(weights)})."
            )
        if any(len(dataset) == 0 for dataset in datasets_):
            raise ValueError("Cannot mix empty datasets.")

        weights = np.asarray([float(weight) for weight in weights], dtype=np.float64)
        if not np.all(np.isfinite(weights)) or np.any(weights <= 0):
            raise ValueError("Dataset weights must be finite and positive.")
        if weights.sum() <= 0:
            raise ValueError("Dataset weights must have a positive sum.")

        self.datasets = list(datasets_)
        self.weights = weights / weights.sum()
        total_size = sum(len(dataset) for dataset in self.datasets)
        counts = self._allocate_counts(total_size)

        rng = np.random.default_rng(seed)
        sources, indices = [], []
        for dataset_idx, count in enumerate(counts):
            if count == 0:
                continue
            dataset_len = len(self.datasets[dataset_idx])
            chunks, generated = [], 0
            while generated < count:
                permutation = rng.permutation(dataset_len)
                chunks.append(permutation)
                generated += len(permutation)
            indices.append(np.concatenate(chunks)[:count])
            sources.append(np.full(count, dataset_idx, dtype=np.int64))

        self._sources = np.concatenate(sources)
        self._indices = np.concatenate(indices)
        order = rng.permutation(len(self._sources))
        self._sources = self._sources[order]
        self._indices = self._indices[order]

    def _allocate_counts(self, total_size: int) -> List[int]:

        exact = self.weights * total_size
        counts = np.floor(exact).astype(np.int64)
        remainder = int(total_size - counts.sum())
        if remainder > 0:
            order = np.argsort(-(exact - counts), kind="stable")
            for idx in order[:remainder]:
                counts[idx] += 1

        positive = int(np.sum(self.weights > 0))
        if total_size >= positive:
            for idx in np.flatnonzero(self.weights > 0):
                if counts[idx] == 0:
                    donor = int(np.argmax(counts))
                    if counts[donor] > 1:
                        counts[donor] -= 1
                        counts[idx] += 1
        return counts.tolist()

    def __len__(self):
        return len(self._sources)

    def __getitem__(self, idx: int):
        source = int(self._sources[idx])
        sample_idx = int(self._indices[idx])
        return self.datasets[source][sample_idx]


def _split_dataset(dataset: Any, test_ratio: float) -> Tuple[Any, Any]:

    total_size = len(dataset)
    if total_size == 0:
        raise ValueError("Cannot split an empty dataset.")
    indices = np.arange(total_size)
    np.random.RandomState(42).shuffle(indices)
    split_point = int(test_ratio * total_size)
    train_indices, test_indices = indices[split_point:], indices[:split_point]
    return (
        dataset.select(train_indices.tolist()),
        dataset.select(test_indices.tolist())
    )


def _build_weighted_dataset(
    datasets_: Sequence[Any],
    weights: Sequence[float]
) -> Any:

    if len(datasets_) == 1:
        return datasets_[0]
    return WeightedMixtureDataset(datasets_, weights)


def get_dataloaders(
    dataset_cls: BaseDataset,
    config: DictConfig,
    tokenizer: AutoTokenizer,
    batch_size: int = None
) -> Tuple[StatefulDataLoader, StatefulDataLoader]:

    def _load_dataset(path: str):

        if "@" in path:
            split, path = path.split("@", 1)
        else:
            split, path = "train", path

        ext = os.path.splitext(path)[-1].strip(".")
        if ext in ["json", "jsonl", "csv", "parquet", "arrow"]:
            if ext == "jsonl":
                ext = "json"
            return datasets.load_dataset(ext, data_files=path, split=split)
        else:
            return datasets.load_dataset(path, split=split)

    def _get_dataloader(dataset: BaseDataset, batch_size: int):
        return StatefulCycleDataLoader(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,
            collate_fn=dataset.collate_fn
        )

    train_paths, train_weights = _parse_dataset_paths(config.train)
    train_raw_datasets = [_load_dataset(path) for path in train_paths]

    if _has_dataset_config(config.test):
        test_paths, test_weights = _parse_dataset_paths(config.test)
        test_raw_datasets = [_load_dataset(path) for path in test_paths]
    else:
        splits = [
            _split_dataset(dataset, config.test_ratio)
            for dataset in train_raw_datasets
        ]
        train_raw_datasets = [train_split for train_split, _ in splits]
        test_raw_datasets = [test_split for _, test_split in splits]
        test_weights = train_weights

        non_empty = [
            (dataset, weight)
            for dataset, weight in zip(test_raw_datasets, test_weights)
            if len(dataset) > 0
        ]
        if not non_empty:
            raise ValueError(
                "The test split is empty; increase `test_ratio` or provide "
                "an explicit test dataset."
            )
        test_raw_datasets, test_weights = map(list, zip(*non_empty))

    train_dataset = _build_weighted_dataset(train_raw_datasets, train_weights)
    test_dataset = _build_weighted_dataset(test_raw_datasets, test_weights)

    train_dataset = dataset_cls(config.train, tokenizer, train_dataset)
    test_dataset = dataset_cls(config.test, tokenizer, test_dataset)

    train_dataloader = _get_dataloader(
        train_dataset, batch_size or config.train.batch_size
    )
    test_dataloader = _get_dataloader(
        test_dataset, batch_size or len(test_dataset)
    )
    return train_dataloader, test_dataloader