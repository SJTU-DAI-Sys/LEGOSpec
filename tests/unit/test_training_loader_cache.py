from types import SimpleNamespace

from datasets import Dataset, load_from_disk

from legospec.training.data import loader


def test_train_loader_publishes_filtered_cache_before_releasing_readers(
    tmp_path, monkeypatch
):
    raw = Dataset.from_dict(
        {
            "id": [0, 1, 2, 3],
            "loss_mask": [
                [0] * 8 + [1] * 16 + [0] * 8,
                [1] * 15 + [0] * 17,
                [1] * 32,
                [0] * 32,
            ],
        }
    )
    cache = tmp_path / "processed"
    raw.save_to_disk(cache)
    state = {"rank": 0, "published": None, "barriers": 0}

    def build(*args, **kwargs):
        if state["rank"]:
            assert state["published"] is not None
        return load_from_disk(cache)

    def prepare(dataset, *args, **kwargs):
        assert list(dataset["id"]) == [0, 2]
        if state["rank"] == 0:
            state["published"] = dataset
        return dataset

    def barrier():
        # Other ranks must not see a partially written supervision index.
        assert state["published"] is not None
        assert list(state["published"]["id"]) == [0, 2]
        state["barriers"] += 1

    monkeypatch.setattr(loader.dist, "get_rank", lambda: state["rank"])
    monkeypatch.setattr(loader.dist, "barrier", barrier)
    monkeypatch.setattr(loader, "_build_processed_dataset", build)
    monkeypatch.setattr(loader, "prepare_dp_dataloaders", prepare)
    monkeypatch.setattr(loader, "get_dp_group", lambda: None)
    args = SimpleNamespace(
        train_hidden_states_path=None,
        train_data_path="fixture.jsonl",
        block_size=8,
        build_dataset_num_proc=2,
        batch_size=1,
        dataloader_num_workers=0,
        dataloader_prefetch_factor=None,
        pad_to_max_length=False,
        max_length=32,
    )
    first = loader.build_train_dataloader(args, None)
    state["rank"] = 1
    second = loader.build_train_dataloader(args, None)
    assert list(first["id"]) == list(second["id"]) == [0, 2]
    assert state["barriers"] == 2
