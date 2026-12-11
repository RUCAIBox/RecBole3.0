from __future__ import annotations

from pathlib import Path

import pytest
import torch

from recbole3.dataset.candidates import BM25CandidateGenerator, RandomCandidateGenerator
from recbole3.evaluation import EvalConfig, MetricSpec
from recbole3.model import LLMRankConfig, LLMRankModel, LLMRankModelDataset
from recbole3.run import compose_config, run_experiment
from tests.stubs import StubDataset, StubDatasetConfig, write_hydra_stub_configs


def _full_eval_config() -> EvalConfig:
    return EvalConfig(
        protocol="full",
        metrics=(MetricSpec(name="recall", ks=(3,)), MetricSpec(name="ndcg", ks=(3,))),
        neg_sampling_num=0,
        candidate_seed=7,
    )


def _stub_dataset_yaml(processed_dir: Path) -> str:
    return "\n".join(
        [
            "name: stub_dataset",
            f"processed_dir: {processed_dir.as_posix()}",
            "split:",
            "  strategy: leave_one_out",
            "  order: chronological",
            "  per_user: true",
            "  valid_holdout_num: 1",
            "  test_holdout_num: 1",
        ]
    )


def test_llmrank_product_title_and_index_prompts_match_official_style() -> None:
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=_full_eval_config())
    model_data = LLMRankModelDataset.from_task_dataset(prepared, model_config=LLMRankConfig(domain="product"))

    title_model = LLMRankModel(LLMRankConfig(domain="product", parsing_strategy="title"))
    title_model.build_eval_collator(model_data)
    title_prompt = title_model.build_prompt(["Alpha Quest", "Bravo Tales"], [2, 3, 4])

    assert "I've purchased the following products in the past in order:" in title_prompt
    assert "Now there are 3 candidate products that I can consider to purchase next:" in title_prompt
    assert "Please think step by step." in title_prompt
    assert "Please show me your ranking results with order numbers." in title_prompt
    assert "You MUST rank the given candidate products." in title_prompt
    assert "['0. Alpha Quest', '1. Bravo Tales']" in title_prompt
    assert "['0. Charlie Harbor', '1. Delta Echo', '2. Forest Signal']" in title_prompt

    index_model = LLMRankModel(LLMRankConfig(domain="product", parsing_strategy="index"))
    index_model.build_eval_collator(model_data)
    index_prompt = index_model.build_prompt(["Alpha Quest", "Bravo Tales"], [2, 3, 4])

    assert "Please only output the order numbers after ranking." in index_prompt
    assert "Split these order numbers with line break." in index_prompt
    assert "Please think step by step." not in index_prompt


@pytest.mark.parametrize(
    ("prompt_strategy", "expected_snippets"),
    [
        (
            "recency_focused",
            ("Note that my most recently purchased product is Bravo Tales.",),
        ),
        (
            "in_context_learning",
            (
                "Then if I ask you to recommend a new product to me according to the given purchasing history",
                "you should recommend Bravo Tales",
            ),
        ),
    ],
)
def test_llmrank_prompt_strategies(prompt_strategy: str, expected_snippets: tuple[str, ...]) -> None:
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=_full_eval_config())
    model_data = LLMRankModelDataset.from_task_dataset(prepared, model_config=LLMRankConfig(domain="product"))
    model = LLMRankModel(LLMRankConfig(domain="product", prompt_strategy=prompt_strategy))  # type: ignore[arg-type]
    model.build_eval_collator(model_data)

    prompt = model.build_prompt(["Alpha Quest", "Bravo Tales"], [2, 3, 4])
    for snippet in expected_snippets:
        assert snippet in prompt


@pytest.mark.parametrize(
    ("parsing_strategy", "response", "expected"),
    [
        ("title", "0. Harbor Night\n1. Forest Signal\n2. Charlie Harbor", [6, 4, 2]),
        ("index", "2\n0\n1", [6, 2, 4]),
    ],
)
def test_llmrank_parse_response_strategies(parsing_strategy: str, response: str, expected: list[int]) -> None:
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=_full_eval_config())
    model_data = LLMRankModelDataset.from_task_dataset(prepared, model_config=LLMRankConfig())
    model = LLMRankModel(LLMRankConfig(parsing_strategy=parsing_strategy))  # type: ignore[arg-type]
    model.build_eval_collator(model_data)

    assert model.parse_response(response, [2, 4, 6]) == expected


def test_llmrank_identity_legacy_mock_and_heuristic_overlap_backends() -> None:
    # Legacy backend="mock" normalizes cleanly to "identity".
    assert LLMRankConfig(backend="mock").backend == "identity"  # type: ignore[arg-type]

    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=_full_eval_config())
    model_data = LLMRankModelDataset.from_task_dataset(prepared, model_config=LLMRankConfig())

    identity_model = LLMRankModel(LLMRankConfig(backend="identity"))
    collator = identity_model.build_eval_collator(model_data)
    records = list(model_data.get_eval_dataset("valid"))[:1]
    model_inputs = collator(records)
    candidate_item_ids = torch.tensor([[2, 4, 6]], dtype=torch.long)

    assert identity_model.predict(model_inputs, k=3, candidate_item_ids=candidate_item_ids).tolist() == [[2, 4, 6]]

    # heuristic_overlap ranks candidates sharing lexical tokens with history higher.
    overlap_model = LLMRankModel(LLMRankConfig(backend="heuristic_overlap"))
    overlap_model.build_eval_collator(model_data)
    # History contains "Charlie Harbor"; candidate 6 ("Harbor Night") shares "harbor", outranking 4 ("Forest Signal") & 5 ("Golden River").
    overlap_preds = overlap_model.rank_candidate_batches([["Charlie Harbor"]], [[4, 5, 6]])
    assert overlap_preds[0][0] == 6


def test_llmrank_openai_backend_batches_requests_like_official(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=_full_eval_config())
    model_data = LLMRankModelDataset.from_task_dataset(prepared, model_config=LLMRankConfig())
    model = LLMRankModel(
        LLMRankConfig(
            backend="openai",
            parsing_strategy="title",
            api_batch=2,
            async_dispatch=True,
            api_response_cache_path=str(tmp_path / "api_cache.jsonl"),
        )
    )
    collator = model.build_eval_collator(model_data)
    records = list(model_data.get_eval_dataset("valid"))[:2]
    model_inputs = collator(records)
    candidate_item_ids = torch.tensor([[2, 4, 6], [1, 3, 5]], dtype=torch.long)
    requested: list[tuple[str, int]] = []

    def _fake_request(prompt: str, *, round_index: int) -> str:
        requested.append((prompt, round_index))
        if "Harbor Night" in prompt:
            return "1. Harbor Night\n2. Forest Signal\n3. Charlie Harbor"
        return "1. Golden River\n2. Delta Echo\n3. Bravo Tales"

    monkeypatch.setattr(model, "_request_openai_response", _fake_request)

    pred_item_ids = model.predict(model_inputs, k=3, candidate_item_ids=candidate_item_ids)

    assert len(requested) == 2
    assert [round_index for _, round_index in requested] == [0, 0]
    assert pred_item_ids.tolist() == [[6, 4, 2], [5, 3, 1]]


def test_random_candidate_generator_masks_seen_items(tmp_path: Path) -> None:
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=_full_eval_config())
    generator = RandomCandidateGenerator(
        prepared,
        model_config=LLMRankConfig(
            candidate_source="random",
            backbone_topk=4,
            recall_budget=3,
            candidate_cache_dir=str(tmp_path / "candidate_cache"),
            candidate_file_dir=str(tmp_path / "candidate_files"),
            use_candidate_file=False,
        ),
        runtime_cfg=None,
        dataset_cfg={},
        trainer_cfg={},
    )

    valid_frame = generator.build_split_frame("valid")

    for record in valid_frame.to_dict("records"):
        candidate_item_ids = tuple(record["candidate_item_ids"])
        assert len(candidate_item_ids) == 4
        assert set(candidate_item_ids).isdisjoint(set(record["seen_item_ids"]))


def test_bm25_candidate_generator_masks_seen_items(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=_full_eval_config())
    monkeypatch.setattr(
        BM25CandidateGenerator,
        "_load_segment_text",
        staticmethod(lambda texts: [str(text).lower().split() for text in texts]),
    )
    generator = BM25CandidateGenerator(
        prepared,
        model_config=LLMRankConfig(
            candidate_source="bm25",
            backbone_topk=4,
            recall_budget=3,
            candidate_cache_dir=str(tmp_path / "candidate_cache"),
            candidate_file_dir=str(tmp_path / "candidate_files"),
            use_candidate_file=False,
            bm25_item_text_field="metadata_text",
        ),
        runtime_cfg=None,
        dataset_cfg={},
        trainer_cfg={},
    )

    valid_frame = generator.build_split_frame("valid")

    for record in valid_frame.to_dict("records"):
        candidate_item_ids = tuple(record["candidate_item_ids"])
        assert len(candidate_item_ids) == 4
        assert set(candidate_item_ids).isdisjoint(set(record["seen_item_ids"]))


@pytest.mark.parametrize("protocol,neg_sampling_num", [("full", 0), ("sampled", 3)])
def test_llmrank_pipeline_end_to_end_protocols(
    tmp_path: Path,
    stub_tables: None,
    protocol: str,
    neg_sampling_num: int,
) -> None:
    config_dir = write_hydra_stub_configs(
        tmp_path,
        dataset_name="stub_dataset",
        model_name="llmrank_test",
        dataset_yaml=_stub_dataset_yaml(tmp_path / "processed"),
        model_yaml="\n".join(
            [
                "# @package _global_",
                "",
                "model:",
                "  name: llmrank",
                "  candidate_source: random",
                "  backbone_topk: 4",
                "  recall_budget: 3",
                f"  candidate_cache_dir: {(tmp_path / 'candidate_cache').as_posix()}",
                f"  candidate_file_dir: {(tmp_path / 'candidate_files').as_posix()}",
                "  use_candidate_file: false",
                f"  api_response_cache_path: {(tmp_path / 'api_cache.jsonl').as_posix()}",
                "  item_text_field: metadata_text",
                "  backend: identity",
                "  parsing_strategy: index",
                "  domain: item",
                "trainer:",
                "  batch_size: 2",
                "  shuffle: false",
                "  max_epochs: 0",
                "  eval:",
                f"    protocol: {protocol}",
                f"    neg_sampling_num: {neg_sampling_num}",
                "    candidate_seed: 7",
                "    metrics:",
                "      - name: recall",
                "        ks: [3]",
                "      - name: ndcg",
                "        ks: [3]",
            ]
        ),
    )

    result = run_experiment(compose_config(config_dir=config_dir))

    valid_dataset = result["prepared_data"].get_eval_dataset("valid")
    test_dataset = result["prepared_data"].get_eval_dataset("test")
    assert "candidate_item_ids" in valid_dataset.frame.columns
    assert "candidate_item_ids" in test_dataset.frame.columns
    assert all(len(values) == 4 for values in valid_dataset.frame["candidate_item_ids"].tolist())
    assert all(len(values) == 4 for values in test_dataset.frame["candidate_item_ids"].tolist())
    assert "recall@3" in result["test"]["metrics"]
    assert "ndcg@3" in result["test"]["metrics"]
