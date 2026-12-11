from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

import recbole3.model.starec.candidates as starec_candidates
from recbole3.dataset import CANDIDATE_ITEM_IDS, FrameDataset, ITEM_ID, LABEL, SEEN_ITEM_IDS, USER_ID
from recbole3.model import STARecConfig, get_model_spec
from recbole3.model.starec.candidates import (
    build_history_limited_frames,
    build_train_candidate_frame,
    select_history_eligible_user_ids,
)
from recbole3.model.starec.memory import STARecUserMemory
from recbole3.model.starec.model import STARecModel
from recbole3.model.starec.parser import complete_ranked_item_ids, parse_ranking_output, strip_think_blocks
from recbole3.model.starec.prompts import (
    build_memory_init_messages,
    build_ranking_messages,
    build_reflection_messages,
    resolve_item_domain,
)
from recbole3.model.starec.reward import compute_score, starec_ranking_reward
from recbole3.model.starec.trainer import _STARecProgressBar
from recbole3.model.starec.training_data import (
    export_sft_from_teacher_trace,
    export_verl_ranking_from_teacher_trace,
    write_user_split_artifacts,
)
from recbole3.run import compose_config, run_experiment
from tests.stubs import write_hydra_stub_configs


class _FrameTaskData:
    def __init__(self, *, train_frame: pd.DataFrame, valid_frame: pd.DataFrame, test_frame: pd.DataFrame, num_items: int):
        self.config = types.SimpleNamespace(name="frame_task")
        self._train_dataset = FrameDataset(train_frame)
        self._valid_dataset = FrameDataset(valid_frame)
        self._test_dataset = FrameDataset(test_frame)
        self._num_items = int(num_items)

    def get_train_dataset(self):
        return self._train_dataset

    def get_eval_dataset(self, split: str):
        return self._valid_dataset if split == "valid" else self._test_dataset

    def get_num_items(self) -> int:
        return self._num_items


def _make_task_data(
    train_rows: list[dict[str, Any]],
    valid_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    *,
    num_items: int,
) -> _FrameTaskData:
    return _FrameTaskData(
        train_frame=pd.DataFrame(train_rows),
        valid_frame=pd.DataFrame(valid_rows),
        test_frame=pd.DataFrame(test_rows),
        num_items=num_items,
    )


def _default_mixed_task_data() -> _FrameTaskData:
    return _make_task_data(
        train_rows=[
            {USER_ID: 0, ITEM_ID: 0, LABEL: 1.0},
            {USER_ID: 0, ITEM_ID: 1, LABEL: 0.0},
            {USER_ID: 0, ITEM_ID: 2, LABEL: 1.0},
            {USER_ID: 0, ITEM_ID: 3, LABEL: 0.0},
            {USER_ID: 0, ITEM_ID: 4, LABEL: 1.0},
            {USER_ID: 1, ITEM_ID: 5, LABEL: 1.0},
            {USER_ID: 1, ITEM_ID: 6, LABEL: 1.0},
        ],
        valid_rows=[{USER_ID: 0, ITEM_ID: 7, LABEL: 1.0}, {USER_ID: 1, ITEM_ID: 8, LABEL: 1.0}],
        test_rows=[{USER_ID: 0, ITEM_ID: 9, LABEL: 1.0}, {USER_ID: 1, ITEM_ID: 10, LABEL: 1.0}],
        num_items=12,
    )


def _uniform_users_task_data(user_count: int) -> _FrameTaskData:
    return _make_task_data(
        train_rows=[
            {USER_ID: uid, ITEM_ID: uid * 5 + offset, LABEL: 1.0}
            for uid in range(user_count)
            for offset in range(3)
        ],
        valid_rows=[{USER_ID: uid, ITEM_ID: uid * 5 + 3, LABEL: 1.0} for uid in range(user_count)],
        test_rows=[{USER_ID: uid, ITEM_ID: uid * 5 + 4, LABEL: 1.0} for uid in range(user_count)],
        num_items=user_count * 5,
    )


def _messages_text(messages: list[dict[str, str]]) -> str:
    return "\n".join(message["content"] for message in messages)


def _trace_record(
    turn_type: str,
    trace_id: str,
    *,
    user_id: int,
    sequence_index: int,
    description: str,
    previous_description: str | None = None,
    reasoning_content: str | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "trace_id": trace_id,
        "turn_type": turn_type,
        "split": "train",
        "sequence_index": sequence_index,
        "user_id": user_id,
        "messages": [{"role": "user", "content": f"{turn_type} prompt"}],
        "raw_output": (
            f"Current User Description: {description}"
            if turn_type == "init_memory"
            else f"Updated User Description: {description}"
        ),
    }
    if reasoning_content is not None:
        record["reasoning_content"] = reasoning_content
    if turn_type == "init_memory":
        record["current_user_description"] = description
    else:
        record["updated_user_description"] = description
        record["previous_user_description"] = previous_description or ""
    return record


def _ranking_trace_record(
    trace_id: str,
    *,
    user_id: int,
    sequence_index: int,
    target_rank: int,
    reasoning_content: str | None = None,
) -> dict[str, Any]:
    candidate_item_ids = [1, 2, 3, 4, 5, 6, 7]
    ranked_item_ids = list(candidate_item_ids)
    ranked_item_ids.remove(1)
    ranked_item_ids.insert(target_rank - 1, 1)
    raw_output = "\n".join(
        f"{rank}. [ItemID: {item_id}] Item {item_id}" for rank, item_id in enumerate(ranked_item_ids, start=1)
    )
    record: dict[str, Any] = {
        "trace_id": trace_id,
        "turn_type": "ranking",
        "split": "train",
        "sequence_index": sequence_index,
        "user_id": user_id,
        "target_item_id": 1,
        "candidate_item_ids": candidate_item_ids,
        "messages": [{"role": "user", "content": "ranking prompt"}],
        "raw_output": raw_output,
        "parsed_ranking": ranked_item_ids,
        "parse_valid": True,
        "target_rank": target_rank,
    }
    if reasoning_content is not None:
        record["reasoning_content"] = reasoning_content
    return record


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


def test_starec_registration_and_config_defaults() -> None:
    spec = get_model_spec("starec")
    assert spec.config_cls is STARecConfig
    assert spec.model_data_cls is not None

    config = STARecConfig()
    assert (config.api_batch, config.async_dispatch, config.train_init_interactions, config.history_min_length) == (
        1,
        False,
        20,
        30,
    )
    assert config.selected_user_ids_path is None and config.teacher_trace_path is None


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"candidate_source": "bm25"}, "candidate_source=random"),
        ({"api_batch": 0}, "api_batch"),
        ({"train_init_interactions": -1}, "train_init_interactions"),
        ({"history_max_length": 10, "history_min_length": 20}, "history_max_length"),
        ({"item_domain_singular": "movie"}, "item_domain"),
    ],
)
def test_starec_config_validation_rejects_invalid_values(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        STARecConfig(**kwargs)


def test_starec_user_split_artifacts_are_fixed_count_and_disjoint(tmp_path: Path) -> None:
    result = write_user_split_artifacts(
        range(10),
        teacher_user_count=3,
        heldout_eval_user_count=2,
        seed=7,
        output_dir=tmp_path,
    )
    teacher_users = {json.loads(line)["user_id"] for line in (tmp_path / "teacher_users.jsonl").read_text(encoding="utf-8").splitlines()}
    heldout_users = {json.loads(line)["user_id"] for line in (tmp_path / "heldout_eval_users.jsonl").read_text(encoding="utf-8").splitlines()}

    assert (result["teacher_user_count"], result["heldout_eval_user_count"]) == (3, 2)
    assert len(teacher_users) == 3 and len(heldout_users) == 2
    assert teacher_users.isdisjoint(heldout_users)


def test_starec_parser_handles_missing_candidates_and_think_blocks() -> None:
    incomplete = parse_ranking_output("1. [ItemID: 2] Alpha\n2. [ItemID: 4] Bravo", [2, 4, 6])
    assert not incomplete.valid and incomplete.missing_item_ids == [6]
    assert complete_ranked_item_ids(incomplete, [2, 4, 6]) == [2, 4, 6]

    think_output = "<think>\n1. [ItemID: 6] Reasoning mention\n</think>\n1. [ItemID: 2] Alpha\n2. [ItemID: 4] Bravo"
    parsed = parse_ranking_output(think_output, [2, 4])
    assert "<think>" not in strip_think_blocks(think_output)
    assert parsed.valid and parsed.ranked_item_ids == [2, 4]


def test_starec_domain_resolution_and_structured_prompts() -> None:
    assert resolve_item_domain(dataset_name="amazon2014_retrieval", category="CDs_and_Vinyl") == (
        "CD or music product",
        "CDs or music products",
    )
    assert resolve_item_domain(dataset_name="ml-1m", category=None) == ("movie", "movies")
    assert resolve_item_domain(dataset_name="stub_dataset", category=None) == ("item", "items")
    assert resolve_item_domain(
        dataset_name="stub_dataset",
        category=None,
        override_singular="board game",
        override_plural="board games",
    ) == ("board game", "board games")

    memory = STARecUserMemory(
        user_id=7,
        profile_text="User Profile:\n- User ID: 7",
        current_user_description="Prefers instrumental jazz and remastered collections.",
    )
    memory.append_interaction(item_id=11, item_text="Blue Room Sessions", feedback="liked")
    domain = {"item_domain_singular": "CD or music product", "item_domain_plural": "CDs or music products"}

    prompt_sets = [
        build_memory_init_messages(profile_text=memory.profile_text, history_lines=["- [ItemID: 11] Blue Room Sessions"], **domain),
        build_ranking_messages(
            memory=memory,
            candidate_lines=["- [ItemID: 11] Blue Room Sessions", "- [ItemID: 12] Stadium Anthems"],
            history_limit=10,
            **domain,
        ),
        build_reflection_messages(
            memory=memory,
            target_line="- [ItemID: 12] Stadium Anthems",
            system_prediction="Predicted Disliked",
            actual_feedback="Actually Liked",
            history_limit=10,
            **domain,
        ),
    ]
    for messages in prompt_sets:
        text = _messages_text(messages)
        for tag in ("role", "task", "context", "constraints", "output_format", "example"):
            assert f"<{tag}>" in text and f"</{tag}>" in text
        assert "CDs or music products" in text

    ranking_text = _messages_text(prompt_sets[1])
    assert "Use only candidate items listed in <candidate_items>" in ranking_text
    assert "Return every candidate exactly once" in ranking_text
    reflection_text = _messages_text(prompt_sets[2])
    assert "Updated User Description must be <= 120 words" in reflection_text
    assert "only when the target item and feedback provide clear evidence" in reflection_text


def test_starec_openai_sdk_backend_item_template_and_progress_bar(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {}

    class _FakeCompletions:
        def create(self, **kwargs):
            calls["create_kwargs"] = kwargs
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(
                            content="Current User Description: SDK response",
                            reasoning_content="teacher reasoning trace",
                        )
                    )
                ]
            )

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            calls["client_kwargs"] = kwargs
            self.chat = types.SimpleNamespace(completions=_FakeCompletions())

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=_FakeOpenAI))
    monkeypatch.setenv("STAREC_TEST_API_KEY", "test-key")

    model = STARecModel(
        STARecConfig(
            backend="openai",
            api_base_url="https://api.deepseek.com",
            api_model_name="deepseek-v4-flash",
            api_key_env="STAREC_TEST_API_KEY",
            item_text_template="{title}. Artist/brand: {brand}",
            feedback_score_field="overall",
            feedback_positive_threshold=3,
        )
    )
    assert model._complete_openai([{"role": "user", "content": "ping"}]) == "Current User Description: SDK response"
    completion = model._complete_openai_with_reasoning([{"role": "user", "content": "ping"}])
    assert completion.content == "Current User Description: SDK response"
    assert completion.reasoning_content == "teacher reasoning trace"
    assert calls["client_kwargs"] == {"api_key": "test-key", "base_url": "https://api.deepseek.com", "timeout": 60.0}
    assert calls["create_kwargs"]["model"] == "deepseek-v4-flash"

    prepared_data = types.SimpleNamespace(
        config=types.SimpleNamespace(name="amazon2014_retrieval", category="CDs_and_Vinyl"),
        get_item_table=lambda: pd.DataFrame(
            [
                {ITEM_ID: 0, "title": "Blue Train", "brand": "John Coltrane", "metadata_text": "full metadata"},
                {ITEM_ID: 1, "title": "Kind of Blue", "brand": "", "metadata_text": "fallback metadata"},
            ]
        ),
        get_user_table=lambda: pd.DataFrame([{USER_ID: 0}]),
        get_num_items=lambda: 2,
    )
    model.prepare_metadata(prepared_data)
    assert model.item_text(0) == "Blue Train. Artist/brand: John Coltrane"
    assert model.item_text(1) == "Kind of Blue."
    assert model.record_feedback({"overall": 2.0, LABEL: None}) == "Actually Disliked"
    assert model.record_feedback({"overall": 4.0, LABEL: None}) == "Actually Liked"
    assert model.record_feedback({LABEL: 0.0}) == "Actually Disliked"

    events: list[tuple[str, object]] = []

    class _FakeTqdm:
        def __init__(self, **kwargs):
            events.append(("init", kwargs))

        def update(self, count):
            events.append(("update", count))

        def set_postfix_str(self, value):
            events.append(("postfix", value))

        def close(self):
            events.append(("close", None))

    monkeypatch.setitem(sys.modules, "tqdm.auto", types.SimpleNamespace(tqdm=_FakeTqdm))
    with _STARecProgressBar(desc="[starec:test]", total_rows=3, total_users=2) as progress:
        progress.update_rows(1)
        progress.update_user_done()
        progress.update_rows(2)
        progress.update_user_done()
    assert events[0] == ("init", {"total": 3, "desc": "[starec:test]", "leave": True})
    assert ("postfix", "users=2/2") in events and events[-1] == ("close", None)


def test_starec_history_selection_and_feedback_score_filtering() -> None:
    task_data = _default_mixed_task_data()
    config = STARecConfig(
        selected_user_count=1,
        train_init_interactions=2,
        history_min_length=5,
        history_max_length=6,
        backbone_topk=3,
        recall_budget=3,
        shuffle=False,
        refresh_candidate_cache=True,
    )
    train_frame, valid_frame, test_frame, selected_user_ids = build_history_limited_frames(task_data, model_config=config)
    assert selected_user_ids == (0,)
    assert train_frame[LABEL].tolist() == [0.0, 1.0, 0.0, 1.0]
    assert valid_frame[SEEN_ITEM_IDS].tolist() == [(1, 2, 3, 4)]
    assert test_frame[SEEN_ITEM_IDS].tolist() == [(1, 2, 3, 4, 7)]

    task_data._train_dataset = FrameDataset(train_frame)
    cand_frame = build_train_candidate_frame(task_data, model_config=config)
    assert all(c == () for c in cand_frame.loc[cand_frame[LABEL] == 0.0, CANDIDATE_ITEM_IDS].tolist())
    assert all(len(c) == 3 for c in cand_frame.loc[cand_frame[LABEL] > 0.0, CANDIDATE_ITEM_IDS].tolist())

    score_data = _make_task_data(
        train_rows=[
            {USER_ID: 0, ITEM_ID: 0, LABEL: None, "overall": 5.0},
            {USER_ID: 0, ITEM_ID: 1, LABEL: None, "overall": 2.0},
            {USER_ID: 0, ITEM_ID: 2, LABEL: None, "overall": 4.0},
            {USER_ID: 0, ITEM_ID: 3, LABEL: None, "overall": 1.0},
            {USER_ID: 0, ITEM_ID: 4, LABEL: None, "overall": 5.0},
        ],
        valid_rows=[{USER_ID: 0, ITEM_ID: 5, LABEL: None, "overall": 4.0}],
        test_rows=[{USER_ID: 0, ITEM_ID: 6, LABEL: None, "overall": 5.0}],
        num_items=12,
    )
    score_cfg = STARecConfig(
        selected_user_count=1,
        train_init_interactions=2,
        history_min_length=5,
        backbone_topk=3,
        recall_budget=3,
        feedback_score_field="overall",
        feedback_positive_threshold=3,
    )
    score_train, _, _, _ = build_history_limited_frames(score_data, model_config=score_cfg)
    score_data._train_dataset = FrameDataset(score_train)
    score_cands = build_train_candidate_frame(score_data, model_config=score_cfg)
    assert score_cands.loc[score_cands["overall"] <= 3, CANDIDATE_ITEM_IDS].tolist() == [(), ()]
    assert all(len(c) == 3 for c in score_cands.loc[score_cands["overall"] > 3, CANDIDATE_ITEM_IDS].tolist())


def test_starec_train_random_candidates_rejection_sampling_and_availability_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_data = _make_task_data(
        train_rows=[
            {USER_ID: 0, ITEM_ID: 0, LABEL: 1.0},
            {USER_ID: 0, ITEM_ID: 1, LABEL: 0.0},
            {USER_ID: 0, ITEM_ID: 2, LABEL: 1.0},
        ],
        valid_rows=[{USER_ID: 0, ITEM_ID: 3, LABEL: 1.0}],
        test_rows=[{USER_ID: 0, ITEM_ID: 4, LABEL: 1.0}],
        num_items=10,
    )
    config = STARecConfig(backbone_topk=3, candidate_seed=7)
    monkeypatch.setattr(
        starec_candidates,
        "np",
        types.SimpleNamespace(
            arange=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not materialize all item ids")),
            random=starec_candidates.np.random,
        ),
    )

    first = build_train_candidate_frame(task_data, model_config=config)
    second = build_train_candidate_frame(task_data, model_config=config)
    assert first[CANDIDATE_ITEM_IDS].tolist() == second[CANDIDATE_ITEM_IDS].tolist()
    assert first.loc[1, CANDIDATE_ITEM_IDS] == ()
    for cands, seen in zip(first.loc[[0, 2], CANDIDATE_ITEM_IDS], first.loc[[0, 2], SEEN_ITEM_IDS], strict=True):
        assert len(cands) == 3 and len(set(cands)) == 3 and set(cands).isdisjoint(seen)

    small_data = _make_task_data(
        train_rows=[{USER_ID: 0, ITEM_ID: 0, LABEL: 0.0}, {USER_ID: 0, ITEM_ID: 1, LABEL: 1.0}],
        valid_rows=[{USER_ID: 0, ITEM_ID: 0, LABEL: 1.0}],
        test_rows=[{USER_ID: 0, ITEM_ID: 1, LABEL: 1.0}],
        num_items=2,
    )
    with pytest.raises(ValueError, match="only has 1 unmasked items .* user 0, but backbone_topk=2"):
        build_train_candidate_frame(small_data, model_config=STARecConfig(backbone_topk=2))


def test_starec_eligible_user_selection_artifacts_and_early_stop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mixed = _default_mixed_task_data()
    monkeypatch.setattr(
        starec_candidates,
        "_user_frame",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not materialize per-user frames")),
    )
    assert select_history_eligible_user_ids(
        mixed,
        model_config=STARecConfig(selected_user_count=-1, train_init_interactions=2, history_min_length=5, history_max_length=6),
    ) == (0,)

    monkeypatch.undo()
    user_path = tmp_path / "teacher_users.jsonl"
    user_path.write_text('{"user_id": 2}\n{"user_id": 0}\n', encoding="utf-8")
    _, _, _, selected = build_history_limited_frames(
        _uniform_users_task_data(3),
        model_config=STARecConfig(
            selected_user_count=-1,
            selected_user_ids_path=str(user_path),
            train_init_interactions=1,
            history_min_length=5,
            history_max_length=5,
        ),
    )
    assert selected == (2, 0)

    with pytest.raises(ValueError, match="eligible"):
        build_history_limited_frames(
            _uniform_users_task_data(1),
            model_config=STARecConfig(selected_user_count=1, train_init_interactions=2, history_min_length=20, history_max_length=20),
        )

    history_calls = 0
    orig_limiter = starec_candidates._history_limited_user_frames

    def counting_limiter(**kwargs):
        nonlocal history_calls
        history_calls += 1
        return orig_limiter(**kwargs)

    monkeypatch.setattr(starec_candidates, "_history_limited_user_frames", counting_limiter)
    _, _, _, sampled = starec_candidates.build_history_limited_frames(
        _uniform_users_task_data(30),
        model_config=STARecConfig(selected_user_count=2, train_init_interactions=1, history_min_length=5, history_max_length=5, candidate_seed=7),
    )
    assert len(sampled) == 2 and history_calls == 2


def test_starec_teacher_trace_exports_sft_verl_and_think_tags(tmp_path: Path) -> None:
    trace_path = tmp_path / "teacher_trace.jsonl"
    trace_records = [
        _trace_record("init_memory", "init", user_id=0, sequence_index=-1, description="likes jazz"),
        _ranking_trace_record("rank-0", user_id=0, sequence_index=0, target_rank=1),
        _trace_record("reflection", "reflect-0", user_id=0, sequence_index=0, description="likes jazz and remastered albums", previous_description="likes jazz"),
        _ranking_trace_record("rank-1", user_id=0, sequence_index=1, target_rank=5),
        _trace_record("reflection", "reflect-1", user_id=0, sequence_index=1, description="likes jazz and remastered albums", previous_description="likes jazz and remastered albums"),
        _ranking_trace_record("rank-2", user_id=0, sequence_index=2, target_rank=7),
    ]
    trace_path.write_text("\n".join(json.dumps(r) for r in trace_records) + "\n", encoding="utf-8")

    sft_path = tmp_path / "starec_sft.jsonl"
    rejected_path = tmp_path / "starec_sft_rejected.jsonl"
    dataset_info_path = tmp_path / "dataset_info.json"
    sft_result = export_sft_from_teacher_trace(trace_path, sft_path, rejected_path=rejected_path, dataset_info_path=dataset_info_path, rank_threshold=5)
    sft_rows = [json.loads(line) for line in sft_path.read_text(encoding="utf-8").splitlines()]
    rejected_rows = [json.loads(line) for line in rejected_path.read_text(encoding="utf-8").splitlines()]
    dataset_info = json.loads(dataset_info_path.read_text(encoding="utf-8"))

    assert sft_result["accepted"] == 4
    assert {row["turn_type"] for row in sft_rows} == {"init_memory", "ranking", "reflection"}
    assert any(row["reason"] == "reflection_noop" for row in rejected_rows)
    assert any(row["reason"] == "target_rank>5" for row in rejected_rows)
    assert dataset_info["starec_sft"]["formatting"] == "sharegpt"

    rl_path = tmp_path / "starec_rl.jsonl"
    rl_result = export_verl_ranking_from_teacher_trace(trace_path, rl_path)
    rl_rows = [json.loads(line) for line in rl_path.read_text(encoding="utf-8").splitlines()]
    assert rl_result["accepted"] == 3 and rl_result["rank_threshold"] is None
    assert json.loads(rl_rows[0]["reward_model"]["ground_truth"])["target_item_id"] == 1
    assert export_verl_ranking_from_teacher_trace(trace_path, tmp_path / "rl_t.jsonl", rank_threshold=5)["accepted"] == 2

    # Think-tags mode requires reasoning_content.
    reason_trace = tmp_path / "teacher_trace_reasoning.jsonl"
    reason_trace.write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                _trace_record("init_memory", "init", user_id=0, sequence_index=-1, description="likes jazz", reasoning_content="Build profile."),
                _ranking_trace_record("rank-0", user_id=0, sequence_index=0, target_rank=1, reasoning_content="Target matches."),
                _trace_record("reflection", "reflect-0", user_id=0, sequence_index=0, description="likes jazz + remasters", previous_description="likes jazz", reasoning_content="Stable preference."),
                _ranking_trace_record("rank-1", user_id=0, sequence_index=1, target_rank=1),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_r = tmp_path / "sft_r.jsonl"
    rej_r = tmp_path / "sft_r_rej.jsonl"
    res_r = export_sft_from_teacher_trace(reason_trace, out_r, rejected_path=rej_r, rank_threshold=5, sft_reasoning_mode="think-tags")
    assert res_r["accepted"] == 3
    assert all(json.loads(line)["messages"][-1]["content"].startswith("<think>\n") for line in out_r.read_text(encoding="utf-8").splitlines())
    assert any(json.loads(line)["reason"] == "reasoning_content_missing" for line in rej_r.read_text(encoding="utf-8").splitlines())


def test_starec_verl_reward_uses_ranking_bins() -> None:
    output = "1. [ItemID: 2] Other\n2. [ItemID: 3] Other\n3. [ItemID: 1] Target"
    ground_truth = json.dumps({"target_item_id": 1, "candidate_item_ids": [2, 3, 1], "topk": 20})
    with_think = "<think>\n1. [ItemID: 1] Reasoning\n</think>\n1. [ItemID: 2] Other\n2. [ItemID: 1] Target"

    assert starec_ranking_reward("1. [ItemID: 1] Target", target_item_id=1) == 1.0
    assert starec_ranking_reward(output, target_item_id=1, candidate_item_ids=[2, 3, 1]) == 0.5
    assert compute_score("starec_ranking", output, ground_truth) == 0.5
    assert starec_ranking_reward(with_think, target_item_id=1, candidate_item_ids=[2, 1]) == 0.5
    assert starec_ranking_reward("1. [ItemID: 9] Other", target_item_id=1) == -1.0
    with pytest.raises(ValueError, match="target_item_id"):
        compute_score("starec_ranking", output, "{}")


@pytest.mark.parametrize("reflection_mode", ["always", "discrepancy-only"])
def test_starec_pipeline_end_to_end_reflection_modes(
    tmp_path: Path,
    stub_tables: None,
    reflection_mode: str,
) -> None:
    output_dir = tmp_path / f"outputs_{reflection_mode}"
    config_dir = write_hydra_stub_configs(
        tmp_path / f"cfg_{reflection_mode}",
        dataset_name="stub_dataset",
        model_name="starec_test",
        dataset_yaml=_stub_dataset_yaml(tmp_path / "processed"),
        output_dir=output_dir,
        model_yaml="\n".join(
            [
                "# @package _global_",
                "model:",
                "  name: starec",
                "  backend: deterministic",
                "  candidate_source: random",
                "  backbone_topk: 4",
                "  recall_budget: 3",
                "  has_gt: true",
                "  fix_pos: -1",
                "  shuffle: false",
                "  selected_user_count: -1",
                f"  candidate_cache_dir: {(tmp_path / 'candidate_cache').as_posix()}",
                f"  candidate_file_dir: {(tmp_path / 'candidate_files').as_posix()}",
                "  refresh_candidate_cache: true",
                "  item_text_field: title",
                "  fallback_item_text_field: metadata_text",
                f"  reflection_mode: {reflection_mode}",
                "  prediction_liked_threshold: 1",
                "  api_batch: 2",
                "  async_dispatch: true",
                "  train_init_interactions: 1",
                "  history_min_length: 4",
                "  memory_save_path: starec_memories.jsonl",
                "  sample_log_path: starec_samples.jsonl",
                "  teacher_trace_path: teacher_trace.jsonl",
                "trainer:",
                "  batch_size: 1",
                "  shuffle: false",
                "  max_epochs: 0",
                "  save_inference_results: true",
                "  eval:",
                "    protocol: full",
                "    neg_sampling_num: 0",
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

    assert "recall@3" in result["test"]["metrics"] and "ndcg@3" in result["test"]["metrics"]
    memories = [json.loads(line) for line in (output_dir / "starec_memories.jsonl").read_text(encoding="utf-8").splitlines()]
    sample_rows = [json.loads(line) for line in (output_dir / "starec_samples.jsonl").read_text(encoding="utf-8").splitlines()]
    trace_rows = [json.loads(line) for line in (output_dir / "teacher_trace.jsonl").read_text(encoding="utf-8").splitlines()]

    assert len(memories) == 2
    assert {row["split"] for row in sample_rows} == {"train", "valid", "test"}
    test_rows = [row for row in sample_rows if row["split"] == "test"]
    assert test_rows and all(not row["reflection_triggered"] for row in test_rows)
    assert {row["split"] for row in trace_rows} == {"train"}

    if reflection_mode == "always":
        assert all(len(record["reflection_history"]) == 2 for record in memories)
        assert all(row["reflection_triggered"] for row in sample_rows if row["split"] in {"train", "valid"})
        assert {row["turn_type"] for row in trace_rows} == {"init_memory", "ranking", "reflection"}
    else:
        # In discrepancy-only mode, reflection triggers iff predicted feedback disagrees with actual feedback.
        for row in sample_rows:
            if row["split"] in {"train", "valid"}:
                expected_trigger = row["system_prediction"] != row["actual_feedback"]
                assert row["reflection_triggered"] == expected_trigger


def test_starec_can_load_prewarmed_memories(tmp_path: Path, stub_tables: None) -> None:
    memory_load_path = tmp_path / "loaded_memories.jsonl"
    memory_load_path.write_text(
        "\n".join(
            json.dumps(
                {
                    "user_id": uid,
                    "profile_text": f"User Profile:\n- User ID: {uid}",
                    "current_user_description": f"Loaded profile {uid}",
                    "interaction_history": [],
                    "reflection_history": [],
                }
            )
            for uid in (0, 1)
        ),
        encoding="utf-8",
    )
    output_dir = tmp_path / "outputs"
    config_dir = write_hydra_stub_configs(
        tmp_path,
        dataset_name="stub_dataset",
        model_name="starec_test",
        dataset_yaml=_stub_dataset_yaml(tmp_path / "processed"),
        output_dir=output_dir,
        model_yaml="\n".join(
            [
                "# @package _global_",
                "model:",
                "  name: starec",
                "  backend: deterministic",
                "  candidate_source: random",
                "  backbone_topk: 4",
                "  recall_budget: 3",
                "  has_gt: true",
                "  fix_pos: -1",
                "  shuffle: false",
                "  selected_user_count: -1",
                f"  candidate_cache_dir: {(tmp_path / 'candidate_cache').as_posix()}",
                f"  candidate_file_dir: {(tmp_path / 'candidate_files').as_posix()}",
                "  refresh_candidate_cache: true",
                "  reflection_mode: none",
                "  history_min_length: 4",
                f"  memory_load_path: {memory_load_path.as_posix()}",
                "  skip_warmup_when_memory_loaded: true",
                "  memory_save_path: saved_memories.jsonl",
                "  sample_log_path: samples.jsonl",
                "trainer:",
                "  eval:",
                "    protocol: full",
                "    metrics:",
                "      - name: recall",
                "        ks: [3]",
            ]
        ),
    )

    result = run_experiment(compose_config(config_dir=config_dir))

    assert result["loaded_memory_count"] == 2
    sample_rows = [json.loads(line) for line in (output_dir / "samples.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {row["split"] for row in sample_rows} == {"valid", "test"}
    assert sample_rows[0]["memory_before_ranking"]["current_user_description"].startswith("Loaded profile")
