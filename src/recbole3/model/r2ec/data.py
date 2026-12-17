"""R²ec catalog, Gemma prompts and collation adapted from RRec 449a544 (© 2025 YRY, MIT, see __init__.py)."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch

from recbole3.dataset.base import BaseTaskDataset, HISTORY_ITEM_IDS
from recbole3.dataset.utils import ITEM_ID, USER_ID
from recbole3.evaluation.metric import NDCGMetric, RecallMetric, RetrievalEvalData


SPLITS = ("train", "valid", "test")
_CATEGORY_ALIASES = {
    "r2ec_instruments": "Musical_Instruments",
    "r2ec_games": "Video_Games",
    "Musical_Instruments": "Musical_Instruments",
    "Video_Games": "Video_Games",
}


def _normalize_catalog_name(name: str | None) -> str | None:
    if name is None:
        return None
    return _CATEGORY_ALIASES.get(name, name)


# RRec indexes item_info by item_id - 1 and puts padding last.
_PAD = {ITEM_ID: 0, "title": "pad_title", "description": [], "average_rating": 0.0, "rating_number": 0}


def restore_description_order(rows: list[dict], path: Path, dataset: str) -> None:
    """Recover list(set(text)) order using only indices into sorted unique strings."""
    spec = json.loads(path.read_text(encoding="utf-8"))
    if _normalize_catalog_name(spec.get("dataset")) != _normalize_catalog_name(dataset):
        raise ValueError("Description order belongs to a different R²ec catalog.")
    multiple = (row for row in rows if len(row["description"]) > 1)
    for row, order in zip(multiple, spec["order"], strict=True):
        parts = sorted(row["description"])
        if sorted(order) != list(range(len(parts))):
            raise ValueError("Invalid description permutation.")
        row["description"] = [parts[i] for i in order]
    digest = hashlib.sha256(json.dumps([r["description"] for r in rows]).encode()).hexdigest()
    if digest != spec["sha256"]:
        raise ValueError("Description order digest differs from the original catalog.")


def _description_as_list(row: dict) -> list[str]:
    raw = row.get("description_list")
    if raw is not None:
        return list(raw)
    desc = row.get("description")
    if isinstance(desc, (list, tuple, np.ndarray)):
        return list(desc)
    if isinstance(desc, str) and desc:
        return [desc]
    return []


def native_payload(
    data: BaseTaskDataset,
    description_order: str | None = None,
    *,
    history_max_length: int = 20,
    catalog_key: str | None = None,
) -> dict[str, list[dict]]:
    """Restore native IDs and export just the fields consumed by RRec."""
    raw_catalog = data.get_item_table()
    if "author_item_id" in raw_catalog.columns:
        catalog = raw_catalog.sort_values("author_item_id")
        items = catalog.set_index(ITEM_ID)["author_item_id"].to_dict()
    else:
        catalog = raw_catalog.sort_values(ITEM_ID)
        items = {int(item_id): int(item_id) + 1 for item_id in catalog[ITEM_ID].tolist()}
    if list(items.values()) != list(range(1, len(catalog) + 1)):
        raise ValueError("R²ec requires dense native item IDs starting at 1.")

    user_table = data.get_user_table()
    if "author_user_id" in user_table.columns:
        users = user_table.set_index(USER_ID)["author_user_id"].to_dict()
    elif "raw_user_id" in user_table.columns:
        users = user_table.set_index(USER_ID)["raw_user_id"].to_dict()
    else:
        users = {int(uid): uid for uid in user_table[USER_ID].tolist()}

    rows: list[dict] = []
    for raw_row in catalog.to_dict("records"):
        rows.append(
            {
                ITEM_ID: items[raw_row[ITEM_ID]],
                "title": raw_row["title"],
                "description": _description_as_list(raw_row),
                "average_rating": raw_row.get("average_rating", 0.0),
                "rating_number": int(raw_row.get("rating_number", 0)),
            }
        )
    payload = {"item_info": [*rows, _PAD.copy()]}
    if description_order:
        key = catalog_key or getattr(data.config, "category", None) or data.config.name
        restore_description_order(payload["item_info"], Path(description_order).expanduser(), key)
    for split in SPLITS:
        frame = (data.get_train_dataset() if split == "train" else data.get_eval_dataset(split)).frame
        requests = []
        for record in frame.to_dict("records"):
            native_item_id = items[record[ITEM_ID]]
            catalog_title = rows[native_item_id - 1]["title"]
            item_title = record.get("item_title", catalog_title)
            if item_title != catalog_title:
                raise ValueError(f"R²ec {split} target title differs from its catalog entry.")

            full_history = list(record[HISTORY_ITEM_IDS])
            history_slice = full_history[-history_max_length:] if history_max_length else full_history
            history = [items[item] for item in history_slice]

            if "history_item_title" in record:
                raw_titles = list(record["history_item_title"])
                if len(raw_titles) != len(full_history):
                    raise ValueError(f"R²ec {split} history fields differ in length.")
                history_titles = raw_titles[-history_max_length:] if history_max_length else raw_titles
            else:
                history_titles = [rows[hid - 1]["title"] for hid in history]

            history_timestamps = list(record["history_timestamp"])
            history_ratings = list(record["history_rating"])
            if len(history_timestamps) != len(full_history) or len(history_ratings) != len(full_history):
                raise ValueError(f"R²ec {split} history fields differ in length.")
            if history_max_length:
                history_timestamps = history_timestamps[-history_max_length:]
                history_ratings = history_ratings[-history_max_length:]

            requests.append(
                {
                    "interaction_id": int(record["interaction_id"]),
                    "item_title": item_title,
                    "timestamp": record["timestamp"],
                    USER_ID: users[record[USER_ID]],
                    ITEM_ID: native_item_id,
                    "history_item_id": history,
                    "history_item_title": history_titles,
                    "history_timestamp": history_timestamps,
                    "history_rating": history_ratings,
                }
            )
        payload[split] = requests
    return payload


_CATEGORIES = {
    "Video_Games": ("video games", "video game"),
    "Musical_Instruments": ("musical instruments", "musical instrument"),
}


def _age(delta: timedelta) -> str:
    hours, seconds = divmod(delta.seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    minutes += seconds / 60
    if delta.days > 0:
        return f"{delta.days}d {hours + minutes / 60:.1f}h ago"
    if hours:
        return f"{hours}h {minutes:.1f}min ago"
    return f"{minutes:.1f}min ago"


class _Prompter:
    assistant_key = None

    def __init__(self, tokenizer, category, dset=None, input_ids_max_length=512, emb_token="", emb_end_token=""):
        self.tokenizer = tokenizer
        self.category = category
        self.dset = dset
        self.input_ids_max_length = input_ids_max_length
        self.emb_token = emb_token or tokenizer.generation_end
        self.emb_end_token = emb_end_token
        self.plural, self.singular = _CATEGORIES[category]

    def formatting_func(self, example, completions_key=None, return_messages=False, **kwargs):
        messages = [{"role": "user", "content": example["prompt"]}]
        key = completions_key or self.assistant_key
        if key:
            messages.append({"role": "assistant", "content": example[key]})
        if return_messages:
            return messages

        def render():
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=key is None, **kwargs
            )

        text = render()
        # Gemma trims turns. On Games rollouts, Transformers 4.48 can then
        # truncate before the model turn while locating the final message.
        if (
            self.category == "Video_Games"
            and (completions_key or "").startswith("completion_")
            and kwargs.get("continue_final_message")
            and getattr(self.tokenizer, "generation_prompt", None) == "<start_of_turn>model\n"
            and self.tokenizer.generation_prompt not in text
        ):
            stripped = example[key].strip()
            if stripped and stripped != example[key]:
                messages[-1]["content"] = stripped
                return render()
        return text

    def _encode(self, texts, prefix):
        encoded = self.tokenizer(
            texts, add_special_tokens=False, truncation=True, padding=False, max_length=self.input_ids_max_length
        )
        return {f"{prefix}_{name}": encoded[name] for name in ("input_ids", "attention_mask")}

    def _encode_batch(self, batch):
        texts = []
        for i, prompt in enumerate(batch["prompt"]):
            example = {"prompt": prompt}
            if self.assistant_key:
                example[self.assistant_key] = batch[self.assistant_key][i]
            texts.append(self.formatting_func(example, continue_final_message=bool(self.assistant_key)))
        return self._encode(texts, self.prefix)

    def convert_dataset(self, split=None, dset=None, return_messages=False):
        source = self.dset[split] if split is not None else dset
        chats = source.map(self.to_chat_example, keep_in_memory=True)
        if return_messages:
            return chats.map(lambda row: {"messages": self.formatting_func(row, return_messages=True)})
        return chats.map(self._encode_batch, batched=True)


class ItemPrompter(_Prompter):
    prefix = "item"
    assistant_key = "assistant"

    def to_chat_example(self, sequence):
        if "title" in sequence:
            item = sequence
        else:
            item = self.dset["item_info"][sequence["seq_labels"] - 1]
            if sequence["item_title"] != item["title"]:
                raise ValueError("R²ec target title differs from its catalog entry.")
        description = " ".join(reversed(item["description"]))
        words = description.split()
        if len(words) > 100:
            description = " ".join(words[:100]) + "..."
        sequence["prompt"] = (
            f"Summarize key attributes of the following {self.singular} "
            f"inside {self.emb_token} and {self.emb_end_token}.\n\n"
            f"Title: {item['title']}\nUser Rating: {item['average_rating']}\n"
            f"Number of Buyers: {item['rating_number']}\nDescription: {description}"
        )
        sequence["assistant"] = self.emb_token
        return sequence

    to_chat_example_item = to_chat_example


class UserGenPrompter(_Prompter):
    prefix = "user_gen"

    def __init__(
        self, tokenizer, category, dset=None, window_size=10, input_ids_max_length=2048, emb_token="", emb_end_token=""
    ):
        super().__init__(tokenizer, category, dset, input_ids_max_length, emb_token, emb_end_token)
        self.window_size = window_size
        self.user_analyze_prompt = (
            f"Analyze in depth and finally recommend next {self.singular} I might purchase "
            f"inside {self.emb_token} and {self.emb_end_token}.\n"
            f"For example, {self.emb_token}a product{self.emb_end_token}.\n\n"
            f"Below is my historical {self.plural} purchases and ratings (out of 5):"
        )

    def to_chat_example(self, sequence):
        now = datetime.fromtimestamp(sequence["timestamp"] / 1000)
        titles = sequence["history_item_title"][-self.window_size:]
        ratings = sequence["history_rating"][-self.window_size:]
        times = sequence["history_timestamp"][-self.window_size:]
        history = [
            f"{_age(now - datetime.fromtimestamp(time / 1000))}: [{title}] ({rating})"
            for time, title, rating in zip(times, titles, ratings, strict=True)
        ]
        sequence["prompt"] = self.user_analyze_prompt + "\n" + "\n".join(history)
        return sequence


class UserPrompter(UserGenPrompter):
    prefix = "user"
    assistant_key = "completion_0"

    def __init__(
        self, tokenizer, category, dset=None, window_size=10, input_ids_max_length=1024, emb_token="", emb_end_token=""
    ):
        super().__init__(tokenizer, category, dset, window_size, input_ids_max_length, emb_token, emb_end_token)
        self._marker = tokenizer.encode(tokenizer.generation_prompt, add_special_tokens=False)

    def to_chat_example(self, sequence):
        sequence = super().to_chat_example(sequence)
        if isinstance(sequence["profile"], str):
            sequence["profile"] = [sequence["profile"]]
        if not isinstance(sequence["profile"], list) or not sequence["profile"]:
            raise ValueError("Expected one or more R²ec profiles.")
        for i, profile in enumerate(sequence["profile"]):
            if self.emb_token != self.tokenizer.generation_end and self.emb_token not in profile:
                profile += self.emb_token
            sequence[f"completion_{i}"] = profile
        return sequence

    def totensor_multiple(self, element):
        """Tokenize all rollouts for one request before collating request groups."""
        texts = [
            self.formatting_func(element, completions_key=f"completion_{i}", continue_final_message=True)
            for i in range(len(element["profile"]))
        ]
        result = self._encode(texts, "multi_user")
        result["multi_user_completion_range"] = self.find_completion_start_end(result["multi_user_input_ids"])
        return result

    def find_completion_start_end(self, input_ids):
        # With continue_final_message the final turn runs to the end of the sequence.
        width = len(self._marker)
        ranges = []
        for ids in input_ids:
            for start in range(len(ids) - 1, width - 1, -1):
                if ids[start - width:start] == self._marker:
                    ranges.append((start, len(ids)))
                    break
            else:
                raise ValueError("Model turn missing or truncated in R²ec profile.")
        return ranges


def _pad(sequences, value, *, left=False):
    width = max(map(len, sequences))
    result = torch.full((len(sequences), width), value, dtype=torch.long)
    for row, tokens in zip(result, sequences):
        offset = width - len(tokens) if left else 0
        row[offset:offset + len(tokens)] = torch.as_tensor(tokens)
    return result


class RRecDataCollator:
    """Keep the original prompt IDs for vLLM and mask prompt tokens in the policy loss."""

    def __init__(self, tokenizer, return_tensors="pt"):
        if return_tensors != "pt":
            raise ValueError("R²ec requires PyTorch tensors.")
        self.tokenizer = tokenizer

    def __call__(self, examples):
        fields = examples[0]
        batch = {key: [row[key] for row in examples] for key in fields if key.endswith("_id")}
        if "seq_labels" in fields:
            batch["seq_labels"] = torch.tensor([row["seq_labels"] for row in examples], dtype=torch.long)
        if "seq_input_ids" in fields:
            batch["seq_input_ids"] = _pad([row["seq_input_ids"] for row in examples], 0)

        for prefix in ("user_gen", "item", "user"):
            ids, mask = f"{prefix}_input_ids", f"{prefix}_attention_mask"
            if ids not in fields:
                continue
            left = prefix == "user_gen"
            tokens = [row[ids] for row in examples]
            masks = [row[mask] for row in examples]
            if left:
                batch["user_gen_input_ids_no_pad"] = tokens
            batch[ids] = _pad(tokens, self.tokenizer.pad_token_id, left=left)
            batch[mask] = _pad(masks, 0, left=left)

        if "multi_user_input_ids" in fields:
            batch.update(self._rollouts(examples))
        return batch

    torch_call = __call__

    def _rollouts(self, examples):
        # Flatten in request order to preserve each rollout's reward assignment.
        def flatten(name):
            return [value for row in examples for value in row[f"multi_user_{name}"]]

        inputs = _pad(flatten("input_ids"), self.tokenizer.pad_token_id)
        labels = torch.full_like(inputs, -100)
        for tokens, target, span in zip(inputs, labels, flatten("completion_range"), strict=True):
            if span is not None:
                start, end = span
                target[start:end] = tokens[start:end]
        return {
            "multi_user_input_ids": inputs,
            "multi_user_attention_mask": _pad(flatten("attention_mask"), 0),
            "multi_user_labels": labels,
        }


def score_predictions(path: Path, payload: dict[str, list[dict]]) -> dict[str, float]:
    """Score native JSONL or a cached JSON array in test request order."""
    test = payload["test"]
    catalog = {row[ITEM_ID] for row in payload["item_info"]} - {0}
    rankings = []
    with path.open(encoding="utf-8") as source:
        records = json.load(source) if path.suffix == ".json" else map(json.loads, source)
        for result, row in zip(records, test, strict=True):
            target = result.get("target_item_id", result.get("label"))
            if result["interaction_id"] != row["interaction_id"] or target != row[ITEM_ID]:
                raise ValueError("R²ec prediction order or target does not match the test split.")
            choices = result.get("top20_item_ids", result.get("ranking", []))
            if len(choices) != 20 or len(set(choices)) != 20 or not set(choices) <= catalog:
                raise ValueError("Expected 20 distinct native item IDs from the R²ec catalog.")
            if set(choices).intersection(row["history_item_id"]):
                raise ValueError("A predicted item violates the R²ec history mask.")
            rank = choices.index(row[ITEM_ID]) + 1 if row[ITEM_ID] in choices else None
            if result.get("rank", rank) != rank:
                raise ValueError("Stored target rank differs from the ranking.")
            rankings.append(choices)
    targets = np.asarray([[row[ITEM_ID]] for row in test])
    data = RetrievalEvalData(np.asarray(rankings), targets, np.ones_like(targets, dtype=bool))
    return RecallMetric((5, 10)).compute(data) | NDCGMetric((5, 10)).compute(data)
