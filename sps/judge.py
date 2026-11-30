import hashlib
import json
import os
import time
from pathlib import Path

from openai import NotFoundError, OpenAI

from .io import read_json, write_json
from .prompts import candidate_annotation_prompt


_BATCH_ENDPOINT = "/v1/responses"
_BATCH_MAX_REQUESTS = 50_000
_BATCH_MAX_BYTES = 200_000_000
_BATCH_TERMINAL = {"completed", "failed", "expired", "cancelled"}

_LABELS = {
    "validity": ["valid", "minor_issue", "invalid"],
    "local_progress": ["substantial", "moderate", "minimal", "harmful"],
    "label": ["positive", "neutral", "negative"],
}
_ANNOTATION_FIELDS = {
    "candidate_index": {"type": "integer"},
    **{name: {"type": "string", "enum": values} for name, values in _LABELS.items()},
    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    "justification": {"type": "string"},
}
_ANNOTATION_FORMAT = {
    "type": "json_schema",
    "name": "candidate_annotations",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "annotations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": _ANNOTATION_FIELDS,
                    "required": list(_ANNOTATION_FIELDS),
                    "additionalProperties": False,
                },
            },
        },
        "required": ["annotations"],
        "additionalProperties": False,
    },
}


def _parse_annotations(text: str, num_candidates: int) -> list[dict]:
    obj = json.loads(text)
    annotations = obj.get("annotations") if isinstance(obj, dict) else None
    if not isinstance(annotations, list):
        raise ValueError("Judge response must contain an annotations array")
    by_index = {}
    for annotation in annotations:
        if not isinstance(annotation, dict) or annotation.keys() != _ANNOTATION_FIELDS.keys():
            raise ValueError("Judge annotation has unexpected fields")
        index = annotation["candidate_index"]
        if type(index) is not int or not 0 <= index < num_candidates or index in by_index:
            raise ValueError(f"Unexpected or duplicate judge candidate_index: {index!r}")
        for name, values in _LABELS.items():
            if annotation[name] not in values:
                raise ValueError(f"Invalid judge {name} for candidate {index}: {annotation[name]!r}")
        confidence = annotation["confidence"]
        justification = annotation["justification"]
        if type(confidence) not in (int, float) or not 0 <= confidence <= 1:
            raise ValueError(f"Invalid judge confidence for candidate {index}: {confidence!r}")
        if not isinstance(justification, str) or not justification.strip():
            raise ValueError(f"Missing judge justification for candidate {index}")
        by_index[index] = {
            **{name: annotation[name] for name in _LABELS},
            "confidence": float(confidence),
            "justification": justification.strip(),
        }
    if len(by_index) != num_candidates:
        missing = sorted(set(range(num_candidates)) - by_index.keys())
        raise ValueError(f"Judge omitted candidate indices: {missing}")
    return [by_index[index] for index in range(num_candidates)]


class CandidateJudge:
    def __init__(self, model: str = "gpt-5.6", reasoning_effort: str = "medium"):
        self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        self.model = model
        self.reasoning_effort = reasoning_effort

    def _request(self, problem: str, prefix: str, candidates: list[str]) -> dict:
        return {
            "model": self.model,
            "input": candidate_annotation_prompt(problem, prefix, candidates),
            "reasoning": {"effort": self.reasoning_effort},
            "text": {"format": _ANNOTATION_FORMAT},
        }

    def annotate(self, problem: str, prefix: str, candidates: list[str]) -> list[dict]:
        if not candidates:
            return []
        response = self.client.responses.create(**self._request(problem, prefix, candidates))
        if response.status != "completed":
            raise ValueError(f"Judge response {response.id} has status {response.status}")
        return _parse_annotations(response.output_text, len(candidates))

    def _batch_chunks(self, groups: list[tuple[str, str, list[str]]]):
        requests = {}
        size = 0
        for index, group in enumerate(groups):
            key = str(index)
            line = (json.dumps({
                "custom_id": key,
                "method": "POST",
                "url": _BATCH_ENDPOINT,
                "body": self._request(*group),
            }, ensure_ascii=False) + "\n").encode("utf-8")
            if len(line) > _BATCH_MAX_BYTES:
                raise ValueError(f"Judge group {key} exceeds the Batch API file size limit")
            if len(requests) == _BATCH_MAX_REQUESTS or size + len(line) > _BATCH_MAX_BYTES:
                yield requests
                requests = {}
                size = 0
            requests[key] = line
            size += len(line)
        if requests:
            yield requests

    def _wait_for_batch(self, batch_id: str):
        last_status = None
        while True:
            batch = self.client.batches.retrieve(batch_id)
            if batch.status != last_status:
                print(f"Judge batch {batch_id}: {batch.status}", flush=True)
                last_status = batch.status
            if batch.status in _BATCH_TERMINAL:
                return batch
            time.sleep(30)

    def _collect_batch(self, batch, pending: dict[str, bytes], groups, results: dict):
        errors = []
        if not batch.output_file_id:
            return errors
        output = self.client.files.content(batch.output_file_id).text
        seen = set()
        for line in output.split("\n"):
            if not line.strip():
                continue
            item = json.loads(line)
            key = item["custom_id"]
            if key not in pending or key in seen:
                raise ValueError(f"Unexpected or duplicate custom_id {key!r} in batch {batch.id}")
            seen.add(key)
            response = item.get("response") or {}
            body = response.get("body") or {}
            try:
                error = item.get("error") or body.get("error") or body.get("incomplete_details")
                if error or response.get("status_code") != 200 or body.get("status") != "completed":
                    raise ValueError(error or f"HTTP {response.get('status_code')}, response status {body.get('status')}")
                text = "".join(
                    part["text"]
                    for message in body["output"] if message["type"] == "message"
                    for part in message["content"] if part["type"] == "output_text"
                )
                results[key] = _parse_annotations(text, len(groups[int(key)][2]))
            except (KeyError, TypeError, ValueError) as exc:
                errors.append(f"group {key}: {exc}")
        for key in seen.intersection(results):
            del pending[key]
        return errors

    def annotate_batch(self, groups: list[tuple[str, str, list[str]]], checkpoint_dir: Path) -> list[list[dict]]:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        results = {}
        for requests in self._batch_chunks(groups):
            digest = hashlib.sha256()
            for line in requests.values():
                digest.update(line)
            checkpoint = checkpoint_dir / f"{digest.hexdigest()}.json"
            batch_ids = read_json(checkpoint)["batch_ids"] if checkpoint.exists() else []
            # Replay previous jobs to keep successful groups after an interruption or API failure.
            for batch_id in batch_ids:
                try:
                    self._collect_batch(self._wait_for_batch(batch_id), requests, groups, results)
                except NotFoundError:
                    # Old jobs or their output files can expire.
                    continue
            if not requests:
                continue
            file = self.client.files.create(
                file=("judge_requests.jsonl", b"".join(requests.values())),
                purpose="batch",
            )
            submitted = self.client.batches.create(
                input_file_id=file.id, endpoint=_BATCH_ENDPOINT, completion_window="24h",
            )
            temporary = checkpoint.with_suffix(".tmp")
            write_json(temporary, {"batch_ids": [*batch_ids, submitted.id]})
            temporary.replace(checkpoint)
            batch = self._wait_for_batch(submitted.id)
            errors = self._collect_batch(batch, requests, groups, results)
            if requests:
                detail = " | ".join(errors[:3]) or str(batch.errors or "missing results")
                raise RuntimeError(
                    f"Judge batch {batch.id} {batch.status}: {len(requests)} groups have no valid annotation. "
                    f"Error file: {batch.error_file_id}. {detail}. Rerun with --annotate-only to retry."
                )
        return [results[str(index)] for index in range(len(groups))]
