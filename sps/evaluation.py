import json
import re
from collections import Counter
from math import comb

from .prompts import benchmark_name


def extract_boxed(text: str) -> str:
    answer = ""
    for start in re.finditer(r"\\boxed\s*\{", text):
        depth = 1
        for token in re.finditer(r"\\[{}]|[{}]", text[start.end():]):
            if token.group() == "{":
                depth += 1
            elif token.group() == "}":
                depth -= 1
            if depth == 0:
                answer = text[start.end(): start.end() + token.start()].strip()
                break
    return answer


def extract_json_answer(text: str) -> str:
    for raw in reversed(re.findall(r"\{[^{}]*\}", text, re.DOTALL)):
        try:
            answer = json.loads(raw).get("answer")
        except json.JSONDecodeError:
            continue
        if isinstance(answer, str) and answer.strip():
            return answer.strip()
    return ""


def extract_code(text: str) -> str:
    final_text = text.rsplit("</think>", 1)[-1]
    for fence in (r"```(?:python)?[ \t]*\r?\n(.*?)```", r"`python\s*(.*?)`"):
        matches = re.findall(fence, final_text, re.DOTALL | re.IGNORECASE)
        if matches:
            return matches[-1].strip()
    return final_text.strip()


def normalize_answer(value: str) -> str:
    return re.sub(r"\s+", "", str(value)).lower()


def final_answer(record: dict, response: str) -> str:
    benchmark = benchmark_name(record)
    if benchmark == "livecodebench":
        raise ValueError("LiveCodeBench uses external grader results, not text answers")
    text = response.rsplit("</think>", 1)[-1]
    return normalize_answer(extract_json_answer(text) if benchmark != "math" else extract_boxed(text))


def reference_answer(record: dict) -> str:
    for key in ("reference_answer", "ref_answer", "answer"):
        value = record.get(key)
        if value is not None and (answer := normalize_answer(value)):
            return answer
    raise ValueError("Missing reference answer (expected reference_answer, ref_answer, or answer)")


def score_response(record: dict, response: str) -> bool:
    expected = reference_answer(record)
    return final_answer(record, response) == expected


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    if not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("Expected 1 <= k <= n and 0 <= c <= n")
    return 1.0 - comb(n - c, k) / comb(n, k)


def mean_subset_diversity(answers: list[str], k: int = 4) -> float:
    """Exactly average distinct answers / k over every k-subset, without enumeration."""
    n = len(answers)
    if not 1 <= k <= n:
        raise ValueError("Expected 1 <= k <= the number of answers")
    # Each distinct nonempty answer contributes if at least one of its f occurrences is drawn.
    counts = Counter(answer for answer in answers if answer)
    return sum(unbiased_pass_at_k(n, f, k) for f in counts.values()) / k
