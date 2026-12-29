import json
import csv
import re
import time
import base64
import mimetypes
from pathlib import Path
from openai import OpenAI
import sys

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

# ================= Configuration =================

ROOT = Path(__file__).resolve().parent

# Directory containing the images referenced by question.json
IMAGE_DIR = ROOT / "image"

client = OpenAI(
    api_key="",
    base_url="",
    timeout=180,
    max_retries=2
)

# Models to be tested (qwen3.5-27b, o3-2025-04-16, claude-opus-4-5-20251101, gpt-5-2025-08-07)
MODELS = [
    ""
]

# Evaluation model
JUDGE_MODEL = "gpt-6.3-astra"

# Judge answers with LLM (False: only generate answers)
ENABLE_EVALUATION = True

# Explicit temperature for models that accept it; omitted for judge/reasoning models.
# Set to None to always send temperature (only if the gateway allows it).
TEMPERATURE = 0.5

# Judge call should be deterministic and some reasoning models reject temperature.
JUDGE_TEMPERATURE = None

# Dataset file used for this run
DATASET_FILE = "question.json"

# Number of repetitions
REPEAT = 3


# ================= Image Processing =================

def build_content(question, images=None):
    if not images:
        return question

    content = [
        {"type": "text", "text": question}
    ]

    for image_path in images:

        path = Path(image_path)
        if not path.is_absolute():
            path = IMAGE_DIR / path

        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")

        mime = mimetypes.guess_type(path)[0]

        if not mime or not mime.startswith("image/"):
            raise ValueError(f"Invalid image: {path}")

        encoded = base64.b64encode(
            path.read_bytes()
        ).decode("utf-8")

        content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:{mime};base64,{encoded}"
            }
        })

    return content


# ================= Model Request =================

def ask_model(model, system_prompt, question, images=None, temperature=None):
    content = build_content(question, images)

    kwargs = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": content
            },
        ]
    }

    # Only send temperature when it is explicitly requested; reasoning models
    # (and some gateways) reject an explicit temperature value.
    if temperature is not None:
        kwargs["temperature"] = temperature

    response = client.chat.completions.create(**kwargs)

    message = response.choices[0].message
    # reasoning models may return only reasoning content and no visible text
    answer = message.content or ""

    return answer


# ================= LLM Evaluation =================

def evaluate(task, system_prompt, model_answer):
    judge_prompt = """
You are an independent evaluator for an LLM benchmark.

Evaluate the candidate answer against the reference answer

Reason formatting rules:

For correct predictions:
- Classification: "Predicted label matches reference."
- JSON tasks: "Predicted JSON matches reference."

For incorrect predictions:
- Use the format:
  "Predicted [predicted answer], expected [reference answer]."
- For JSON tasks, identify the specific incorrect field
  or operation.
- If multiple essential errors exist, list them concisely.
- Do not provide additional explanations or analysis.

Examples:

{"score": 1, "reason": "Predicted label matches reference."}

{"score": 0, "reason": "Predicted Phase separation succeed, expected Phase separation unfinished."}

{"score": 1, "reason": "Predicted JSON matches reference."}

{"score": 0, "reason": "Predicted LiquidAdd for HCl quench, expected SolventAdd."}

{"score": 0, "reason": "Predicted 0, expected 1."}

Return only a valid JSON object containing "score"
and "reason". Do not include Markdown or additional text.

Score 1 means correct.
Score 0 means incorrect.
"""

    evaluation_input = json.dumps({
        "system_prompt": system_prompt,
        "question": task["question"],
        "reference_answer": task["correct_answer"],
        "candidate_answer": model_answer
    }, ensure_ascii=False, indent=2)

    result, _ = ask_model(
        JUDGE_MODEL,
        judge_prompt,
        evaluation_input,
        task.get("images", []),
        temperature=JUDGE_TEMPERATURE
    )

    result = result.strip()

    # Remove Markdown code fences (``` or ```json) around the JSON payload
    if result.startswith("```"):
        lines = result.splitlines()
        lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        result = "\n".join(lines).strip()

    # Fall back to extracting the first JSON object if the judge added prose
    try:
        payload = json.loads(result)
    except json.JSONDecodeError:
        match = re.search(r"\{.*}", result, re.DOTALL)
        if not match:
            raise
        payload = json.loads(match.group(0))

    raw_score = payload["score"]
    if isinstance(raw_score, bool) or not isinstance(raw_score, (int, str)):
        raise ValueError("Invalid score type")
    if isinstance(raw_score, str):
        raw_score = raw_score.strip()
        if raw_score not in ("0", "1"):
            raise ValueError("Invalid score")
        raw_score = int(raw_score)

    if raw_score not in (0, 1):
        raise ValueError("Invalid score")

    return raw_score, payload["reason"]


# ================= Benchmark =================

def load_dataset(path):
    # strict UTF-8 first; fall back to GBK for legacy cp936-encoded files
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        print(f"{path.name} is not valid UTF-8, decoding as GBK")
        # surrogateescape keeps undecodable bytes recoverable instead of aborting
        text = raw.decode("gbk", errors="surrogateescape")

    # A file may contain several JSON documents back to back; parse them all.
    decoder = json.JSONDecoder()
    idx = 0
    length = len(text)
    entries = []
    while idx < length:
        while idx < length and text[idx].isspace():
            idx += 1
        if idx >= length:
            break
        obj, end = decoder.raw_decode(text, idx)
        if isinstance(obj, list):
            entries.extend(obj)
        else:
            entries.append(obj)
        idx = end

    return entries


def benchmark():
    dataset = load_dataset(ROOT / DATASET_FILE)

    # Accept both a single task object and a list of tasks
    if isinstance(dataset, dict):
        dataset = [dataset]

    # The shared system prompt and question are taken from the dataset itself
    # (the first entry that carries them) instead of being read per task.
    if not dataset:
        raise ValueError("dataset is empty")

    system_prompt = None
    for entry in dataset:
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid task in dataset: {entry!r}")
        if "system_prompt" in entry:
            system_prompt = entry["system_prompt"]
            break

    if not system_prompt:
        raise ValueError("no 'system_prompt' found in dataset")

    # A shared question is optional; when absent every task keeps its own.
    shared_question = None
    for entry in dataset:
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid task in dataset: {entry!r}")
        if "question" in entry and "id" not in entry:
            shared_question = entry["question"]
            break

    # Entries without id are pure configuration blocks, not tasks
    tasks = [
        entry for entry in dataset
        if "id" in entry
    ]

    if not tasks:
        raise ValueError("dataset contains no tasks")

    # Normalize typographic dashes left over from the source file.
    # Curly quotes are left intact: turning them into ASCII quotes would create
    # ambiguous quoting in questions later embedded as JSON for the judge.
    def normalize(text):
        return (
            text
            .replace("\u2013", "-")
            .replace("\u2014", "-")
        )

    system_prompt = normalize(system_prompt)
    if shared_question:
        shared_question = normalize(shared_question)

    for task in tasks:
        if "question" not in task and not shared_question:
            raise ValueError(f"Task has no 'question': {task!r}")

        # Keep the per-task copy harmless but warn when it diverges
        if task.get("system_prompt", system_prompt) != system_prompt:
            print(
                f"Warning: {task['id']} has its own system_prompt, "
                f"the shared dataset prompt is used instead"
            )

        # The shared question, when present, overrides the per-task copy
        if shared_question:
            if task.get("question") and task["question"] != shared_question:
                print(
                    f"Warning: {task['id']} has its own question, "
                    f"the shared dataset question is used instead"
                )
            task["question"] = shared_question

        for key, value in task.items():
            if isinstance(value, str):
                task[key] = normalize(value)

    fields = [
        "model",
        "question_id",
        "run",
        "question",
        "correct_answer",
        "model_answer",
        "score",
        "reason",
        "status",
        "error"
    ]

    with open(
            ROOT / "results.csv",
            "w",
            newline="",
            encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for model in MODELS:

            scores = []
            generated = 0

            for task in tasks:

                for run in range(1, REPEAT + 1):

                    print(f"\n{model} | {task['id']} | Run {run}")

                    row = {
                        "model": model,
                        "question_id": task["id"],
                        "run": run,
                        "question": task["question"],
                        "correct_answer": task["correct_answer"],
                        "status": "success"
                    }

                    try:
                        answer, elapsed = ask_model(
                            model,
                            system_prompt,
                            task["question"],
                            task.get("images", []),
                            temperature=TEMPERATURE
                        )

                        row["model_answer"] = answer

                        if not answer.strip():
                            # reasoning-only or refused response: flag instead of scoring it
                            row["status"] = "empty_answer"
                            row["error"] = "model returned an empty answer"
                        else:
                            generated += 1

                        print("Answer:", answer)
                        print(f"Elapsed: {elapsed}s")

                    except Exception as e:
                        row["status"] = "generation_error"
                        row["error"] = str(e)

                    else:
                        if row["status"] == "success":
                            if not ENABLE_EVALUATION:
                                # Answer generated, scoring temporarily disabled
                                print("Evaluation skipped (answer only)")

                            else:
                                try:
                                    score, reason = evaluate(task, system_prompt, answer)

                                    row["score"] = score
                                    row["reason"] = reason

                                    scores.append(score)

                                    print("Score:", score)
                                    print("Reason:", reason)

                                except Exception as e:
                                    row["status"] = "evaluation_error"
                                    row["error"] = str(e)
                        else:
                            # empty answer: nothing to evaluate
                            print("Evaluation skipped (empty answer)")

                    if row.get("error"):
                        print("Error:", row["error"])

                    writer.writerow(row)
                    f.flush()

            total = len(tasks) * REPEAT

            accuracy = (
                sum(scores) / len(scores) * 100
                if scores else None
            )

            print(f"\n===== {model} Summary =====")
            print(f"Total tests: {total}")
            print(f"Answers generated: {generated}")
            print(f"Failed tests: {total - generated}")

            if not ENABLE_EVALUATION:
                print("Accuracy: N/A (evaluation disabled)")
                continue

            print(f"Evaluated: {len(scores)}")
            print(f"Correct: {sum(scores)}")

            if accuracy is not None:
                print(f"Accuracy: {accuracy:.2f}%")
                print(
                    f"Accuracy over all tests (unevaluated counted as incorrect): "
                    f"{sum(scores) / total * 100:.2f}%"
                )
            else:
                print("Accuracy: N/A")


if __name__ == "__main__":
    benchmark()
