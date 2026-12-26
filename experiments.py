import argparse
import os
import time
from datetime import datetime, timezone
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.tracers.langchain import wait_for_all_tracers
from langsmith import Client, evaluate
from langsmith.schemas import Example

from create_dataset import sync_dataset
from dataset import DATASET_NAME, EXAMPLES
from evaluators import LLMJudge, deterministic_checks, performance, token_counts
from support_graph import build_graph


def is_pending(inputs):
    return inputs.get("status") == "pending" or len(inputs.get("turns", [])) > 1


def make_target(graph):
    def run_graph(inputs: dict) -> dict:
        if is_pending(inputs):
            raise ValueError("This case is pending until conversation memory is added.")

        start = time.perf_counter()
        state = {}
        route = None
        try:
            with get_usage_metadata_callback() as usage:
                for update in graph.stream(
                    {"question": inputs["turns"][0]},
                    stream_mode="updates",
                ):
                    for node, changes in update.items():
                        state.update(changes)
                        route = node
            return {
                "answer": state.get("answer", ""),
                "route": route,
                "context": state.get("context", ""),
                "latency_seconds": round(time.perf_counter() - start, 3),
                **token_counts(usage),
            }
        except Exception as exc:
            return {"error": type(exc).__name__}

    return run_graph


def local_examples():
    now = datetime.now(timezone.utc)
    return [
        Example(
            id=uuid4(),
            dataset_id=uuid4(),
            inputs=example["inputs"],
            outputs=example["reference_outputs"],
            created_at=now,
        )
        for example in EXAMPLES
    ]


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the customer support graph."
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="Run locally without uploading the experiment to LangSmith.",
    )
    args = parser.parse_args()
    load_dotenv()

    client = None
    local = args.local
    if not local:
        try:
            client = Client()
            sync_dataset(client)
            examples = list(client.list_examples(dataset_name=DATASET_NAME))
        except Exception as exc:
            print(
                f"LangSmith is unavailable ({type(exc).__name__}). "
                "Running the experiment locally."
            )
            local = True

    if local:
        examples = local_examples()

    known_ids = {example["inputs"]["case_id"] for example in EXAMPLES}
    active = []
    for example in examples:
        case_id = example.inputs.get("case_id")
        if case_id not in known_ids:
            print("Skipping an example that is not part of the current evaluation set.")
        elif is_pending(example.inputs):
            print(f"Pending (conversation memory not implemented): {case_id}")
        else:
            active.append(example)

    if not active:
        raise SystemExit("No active evaluation cases found.")

    graph = build_graph()
    try:
        results = evaluate(
            make_target(graph),
            data=active,
            evaluators=[deterministic_checks, LLMJudge(), performance],
            experiment_prefix="support-graph",
            metadata={"model": os.environ["OPENAI_MODEL"]},
            max_concurrency=0,
            client=client if not local else None,
            upload_runs=not local,
        )

        scores = {}
        for row in results:
            inputs = row["example"].inputs
            outputs = row["run"].outputs or {}
            print(f"\nCase: {inputs['case_id']}")
            print(f"Answer: {outputs.get('answer', outputs.get('error', ''))}")
            for result in row["evaluation_results"]["results"]:
                print(f"  {result.key}: {result.score} {result.comment or ''}".rstrip())
                if result.score is not None:
                    scores.setdefault(result.key, []).append(float(result.score))

        print("\nSummary (average across recorded cases):")
        for key, values in scores.items():
            print(f"  {key}: {sum(values) / len(values):.3f}")

        if not local:
            print(f"\nLangSmith experiment: {results.experiment_name}")
            if results.url:
                print(results.url)
    finally:
        wait_for_all_tracers()


if __name__ == "__main__":
    main()
