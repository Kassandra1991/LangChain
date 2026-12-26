import argparse
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.tracers.langchain import wait_for_all_tracers
from langsmith import Client, evaluate
from langsmith.schemas import Example

from create_dataset import sync_dataset
from dataset import DATASET_NAME, EXAMPLES
from evaluators import (
    LLMJudge,
    deterministic_checks,
    memory_checks,
    performance,
    token_counts,
)
from support_graph import build_graph, conversation_config, open_memory_store


def is_pending(inputs):
    return inputs.get("status") == "pending"


def make_target(graph):
    def run_graph(inputs: dict) -> dict:
        if is_pending(inputs):
            raise ValueError("This case is pending.")

        # Keep evaluation data separate from the user's saved customer memory.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "customer_memory.sqlite3"
            store = None
            current_graph = graph
            thread_id = str(uuid4())
            customers = inputs.get("customers", [None] * len(inputs["turns"]))
            start = time.perf_counter()
            transcript = []
            try:
                if any(customer is not None for customer in customers):
                    store = open_memory_store(path)
                    current_graph = build_graph(store=store)

                with get_usage_metadata_callback() as usage:
                    for index, question in enumerate(inputs["turns"]):
                        if index in inputs.get("restart_before", []):
                            if store is not None:
                                store.conn.close()
                                store = open_memory_store(path)
                            current_graph = build_graph(store=store)
                            thread_id = str(uuid4())

                        config = conversation_config(thread_id, customers[index])
                        initial = {"question": question}
                        if index == 0 and inputs.get("initial_history"):
                            initial["history"] = inputs["initial_history"]

                        state = {}
                        route = None
                        for update in current_graph.stream(
                            initial,
                            stream_mode="updates",
                            config=config,
                        ):
                            for node, changes in update.items():
                                state.update(changes)
                                if node != "save_history":
                                    route = node
                        transcript.append(
                            {
                                "question": question,
                                "answer": state.get("answer", ""),
                                "route": route,
                                "customer_id": customers[index],
                            }
                        )

                return {
                    "answer": state.get("answer", ""),
                    "route": route,
                    "context": state.get("context", ""),
                    "customer_preferences": state.get("customer_preferences", {}),
                    "model_history": state.get("model_history", []),
                    "transcript": transcript,
                    "latency_seconds": round(time.perf_counter() - start, 3),
                    **token_counts(usage),
                }
            except Exception as exc:
                return {"error": type(exc).__name__}
            finally:
                if store is not None:
                    store.conn.close()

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
    parser.add_argument(
        "--case",
        action="append",
        choices=[example["inputs"]["case_id"] for example in EXAMPLES],
        help="Run only this evaluation case. Repeat to select multiple cases.",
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
        if args.case and case_id not in args.case:
            continue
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
            evaluators=[deterministic_checks, memory_checks, LLMJudge(), performance],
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
