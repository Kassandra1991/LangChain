from dotenv import load_dotenv
from langsmith import Client

from dataset import DATASET_NAME, EXAMPLES


def find_existing(existing, example):
    inputs = example["inputs"]
    for old in existing:
        if old.inputs.get("case_id") == inputs["case_id"]:
            return old

    # Migrate examples from the original single-question dataset.
    if len(inputs["turns"]) == 1:
        for old in existing:
            if (
                "case_id" not in old.inputs
                and old.inputs.get("question") == inputs["turns"][0]
            ):
                return old
    return None


def sync_dataset(client):
    if not client.has_dataset(dataset_name=DATASET_NAME):
        client.create_dataset(
            dataset_name=DATASET_NAME,
            description="Testing our customer support agent",
        )

    existing = list(client.list_examples(dataset_name=DATASET_NAME))
    new_examples = []
    updated = 0

    for example in EXAMPLES:
        old = find_existing(existing, example)
        if old is None:
            new_examples.append(example)
        elif (
            old.inputs != example["inputs"]
            or old.outputs != example["reference_outputs"]
        ):
            client.update_example(
                old.id,
                inputs=example["inputs"],
                outputs=example["reference_outputs"],
            )
            updated += 1

    if new_examples:
        client.create_examples(dataset_name=DATASET_NAME, examples=new_examples)

    print(
        f"Dataset {DATASET_NAME}: {len(new_examples)} added, "
        f"{updated} updated."
    )


if __name__ == "__main__":
    load_dotenv()
    sync_dataset(Client())
