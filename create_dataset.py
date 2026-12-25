from dotenv import load_dotenv
from langsmith import Client


load_dotenv()


client = Client()


dataset_name = "customer-support-evaluation"


if not client.has_dataset(dataset_name=dataset_name):


    client.create_dataset(
        dataset_name=dataset_name,
        description="Testing our customer support agent"
    )


    examples = [
        {
            "inputs": {"question": "Where is order 1001?"},
            "reference_outputs": {"answer": "Shipped"}
        },
        {
            "inputs": {"question": "What is the status of order 1002?"},
            "reference_outputs": {"answer": "Processing"}
        },
        {
            "inputs": {"question": "Where is order 1003?"},
            "reference_outputs": {"answer": "Delivered"}
        },
        {
            "inputs": {"question": "How much is a laptop?"},
            "reference_outputs": {"answer": "799"}
        },
        {
            "inputs": {"question": "How much is a phone?"},
            "reference_outputs": {"answer": "499"}
        },
        {
            "inputs": {"question": "How much are headphones?"},
            "reference_outputs": {"answer": "89"}
        }
    ]


    client.create_examples(
        dataset_name=dataset_name,
        examples=examples
    )


    print("Dataset created successfully!")


else:
    print("Dataset already exists.")