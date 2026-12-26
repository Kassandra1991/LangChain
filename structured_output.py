import os
from typing import Literal

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


class SupportRequest(BaseModel):
    category: Literal["order", "price", "refund", "other"] = Field(
        description="The category of the customer's request."
    )
    order_id: int | None = Field(
        description="The order number from the message, or null if there is none."
    )
    summary: str = Field(
        description="A one-sentence summary of the customer's request."
    )


def main():
    load_dotenv()

    model = ChatOpenAI(model=os.environ["OPENAI_MODEL"])
    classifier = model.with_structured_output(SupportRequest, method="json_schema")

    questions = [
        "Where is order 1001?",
        "How much is a laptop?",
    ]

    for question in questions:
        result = classifier.invoke(
            [
                {
                    "role": "system",
                    "content": (
                        "Extract the details of the online-shop customer's request. "
                        "Use only information from the customer's message."
                    ),
                },
                {"role": "user", "content": question},
            ]
        )

        print(f"Customer: {question}")
        print(f"category: {result.category}")
        print(f"order_id: {result.order_id}")
        print(f"summary: {result.summary}")
        print()


if __name__ == "__main__":
    main()
