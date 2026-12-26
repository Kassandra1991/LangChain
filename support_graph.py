import os
import sys
from typing import Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.tracers.langchain import wait_for_all_tracers
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import Field

from rag import prompt as policy_prompt, retrieve_context
from structured_output import SupportRequest
from tools import get_order_status, get_product_price


class GraphSupportRequest(SupportRequest):
    category: Literal["order", "price", "refund", "policy", "other"] = Field(
        description=(
            "order for a specific order; price for product prices; "
            "refund for returns and refunds; policy for other shop policies "
            "such as delivery, warranty, and discounts; other if unclear."
        )
    )
    product: str | None = Field(
        description=(
            "The singular product name mentioned by the customer, "
            "or null if there is none."
        )
    )


class SupportState(TypedDict, total=False):
    question: str
    category: str
    order_id: int | None
    product: str | None
    summary: str
    context: str
    answer: str


def choose_route(state: SupportState) -> str:
    category = state["category"]

    if category == "order":
        if state.get("order_id") is None:
            return "clarification"
        return "orders"
    if category == "price":
        if not state.get("product"):
            return "clarification"
        return "prices"
    if category in ("refund", "policy"):
        return "policies"
    return "clarification"


def build_graph():
    load_dotenv()
    model = ChatOpenAI(model=os.environ["OPENAI_MODEL"])
    classifier = model.with_structured_output(
        GraphSupportRequest, method="json_schema"
    )

    def receive_question(state: SupportState) -> dict:
        question = state["question"].strip()
        if not question:
            raise ValueError("Please enter a customer question.")
        return {"question": question}

    def classify_question(state: SupportState) -> dict:
        result = classifier.invoke(
            [
                {
                    "role": "system",
                    "content": (
                        "Extract the details of the online-shop customer's request. "
                        "Use only information from the customer's message."
                    ),
                },
                {"role": "user", "content": state["question"]},
            ]
        )
        return {
            "category": result.category,
            "order_id": result.order_id,
            "product": result.product.strip() if result.product else None,
            "summary": result.summary,
        }

    def answer_order(state: SupportState) -> dict:
        order_id = state["order_id"]
        status = get_order_status.invoke({"order_id": order_id})
        if status == "Order not found":
            return {
                "context": f"Order {order_id}: {status}",
                "answer": f"Order {order_id} was not found.",
            }
        return {
            "context": f"Order {order_id}: {status}",
            "answer": f"Order {order_id} status: {status}.",
        }

    def answer_price(state: SupportState) -> dict:
        product = state["product"]
        price = get_product_price.invoke({"product": product})
        if price == "Product not found":
            return {
                "context": f"Product {product}: {price}",
                "answer": f"Product '{product}' was not found.",
            }
        return {
            "context": f"Product {product}: {price}",
            "answer": f"Price of {product}: {price}.",
        }

    def answer_policy(state: SupportState) -> dict:
        context = retrieve_context(state["question"])
        chain = policy_prompt | model
        response = chain.invoke(
            {"context": context, "question": state["question"]}
        )
        return {"context": context, "answer": response.text}

    def ask_clarification(state: SupportState) -> dict:
        if state["category"] == "order":
            return {"answer": "What is your order number?"}
        if state["category"] == "price":
            return {"answer": "Which product would you like the price for?"}
        return {
            "answer": (
                "Could you please clarify your question? "
                "I can help with orders, product prices, and shop policies."
            )
        }

    builder = StateGraph(SupportState)
    builder.add_node("receive_question", receive_question)
    builder.add_node("classify_question", classify_question)
    builder.add_node("orders", answer_order)
    builder.add_node("prices", answer_price)
    builder.add_node("policies", answer_policy)
    builder.add_node("clarification", ask_clarification)

    builder.add_edge(START, "receive_question")
    builder.add_edge("receive_question", "classify_question")
    builder.add_conditional_edges(
        "classify_question",
        choose_route,
        {
            "orders": "orders",
            "prices": "prices",
            "policies": "policies",
            "clarification": "clarification",
        },
    )
    builder.add_edge("orders", END)
    builder.add_edge("prices", END)
    builder.add_edge("policies", END)
    builder.add_edge("clarification", END)

    return builder.compile()


def main():
    question = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "Where is order 1001?"
    graph = build_graph()
    state = {"question": question}

    try:
        for update in graph.stream(
            state,
            stream_mode="updates",
            config={"run_name": "Customer Support Graph"},
        ):
            for node, changes in update.items():
                print(f"{node}: {changes}")
                state.update(changes)
        print(f"\nAgent: {state['answer']}")
    finally:
        wait_for_all_tracers()


if __name__ == "__main__":
    main()
