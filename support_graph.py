import argparse
import json
import os
import re
import sqlite3
from pathlib import Path
from uuid import uuid4
from typing import Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.runnables import RunnableConfig
from langchain_core.tracers.langchain import wait_for_all_tracers
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.sqlite import SqliteStore
from pydantic import BaseModel, Field

from rag import prompt as policy_prompt, retrieve_context
from structured_output import SupportRequest
from tools import get_order_status, get_product_price


HISTORY_WINDOW = 10
MEMORY_PATH = Path(__file__).parent / ".local" / "customer_memory.sqlite3"


class CustomerPreference(BaseModel):
    topic: Literal[
        "notification_preference",
        "language_preference",
        "communication_style",
        "favorite_product",
    ]
    value: str = Field(description="The customer's explicitly stated preference.")


class GraphSupportRequest(SupportRequest):
    category: Literal["order", "price", "refund", "policy", "preference", "other"] = Field(
        description=(
            "order for a specific order; price for product prices; "
            "refund for returns and refunds; policy for other shop policies "
            "such as delivery, warranty, and discounts; preference for saving or "
            "recalling customer preferences; other if unclear."
        )
    )
    product: str | None = Field(
        description=(
            "The singular product name mentioned by the customer, "
            "or null if there is none."
        )
    )
    standalone_question: str = Field(
        description=(
            "The current customer question rewritten as a complete question, "
            "resolving references using the conversation history when needed."
        )
    )
    new_preferences: list[CustomerPreference] = Field(
        description=(
            "Long-term preferences explicitly stated in the current customer message. "
            "Return an empty list if there are none. Do not infer preferences."
        )
    )


class SupportState(TypedDict, total=False):
    customer_id: str | None
    question: str
    standalone_question: str
    category: str
    order_id: int | None
    product: str | None
    summary: str
    context: str
    answer: str
    history: list[dict[str, str]]
    model_history: list[dict[str, str]]
    customer_preferences: dict[str, str]
    saved_preferences: dict[str, str]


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
    if category == "preference":
        return "preferences"
    return "clarification"


def validate_customer_id(customer_id: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", customer_id):
        raise ValueError(
            "Customer ID must contain 1 to 64 letters, numbers, underscores, or hyphens."
        )
    return customer_id


def open_memory_store(path: Path = MEMORY_PATH) -> SqliteStore:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(
        str(path), check_same_thread=False, isolation_level=None
    )
    store = SqliteStore(connection)
    store.setup()
    return store


def build_graph(store: BaseStore | None = None):
    load_dotenv()
    model = ChatOpenAI(model=os.environ["OPENAI_MODEL"])
    classifier = model.with_structured_output(
        GraphSupportRequest, method="json_schema"
    )

    def receive_question(state: SupportState, config: RunnableConfig) -> dict:
        question = state["question"].strip()
        if not question:
            raise ValueError("Please enter a customer question.")

        customer_id = config.get("configurable", {}).get("customer_id")
        if customer_id is not None:
            validate_customer_id(customer_id)
        if state.get("history") and state.get("customer_id") != customer_id:
            raise ValueError("This conversation belongs to a different customer.")

        preferences = {}
        if store is not None and customer_id is not None:
            item = store.get(("customers", customer_id), "preferences")
            if item is not None:
                preferences = dict(item.value)

        # Clear the previous turn while keeping the conversation history.
        return {
            "customer_id": customer_id,
            "customer_preferences": preferences,
            "saved_preferences": {},
            "model_history": [],
            "question": question,
            "standalone_question": "",
            "category": "other",
            "order_id": None,
            "product": None,
            "summary": "",
            "context": "",
            "answer": "",
        }

    def classify_question(state: SupportState) -> dict:
        history = state.get("history", [])[-HISTORY_WINDOW:]
        result = classifier.invoke(
            [
                {
                    "role": "system",
                    "content": (
                        "Extract the details of the online-shop customer's current request. "
                        "Use the conversation history only to understand follow-up "
                        "questions, pronouns, and replies to clarification questions. "
                        "Do not carry an order or product into an unrelated new request. "
                        "Do not invent information. Rewrite the current request as a "
                        "standalone question. If the customer asks about a general "
                        "shop policy without referring to a previous order, keep it general. "
                        "Extract only long-term customer preferences explicitly stated "
                        "in the current message. Use category preference when the "
                        "customer only wants to save or recall personal preferences. "
                        "If the customer also asks another question, route that question "
                        "normally while still extracting any new preferences."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "conversation_history": history,
                            "saved_customer_preferences": state.get(
                                "customer_preferences", {}
                            ),
                            "current_message": state["question"],
                        },
                        ensure_ascii=False,
                    ),
                },
            ]
        )
        preferences = dict(state.get("customer_preferences", {}))
        saved = {}
        customer_id = state.get("customer_id")
        if result.new_preferences and store is not None and customer_id is not None:
            saved = {
                preference.topic: preference.value.strip()
                for preference in result.new_preferences
                if preference.value.strip()
            }
            if saved:
                preferences.update(saved)
                store.put(
                    ("customers", customer_id),
                    "preferences",
                    preferences,
                )

        return {
            "model_history": history,
            "customer_preferences": preferences,
            "saved_preferences": saved,
            "standalone_question": result.standalone_question,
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
        question = state["standalone_question"] or state["question"]
        context = retrieve_context(question)
        messages = policy_prompt.invoke(
            {"context": context, "question": question}
        ).to_messages()
        preferences = state.get("customer_preferences", {})
        if preferences:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Use these saved customer preferences when they are relevant "
                        "to the current question. They may affect language and "
                        "communication style, but shop policy facts must come only "
                        "from the shop documents. Do not claim to send notifications.\n"
                        + json.dumps(preferences, ensure_ascii=False)
                    ),
                }
            )
        response = model.invoke(messages)
        return {"context": context, "answer": response.text}

    def answer_preference(state: SupportState) -> dict:
        if store is None or state.get("customer_id") is None:
            return {
                "answer": (
                    "Long-term memory is disabled. Start the chat with "
                    "--customer followed by a customer ID to save preferences."
                )
            }

        preferences = state.get("customer_preferences", {})
        if not preferences:
            return {"answer": "I don't have any saved preferences for you."}

        details = "; ".join(
            f"{topic.replace('_', ' ')}: {value.rstrip('.')}"
            for topic, value in sorted(preferences.items())
        )
        if state.get("saved_preferences"):
            return {"answer": f"I've saved your preferences. {details}."}
        return {"answer": f"Your saved preferences: {details}."}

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

    def save_history(state: SupportState) -> dict:
        history = list(state.get("history", []))
        history.extend(
            [
                {"role": "user", "content": state["question"]},
                {"role": "assistant", "content": state["answer"]},
            ]
        )
        return {"history": history}

    builder = StateGraph(SupportState)
    builder.add_node("receive_question", receive_question)
    builder.add_node("classify_question", classify_question)
    builder.add_node("orders", answer_order)
    builder.add_node("prices", answer_price)
    builder.add_node("policies", answer_policy)
    builder.add_node("clarification", ask_clarification)
    builder.add_node("preferences", answer_preference)
    builder.add_node("save_history", save_history)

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
            "preferences": "preferences",
        },
    )
    builder.add_edge("orders", "save_history")
    builder.add_edge("prices", "save_history")
    builder.add_edge("policies", "save_history")
    builder.add_edge("clarification", "save_history")
    builder.add_edge("preferences", "save_history")

    builder.add_edge("save_history", END)

    return builder.compile(checkpointer=InMemorySaver(), store=store)


def conversation_config(
    thread_id: str, customer_id: str | None = None
) -> dict:
    configurable = {
        # Keep conversations separate even if two customers use the same thread ID.
        "thread_id": json.dumps([customer_id, thread_id]),
    }
    if customer_id is not None:
        configurable["customer_id"] = validate_customer_id(customer_id)
    return {
        "configurable": configurable,
        "run_name": "Customer Support Graph",
    }


def run_turn(
    graph, question: str, thread_id: str, customer_id: str | None = None
):
    state = {}
    for update in graph.stream(
        {"question": question},
        stream_mode="updates",
        config=conversation_config(thread_id, customer_id),
    ):
        for node, changes in update.items():
            if node != "save_history":
                print(f"{node}: {changes}")
            state.update(changes)
    print(f"\nAgent: {state['answer']}")


def main():
    parser = argparse.ArgumentParser(
        description="Chat with the customer support graph."
    )
    parser.add_argument(
        "--customer",
        help="Demo customer ID for persistent preferences, for example alice.",
    )
    parser.add_argument("question", nargs="*", help="Ask a single question.")
    args = parser.parse_args()

    customer_id = args.customer
    if customer_id is not None:
        try:
            validate_customer_id(customer_id)
        except ValueError as exc:
            parser.error(str(exc))

    load_dotenv()
    store = open_memory_store() if customer_id is not None else None
    thread_id = str(uuid4())

    try:
        graph = build_graph(store=store)
        if args.question:
            run_turn(graph, " ".join(args.question), thread_id, customer_id)
            return

        if customer_id is not None:
            print(
                f"Demo customer: {customer_id}. "
                "Selecting a customer ID is for this learning demo and is not authentication."
            )
        else:
            print("Long-term memory is disabled. Use --customer to enable it.")

        print("Type /new to start a separate conversation, or exit to stop.")
        while True:
            try:
                question = input("\nCustomer: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if question.lower() == "exit":
                break
            if question.lower() == "/new":
                thread_id = str(uuid4())
                print("Started a new conversation.")
                continue
            if not question:
                print("Please enter a customer question.")
                continue

            run_turn(graph, question, thread_id, customer_id)
    finally:
        wait_for_all_tracers()
        if store is not None:
            store.conn.close()


if __name__ == "__main__":
    main()
