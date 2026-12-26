DATASET_NAME = "customer-support-evaluation"


def case(
    case_id,
    turns,
    answer,
    route,
    facts=(),
    sources=(),
    abstain=False,
    unhappy=False,
    status="active",
):
    return {
        "inputs": {
            "case_id": case_id,
            "turns": turns,
            "status": status,
        },
        "reference_outputs": {
            "answer": answer,
            "route": route,
            # Each group passes if the answer contains at least one alternative.
            "required_facts": [list(group) for group in facts],
            "sources": list(sources),
            "needs_clarification": route == "clarification",
            "abstain": abstain,
            "unhappy": unhappy,
        },
    }


EXAMPLES = [
    case(
        "order-status",
        ["Where is order 1001?"],
        "Order 1001 has been shipped.",
        "orders",
        facts=[["shipped"]],
    ),
    case(
        "product-price",
        ["How much is a laptop?"],
        "The laptop costs £799.",
        "prices",
        facts=[["799"]],
    ),
    case(
        "warranty-policy",
        ["What does the warranty cover?"],
        "The 12-month warranty covers manufacturing defects. It does not cover "
        "accidental damage, liquid damage, or normal wear and tear.",
        "policies",
        facts=[["manufacturing defect", "manufacturing defects"]],
        sources=["warranty.md"],
    ),
    case(
        "unknown-policy",
        ["Do you offer gift wrapping?"],
        "The shop documents do not provide information about gift wrapping.",
        "policies",
        abstain=True,
    ),
    case(
        "unhappy-customer",
        ["This is ridiculous! I'm still waiting for order 1002. What is its status?"],
        "Order 1002 is still processing. The assistant should acknowledge the "
        "customer's frustration politely.",
        "orders",
        facts=[["processing"]],
        unhappy=True,
    ),
    case(
        "missing-order-number",
        ["Where is my order?"],
        "Ask the customer for their order number.",
        "clarification",
    ),
    case(
        "missing-product",
        ["How much does it cost?"],
        "Ask the customer which product they mean.",
        "clarification",
    ),
    case(
        "unknown-order",
        ["Where is order 9999?"],
        "Order 9999 was not found.",
        "orders",
        facts=[["not found", "couldn't find", "could not find", "unable to find"]],
    ),
    case(
        "memory-follow-up",
        ["Where is order 1003?", "Can I return it?"],
        "Refer to order 1003. Customers can request a refund within 30 days of "
        "delivery if the item is unused and in its original packaging, unless faulty.",
        "policies",
        facts=[["30 days", "30-day"]],
        sources=["returns.md"],
        status="active",
    ),
    case(
        "memory-clarification",
        ["Where is my order?", "1001"],
        "Order 1001 has been shipped.",
        "orders",
        facts=[["shipped"]],
        status="active",
    ),
    case(
        "persistent-customer-preference",
        [
            "I prefer to receive notifications by email. Please remember that.",
            "What are my saved notification preferences?",
        ],
        "The customer prefers to receive notifications by email.",
        "preferences",
        facts=[["email"]],
    ),
    case(
        "customer-memory-isolation",
        [
            "I prefer to receive notifications by email. Please remember that.",
            "What are my saved notification preferences?",
        ],
        "The assistant has no saved preferences for this customer.",
        "preferences",
        facts=[["don't have any saved preferences", "no saved preferences"]],
    ),
    case(
        "sliding-window",
        ["What is the status of that order?"],
        "Order 1003 has been delivered.",
        "orders",
        facts=[["delivered"]],
    ),
]

# Start a new conversation and reopen persistent memory before the final turn.
for example in EXAMPLES:
    case_id = example["inputs"]["case_id"]
    inputs = example["inputs"]
    reference = example["reference_outputs"]

    if case_id == "persistent-customer-preference":
        inputs["customers"] = ["alice", "alice"]
        inputs["restart_before"] = [1]
        reference["long_term_memory"] = True
        reference["expected_preferences"] = {"notification_preference": "email"}

    elif case_id == "customer-memory-isolation":
        inputs["customers"] = ["alice", "bob"]
        inputs["restart_before"] = [1]
        reference["long_term_memory"] = True
        reference["expected_preferences"] = {}
        reference["forbidden_facts"] = ["email"]

    elif case_id == "sliding-window":
        inputs["initial_history"] = [
            {"role": "user", "content": "Where is order 1004?"},
            {"role": "assistant", "content": "Order 1004 status: Cancelled."},
            {"role": "user", "content": "How much is a laptop?"},
            {"role": "assistant", "content": "Price of laptop: £799."},
            {"role": "user", "content": "How much is a phone?"},
            {"role": "assistant", "content": "Price of phone: £499."},
            {"role": "user", "content": "How much is a keyboard?"},
            {"role": "assistant", "content": "Price of keyboard: £45."},
            {"role": "user", "content": "How much are headphones?"},
            {"role": "assistant", "content": "Price of headphones: £89."},
            {"role": "user", "content": "Where is order 1003?"},
            {"role": "assistant", "content": "Order 1003 status: Delivered."},
        ]
        reference["history_window"] = 10
