# LangSmith evaluation lab

This project is an online-shop customer support agent and a LangSmith evaluation lab. The agent answers questions about order status, product prices, and the refund policy by calling local tools. A separate script can create a LangSmith dataset of sample questions with reference answers. An evaluation run is not implemented yet.

## Install

From the project folder, create a virtual environment and install the packages in `requirements.txt`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` lists `langchain`, `langchain-openai`, `langsmith`, and `python-dotenv`.

## Environment variables

Create a `.env` file in the project folder. Set these names only; do not commit the file:

- `OPENAI_API_KEY`
- `OPENAI_MODEL`
- `LANGSMITH_API_KEY`
- `LANGSMITH_TRACING`
- `LANGSMITH_ENDPOINT`

`agent.py` and `create_dataset.py` load `.env` with `python-dotenv`. `agent.py` reads `OPENAI_MODEL` and passes `openai:<OPENAI_MODEL>` into `create_agent`, which builds a `ChatOpenAI` model. `ChatOpenAI` reads `OPENAI_API_KEY`. The LangSmith client and tracing use `LANGSMITH_API_KEY`, `LANGSMITH_TRACING`, and `LANGSMITH_ENDPOINT`.

## How the files fit together

- `tools.py` holds in-memory order and product data and three tools: `get_order_status`, `get_product_price`, and `get_refund_policy`.
- `prompts.py` defines `BASIC_PROMPT` and `IMPROVED_PROMPT`.
- `agent.py` loads `.env`, chooses a prompt, and builds the agent with `create_agent`: the OpenAI model, the three tools, and the system prompt.
- `main.py` runs an interactive chat with that agent.
- `create_dataset.py` creates the LangSmith dataset `customer-support-evaluation` if it does not already exist.
- `dataset.py`, `evaluators.py`, and `experiments.py` are empty.

On each question the agent can call a tool, read the tool result, and then write the reply. The model chooses the tool from the question, the system prompt, and the tool descriptions.

## Run the chat

With the virtual environment active:

```bash
python main.py
```

Type a customer question and press Enter. The agent prints a reply. Type `exit` to stop. Each question is sent on its own; earlier turns are not kept in the next call. `main.py` traces the run as `Customer Support Agent` with the tag `basic-prompt`, then waits for tracers to finish.

## Create the dataset

```bash
python create_dataset.py
```

If `customer-support-evaluation` does not exist, the script creates it with the description `Testing our customer support agent` and uploads six examples. Each example has `inputs.question` and `reference_outputs.answer`:

- `Where is order 1001?` → `Shipped`
- `What is the status of order 1002?` → `Processing`
- `Where is order 1003?` → `Delivered`
- `How much is a laptop?` → `799`
- `How much is a phone?` → `499`
- `How much are headphones?` → `89`

If the dataset already exists, the script prints `Dataset already exists.` A second run does not update the examples.

## `basic` and `improved` prompts

`build_agent` in `agent.py` uses `IMPROVED_PROMPT` only when `prompt_version` is `"improved"`. Any other value, including the default `"basic"`, uses `BASIC_PROMPT`.

`BASIC_PROMPT` says the assistant should answer customer questions with the available tools. It does not name the tools or add extra rules.

`IMPROVED_PROMPT` names which tool to use for order, price, and refund questions. It also says not to invent information, to ask for clarification when information is missing, to say when a product or order is not found, to use more than one tool when needed, and to keep the reply clear, accurate, and concise.

`main.py` currently calls `build_agent("basic")`, so the chat uses `BASIC_PROMPT` only.

## What is not ready yet

`dataset.py`, `evaluators.py`, and `experiments.py` are empty. There is no evaluation wrapper, no scorer, and no experiment script, so an evaluation run cannot be started. The chat in `main.py` and dataset creation in `create_dataset.py` are the parts that run today.
