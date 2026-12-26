# LangSmith evaluation lab

This project is an online-shop customer support assistant built for learning LangChain and LangSmith. It answers questions about orders and product prices using local data, and answers questions about shop policies by searching documents. The LangGraph support workflow can be evaluated with a LangSmith dataset, rule-based checks, and an LLM judge.

## Setup

### 1. Install dependencies

From the project folder, create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

In each new terminal, run `source .venv/bin/activate` again before running the commands below.

The project uses `langchain` and `langchain-openai` for the assistant and document search, `langgraph` for the step-by-step support workflow, `langsmith` for tracing and datasets, `python-dotenv` to load settings, and `numpy` for similarity search in the in-memory vector store.

### 2. Configure environment variables

Create a `.env` file in the project folder with the following entries. Replace the placeholders with your own values. Git ignores `.env`; do not commit it.

```dotenv
OPENAI_API_KEY=your_openai_api_key
OPENAI_MODEL=your_openai_model
LANGSMITH_TRACING=false
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_ENDPOINT=your_langsmith_endpoint
```

- `OPENAI_API_KEY` and `OPENAI_MODEL` are required for all chat, structured output, and document search features. These features make paid OpenAI API calls.
- LangSmith settings are optional for local use. Set `LANGSMITH_TRACING=true` and provide the LangSmith key and endpoint to record traces. Creating the dataset also requires LangSmith credentials.

The scripts load `.env` automatically with `python-dotenv`.

## Project files

| File or folder | Purpose |
|---|---|
| `main.py` | Starts the interactive customer support chat. |
| `agent.py` | Builds the chat agent with the OpenAI model, tools, and selected system prompt. |
| `prompts.py` | Defines the `basic` and `improved` system prompts. |
| `tools.py` | Stores sample orders and prices and provides tools for order status, product prices, and the refund policy. |
| `structured_output.py` | Extracts structured details from customer messages. |
| `rag.py` | Searches shop documents and generates answers with source citations. |
| `shop_docs/` | Contains the shop's policy documents as Markdown files. |
| `support_graph.py` | Runs a LangGraph workflow that classifies a question and routes it to the appropriate answer or clarification. |
| `dataset.py` | Defines the evaluation cases and their expected results. |
| `create_dataset.py` | Creates or updates the LangSmith evaluation dataset. |
| `evaluators.py` | Defines rule-based checks, the LLM judge, and performance metrics. |
| `experiments.py` | Runs the support graph on the evaluation cases and records scores. |

## Run the features

### 1. Customer support chat

```bash
python main.py
```

Try `Where is order 1001?`, `How much is a laptop?`, or `What does the warranty cover?`. Type `exit` to stop.

For each question, the agent chooses which tools to call, reads their results, and writes a reply:

- `get_order_status` looks up an order. Sample order numbers are 1001 to 1004.
- `get_product_price` looks up the price of a laptop, phone, headphones, or keyboard.
- `get_refund_policy` returns the general 30-day refund policy.
- `search_shop_policies` searches the documents in `shop_docs/`.

Each question is handled independently; the chat does not remember earlier questions.

#### Choose a system prompt

`main.py` uses `build_agent("basic")`. To use the more detailed prompt, change that line to `build_agent("improved")` and restart the chat. You can also change the `basic-prompt` tag in `main.py` to `improved-prompt` so the two versions are easy to distinguish in LangSmith.

- `basic` gives the assistant a short instruction to answer using the available tools.
- `improved` adds rules: which tool to use, not to invent information, to ask for clarification, to explain when an order or product is not found, and to keep replies concise.

Both prompts tell the agent to search shop documents for policy questions and cite its sources.

### 2. Structured output

```bash
python structured_output.py
```

This script sends two sample questions to the model, making one OpenAI call per question. For each question, it prints:

- `category`: `order`, `price`, `refund`, or `other`;
- `order_id`: the order number, or `None` if the message does not contain one;
- `summary`: a one-sentence summary of the request.

The script extracts information only from the customer's message. It does not look up orders or prices.

### 3. Answers from shop documents (RAG)

```bash
python rag.py
```

By default, this script answers two questions: `How long does standard delivery take?` and `Do you offer student discounts?`.

To ask your own question:

```bash
python rag.py "What does the warranty cover?"
```

Retrieval-augmented generation (RAG) finds relevant documents and gives them to the model together with the question. The script prints the two most relevant documents and then an answer that cites the files used, for example `[delivery.md]`. If the documents do not contain the answer, the assistant is instructed to say so. The same document search is available in the chat through `search_shop_policies`.

The documents are stored as embeddings, created with OpenAI `text-embedding-3-small`, in an in-memory vector store. The store is created on the first search.

#### Update shop documents

To add information, create a new `.md` file directly in `shop_docs/`. To change or remove information, edit or delete an existing file.

Before every search, both `rag.py` and the chat check this folder. If a document was added, changed, renamed, or deleted, the search index is rebuilt. Otherwise, the existing index is reused. No restart is needed. If rebuilding fails, the previous index remains in memory and the next search tries again.

The general refund period is also written in `get_refund_policy` in `tools.py`. If you change that period in `shop_docs/returns.md`, update `tools.py` as well.

### 4. LangGraph support workflow

```bash
python support_graph.py
```

By default, this runs the graph with `Where is order 1001?`. To ask your own question:

```bash
python support_graph.py "How much is a laptop?"
```

The graph starts at `START`, runs `receive_question`, and then runs `classify_question`. After classification, it chooses one branch:

| Category | Branch | Action |
|---|---|---|
| `order` | `orders` | Looks up the order status with `get_order_status`. |
| `price` | `prices` | Looks up the product price with `get_product_price`. |
| `refund` or `policy` | `policies` | Searches shop documents and answers with source citations. |
| `other` | `clarification` | Asks the customer to clarify the question. |

If an order question has no order number, or a price question has no product name, the graph also goes to `clarification`. The selected branch leads to `END`.

The nodes share a state dictionary containing the question, its classification, and the answer. Classification extends the `SupportRequest` schema from `structured_output.py` with a general policy category and a product name. The script prints the changes made by each node. Each run starts with a new state.

### 5. LangSmith tracing and evaluation

To trace the chat, set `LANGSMITH_TRACING=true` in `.env`, fill in `LANGSMITH_API_KEY` and `LANGSMITH_ENDPOINT`, and run:

```bash
python main.py
```

`main.py` names each chat run `Customer Support Agent` and tags it `basic-prompt` by default. When the chat exits, it waits for pending traces to be sent.

To create or update the evaluation dataset:

```bash
python create_dataset.py
```

This synchronizes the ten cases in `dataset.py` with the LangSmith dataset `customer-support-evaluation`. Eight cases are active: order status, product price, warranty, an unknown policy, an unhappy customer, two missing-information questions, and an unknown order. Two multi-turn cases are marked `pending` until the graph supports conversation memory.

The script adds new cases and updates matching cases. It preserves other existing examples, which the experiment skips.

To run an evaluation experiment:

```bash
python experiments.py
```

The experiment synchronizes the dataset automatically, runs each active case once, and uploads the results to LangSmith. Each active case uses the support graph and one additional OpenAI call that judges all four quality criteria. The judge uses the same `OPENAI_MODEL`.

To run the same evaluation locally without uploading it:

```bash
python experiments.py --local
```

Local evaluation still makes paid OpenAI calls. If LangSmith is unavailable when the dataset is being synchronized, the script also runs locally.

| Criterion | Evaluation |
|---|---|
| Correctness | Checks for required facts and the expected graph branch; the judge compares the answer with the reference. |
| Grounding and citations | Checks that policy answers cite retrieved documents; the judge checks that claims are supported and that the assistant declines to answer when information is unavailable. |
| Politeness | Checks for a small set of rude phrases; the judge assesses courtesy, including acknowledgment of an unhappy customer's frustration. |
| Clarification | Checks the selected branch; the judge checks that the assistant asks a clarification question only when needed. |
| Conversation memory | Two multi-turn cases are stored and skipped while pending. |
| Latency and tokens | Records graph execution time and chat model input, output, and total tokens. Judge tokens are recorded separately. |

Quality checks return 1 for pass and 0 for fail. Latency and token usage are measurements without pass/fail thresholds. Graph token counts exclude embedding requests. The first policy question in an experiment also includes the time needed to build the document index.

When conversation memory is added, update `make_target` and `is_pending` in `experiments.py` to run multi-turn cases within the same conversation, then change those cases from `pending` to `active` in `dataset.py`.

## Not implemented yet

The support graph does not yet retain conversation memory between questions.
