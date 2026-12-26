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

The project uses `langchain` and `langchain-openai` for the assistant and document search, `langgraph` for the step-by-step support workflow, `langgraph-checkpoint-sqlite` for persistent customer memory, `langsmith` for tracing and datasets, `python-dotenv` to load settings, and `numpy` for similarity search in the in-memory vector store.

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

This starts an interactive chat that remembers the current conversation. For example, ask `Where is order 1003?` and then `Can I return it?`. Type `/new` to start a separate conversation, or `exit` to stop.

To ask a single question:

```bash
python support_graph.py "How much is a laptop?"
```

The graph starts at `START`, runs `receive_question`, and then runs `classify_question`. After classification, it chooses one branch:

| Category | Branch | Action |
|---|---|---|
| `order` | `orders` | Looks up the order status with `get_order_status`. |
| `price` | `prices` | Looks up the product price with `get_product_price`. |
| `refund` or `policy` | `policies` | Searches shop documents and answers with source citations. |
| `preference` | `preferences` | Confirms newly saved customer preferences or shows existing ones. |
| `other` | `clarification` | Asks the customer to clarify the question. |

If an order question has no order number, or a price question has no product name, the graph also goes to `clarification`. The selected branch leads to `save_history`, which adds the customer's message and the assistant's answer to the conversation history before reaching `END`.

The nodes share a state dictionary containing the question, its classification, the answer, and the conversation history. Classification extends the `SupportRequest` schema from `structured_output.py` with general policy and preference categories, a product name, newly stated customer preferences, and a standalone version of the question that resolves references to earlier messages. The script prints the changes made by each node except `save_history`.

#### Conversation memory

The graph is compiled with LangGraph's `InMemorySaver` checkpointer. Each conversation has its own `thread_id`, so different conversations cannot see each other's history. At the beginning of every turn, `receive_question` clears the fields for the previous turn and keeps only the conversation history.

This memory lasts only while the program is running. The original chat in `main.py` still handles each question independently.

##### Why these memory improvements were chosen

Shop support needs to save tokens and reduce cost while preserving the recent conversation context, so customers can ask follow-up questions without repeating themselves. The sliding window limits how much conversation history is sent to the model. Support also needs to be attentive to customers by remembering their preferences across conversations, such as a preference for email notifications. Persistent customer memory stores these preferences separately for each customer.

##### Sliding window

The classifier receives only the last 10 messages of the current conversation, followed by the current question. A message from the customer and a reply from the assistant count separately, so 10 messages usually means five exchanges. `HISTORY_WINDOW` in `support_graph.py` controls this limit. The checkpointer still keeps the full conversation while the program is running; the limit reduces the amount of history sent to the model. The graph records the messages sent to the classifier in `model_history` for evaluation.

#### Persistent customer memory

To remember a customer's preferences across conversations and program restarts, start the chat with a demo customer ID:

```bash
python support_graph.py --customer alice
```

Tell the assistant `I prefer to receive notifications by email. Please remember that.` Type `exit`, then start a new process:

```bash
python support_graph.py --customer alice "What are my saved notification preferences?"
```

The assistant should recall the email preference. To see that another customer has separate memory, run:

```bash
python support_graph.py --customer bob "What are my saved notification preferences?"
```

**Selecting a customer ID is only for this learning demo.** Anyone running the local program can choose any ID. A real application must determine the customer ID from an authenticated user on the server.

The classification step extracts long-term preferences that the customer explicitly states in the current message. It supports notification preferences, preferred language, communication style, and favorite product. A new preference on the same topic replaces the previous value for that customer. The classifier receives the saved preferences, and policy answers receive them so the assistant can adapt its language or style when relevant. The assistant stores notification preferences; it does not send notifications.

This is semantic memory: the assistant remembers facts about a customer. It uses LangGraph's `SqliteStore`, a Store backed by SQLite, a database stored in a local file. Each customer's preferences are stored in the namespace `("customers", customer_id)` under the key `preferences`. The implementation reads these records directly by customer ID and does not use embeddings.

| Memory | Identified by | Lifetime |
|---|---|---|
| Conversation history (`InMemorySaver`) | Customer ID and conversation `thread_id` | Until the program stops |
| Customer preferences (`SqliteStore`) | Customer ID | Across conversations and program restarts |

Typing `/new` starts a new conversation and keeps the customer's saved preferences. Starting `support_graph.py` without `--customer` disables long-term memory.

The database is created automatically at `.local/customer_memory.sqlite3`. Git ignores the `.local/` folder. To delete all saved customer preferences, stop the program and delete this database file. If LangSmith tracing is enabled, traces can also contain customer preferences.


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

This synchronizes the thirteen cases in `dataset.py` with the LangSmith dataset `customer-support-evaluation`. Eight cases contain a single question: order status, product price, warranty, an unknown policy, an unhappy customer, two missing-information questions, and an unknown order. Two multi-turn cases test conversation memory. The remaining three cases test persistent customer preferences, isolation between customers, and the sliding window. All thirteen cases are active.

The script adds new cases and updates matching cases. It preserves other existing examples, which the experiment skips.

To run an evaluation experiment:

```bash
python experiments.py
```

The experiment synchronizes the dataset automatically, runs each case once, and uploads the results to LangSmith. Each case uses a separate conversation. Turns within a case share the same conversation unless the case explicitly starts a new one. The final answer is evaluated by one additional OpenAI call that judges all four quality criteria. The judge uses the same `OPENAI_MODEL`.

To run the same evaluation locally without uploading it:

```bash
python experiments.py --local
```

To run only selected cases, add `--case` for each case:

```bash
python experiments.py --local --case persistent-customer-preference --case customer-memory-isolation --case sliding-window
```

Local evaluation still makes paid OpenAI calls. If LangSmith is unavailable when the dataset is being synchronized, the script also runs locally.

| Criterion | Evaluation |
|---|---|
| Correctness | Checks for required facts and the expected graph branch; the judge compares the answer with the reference. |
| Grounding and citations | Checks that policy answers cite retrieved documents; the judge checks that claims are supported and that the assistant declines to answer when information is unavailable. |
| Politeness | Checks for a small set of rude phrases; the judge assesses courtesy, including acknowledgment of an unhappy customer's frustration. |
| Clarification | Checks the selected branch; the judge checks that the assistant asks a clarification question only when needed. |
| Conversation memory | Runs two multi-turn conversations and evaluates the final answer using the earlier messages. |
| Persistent customer memory | Saves a preference, closes and reopens a temporary SQLite database, and starts a new conversation. One case checks that the same customer can recall the preference; another checks that a different customer cannot see it. |
| Sliding window | Starts with 12 prepared messages and checks that only the last 10 reach the classifier and that the assistant answers using the recent conversation. |
| Latency and tokens | Records graph execution time and chat model input, output, and total tokens across all turns of a case. Judge tokens are recorded separately. |

Memory evaluations use temporary databases, separate from the preferences saved during normal chat. Quality checks return 1 for pass and 0 for fail. Latency and token usage are measurements without pass/fail thresholds. Graph token counts exclude embedding requests. The first policy question in an experiment also includes the time needed to build the document index.
