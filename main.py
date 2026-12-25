from agent import build_agent
from langchain_core.tracers.langchain import wait_for_all_tracers




agent = build_agent("basic")




try:
    while True:


        question = input("\nCustomer: ")


        if question.lower() == "exit":
            break


        result = agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": question
                    }
                ]
            },
            config={
                "run_name": "Customer Support Agent",
                "tags": ["basic-prompt"]
            }
        )


        answer = result["messages"][-1].content


        print("Agent:", answer)


finally:
    wait_for_all_tracers()