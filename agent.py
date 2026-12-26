import os


from dotenv import load_dotenv
from langchain.agents import create_agent


from tools import (
    get_order_status,
    get_product_price,
    get_refund_policy
)


from prompts import BASIC_PROMPT, IMPROVED_PROMPT
from rag import search_shop_policies


load_dotenv()




def build_agent(prompt_version="basic"):


    if prompt_version == "improved":
        system_prompt = IMPROVED_PROMPT
    else:
        system_prompt = BASIC_PROMPT


    agent = create_agent(
        model=f"openai:{os.environ['OPENAI_MODEL']}",


        tools=[
            get_order_status,
            get_product_price,
            get_refund_policy,
            search_shop_policies
        ],


        system_prompt=system_prompt
    )


    return agent