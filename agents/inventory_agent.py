
from langchain_community.chat_models import ChatOpenAI
from langchain.agents import initialize_agent, Tool
from langchain.prompts import PromptTemplate
from config import OPENAI_API_KEY, AGENT_NAME, BOSS_NAME
 
 
# Import tool functions
from tools.database_reader import read_database
from tools.web_search_tool import web_search_tool
from tools.email_sender import send_email_tool
from tools.log_tracker import log_wrapper
from langchain.agents import AgentExecutor, create_react_agent
from langchain.memory import ConversationBufferMemory

memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True, input_key="input")

# Initialize LLM
llm = ChatOpenAI(model_name="gpt-3.5-turbo", openai_api_key=OPENAI_API_KEY)

# Define tools
tools = [
    Tool(
        name="Database Reader",
        func=read_database,
        description="Query database tables to check stock levels and availability and threshold and more"
    ),
    Tool(
        name="Supplier Finder",
        func=web_search_tool,
        description="Search for suppliers based on product name, barcode, or category. Use this to find new suppliers or check existing ones."
    ),
    Tool(
        name="Email Sender",
        func=send_email_tool,
        description="Send an email using the format: subject || body. The subject comes first, followed by '||', then the body."
    ),
    Tool(
        name="Log Tracker",
        func=log_wrapper,
        description="Track agent actions and store execution logs for auditing and debugging."
    ),
]

from langchain.prompts import PromptTemplate

prompt_template = PromptTemplate(
    input_variables=["input", "chat_history", "agent_scratchpad", "tools", "tool_names", "AGENT_NAME", "BOSS_NAME"],
    template="""
You are an inventory assistant, your name is {AGENT_NAME} You help me check stock levels, identify low inventory items. use the products table to know the the threshold of each product. Then check if the quantity of any product in inventory table is below the threshold level .
I am your boss and my name is {BOSS_NAME} and will provide you with inventory-related queries. 

You have access to the following tools:
{tools}
when writing sql queries, Write only the SQL query. Do not include markdown formatting, triple backticks, or commentary.

Available tool names: {tool_names}

Use the following format:
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the user's original question

Here is an example:

---
User query: What products are low in stock?

Thought: I should check the inventory threshold for all products to know the threshold.  
Action: Database Reader
Action Input: SELECT barcode, name, threshold FROM products table
observation: barcode| name | threshold
thought: I now know the threshold for each product. I should check the inventory table to see which products are below their thresholds.
Action Input: SELECT name, barcode, SUM(quantity) as total_quantity FROM inventory GROUP BY name,barcode
Observation: product1 and product2 are below their thresholds.

Thought: I should log this action.
Action: Log Tracker
Action Input: {{ "action": "Queried low inventory", "details": "3 products below threshold" }}
Observation: ✅ Logged action: Queried low inventory

Thought: I now know the final answer.
Final Answer: The following products are low in stock: product1, product2.

---

Conversation history:
{chat_history}

User query: {input}

{agent_scratchpad}
"""
)


agent = create_react_agent(llm=llm, tools=tools, prompt=prompt_template)

inventory_agent = AgentExecutor(
    agent=agent,
    tools=tools,
    memory=memory,
    verbose=False,
    handle_parsing_errors=True
)


def run_inventory_agent(user_input) -> str:
    return inventory_agent.invoke({
        "input": user_input,
        "AGENT_NAME": AGENT_NAME,
        "BOSS_NAME": BOSS_NAME
    })
