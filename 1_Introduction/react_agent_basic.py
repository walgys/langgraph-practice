from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain.agents import initialize_agent
from langchain_community.tools import TavilySearchResults, tool
import datetime

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash")

search_tool = TavilySearchResults(search_depth="basic")

@tool
def get_system_time(format: str = "%Y-%m-%d %H:%M:%S"):
    """
    returns the current date and time in the specified format.
    """
    current_time = datetime.datetime.now()
    formated_time = current_time.strftime(format)
    return formated_time


tools = [search_tool, get_system_time]

agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent_type="zero-shot-react-description",
    verbose=True
)

agent.invoke("When was the last SpaceX launch and how many days ago was it?")

# result = llm.invoke("What is the capital of France?")

# print(result)