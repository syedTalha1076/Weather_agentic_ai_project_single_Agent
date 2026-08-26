import os
import certifi
import json
from dotenv import load_dotenv
# Certifi is a package that provides a collection of trusted SSL/TLS certificates.
from langchain_groq import ChatGroq
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_classic import hub
from langchain_classic.agents import create_react_agent, AgentExecutor
from langchain_core.tools import tool
import requests
from langchain_core.prompts import PromptTemplate

# Load the environemnt variable
os.environ['SSL_CERT_FILE'] = certifi.where()  # window provide path issue by default so tells the window using always trusted certify
# os.environ['SSL_CERT_FILE'] = certifi.where() --> do not use in other operating system
load_dotenv()

GROQ_API_KEY=os.getenv("GROQ_API_KEY")
TAVILY_API_KEY=os.getenv("TAVILY_API_KEY")
WEATHERSTACK_API_KEY=os.getenv("WEATHERSTACK_API_KEY")

search_tool = TavilySearchResults(max_results=2)

@tool
def get_weather_data(city:str) -> str:
    """
    Fetech current weather information for a city
    """

    url = (
        f"https://api.weatherstack.com/current?"
        f"access_key={WEATHERSTACK_API_KEY}&query={city}"
    )

    response = requests.get(url)

    data = response.json()

    if "current" not in data:
        return f"Could not fetech weather data for {city}"

    return(
        f"city: {city}\n"
        f"Temperature: {data['current']['temperature']}°C\n"
        f"Weather: {data['current']['weather_descriptions'][0]}\n"
        f"Humidity: {data['current']['humidity']}%"
        
    )

llm  =  ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    api_key=GROQ_API_KEY
)


template = """Answer the following questions as best you can. You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought:{agent_scratchpad}"""

prompt = PromptTemplate.from_template(template)


# tool
tools = [search_tool,get_weather_data]

# create agent
agent = create_react_agent(
    llm=llm,
    tools=tools,
    prompt=prompt
)


# Excutor
agent_excutor = AgentExecutor(
    agent = agent,
    tools = tools,
    verbose = True,  # see the logs of the agent
    handle_parsing_errors=True
)

response = agent_excutor.invoke(
    {
        "input":(
            "Find the capital of Pakistan"
            "and then find its current weather"
            
        )
    }
)

print("\n==================================")
print("FINAL OUTPUT")
print("==================================\n")

print(response['output'])


