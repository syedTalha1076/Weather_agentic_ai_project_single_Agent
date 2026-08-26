 # Run the application  uv run streamlit run app.py
import os
import certifi
import requests
import streamlit as st

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch
from langchain_classic.agents import create_react_agent, AgentExecutor
from langchain_core.tools import tool
from langchain_core.prompts import PromptTemplate


# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ReAct AI Agent",
    page_icon="🤖",
    layout="centered"
)


# ============================================================
# LOAD ENVIRONMENT VARIABLES
# ============================================================

# SSL certificate configuration
os.environ["SSL_CERT_FILE"] = certifi.where()

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
WEATHERSTACK_API_KEY = os.getenv("WEATHERSTACK_API_KEY")


# ============================================================
# CHECK API KEYS
# ============================================================

if not GROQ_API_KEY:
    st.error("GROQ_API_KEY is missing from your .env file.")
    st.stop()

if not TAVILY_API_KEY:
    st.error("TAVILY_API_KEY is missing from your .env file.")
    st.stop()

if not WEATHERSTACK_API_KEY:
    st.error("WEATHERSTACK_API_KEY is missing from your .env file.")
    st.stop()


# ============================================================
# TOOLS
# ============================================================

search_tool = TavilySearch(
    max_results=2
)


@tool
def get_weather_data(city: str) -> str:
    """
    Fetch current weather information for a city.
    """

    url = (
        f"https://api.weatherstack.com/current?"
        f"access_key={WEATHERSTACK_API_KEY}&query={city}"
    )

    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()

        data = response.json()

    except requests.RequestException as e:
        return f"Could not fetch weather data for {city}. Error: {e}"

    if "current" not in data:
        return f"Could not fetch weather data for {city}."

    return (
        f"City: {city}\n"
        f"Temperature: {data['current']['temperature']}°C\n"
        f"Weather: {data['current']['weather_descriptions'][0]}\n"
        f"Humidity: {data['current']['humidity']}%"
    )


tools = [
    search_tool,
    get_weather_data
]


# ============================================================
# LLM
# ============================================================

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    api_key=GROQ_API_KEY
)


# ============================================================
# REACT PROMPT
# ============================================================

template = """
Answer the following questions as best you can. You have access to
the following tools:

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

Thought:{agent_scratchpad}
"""

prompt = PromptTemplate.from_template(template)


# ============================================================
# CREATE REACT AGENT
# ============================================================

agent = create_react_agent(
    llm=llm,
    tools=tools,
    prompt=prompt
)


# ============================================================
# AGENT EXECUTOR
# ============================================================

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    handle_parsing_errors=True
)


# ============================================================
# STREAMLIT UI
# ============================================================

st.title("🤖 ReAct AI Agent")

st.write(
    "This AI agent can reason and use external tools such as "
    "web search and weather APIs."
)


# Sidebar
with st.sidebar:

    st.header("Agent Information")

    st.write("### LLM")
    st.write("Groq — GPT-OSS 120B")

    st.write("### Tools")

    st.write("🔎 Tavily Web Search")
    st.write("🌤️ Weatherstack Weather API")

    st.write("### Architecture")

    st.code(
        """
User
 ↓
ReAct Agent
 ↓
Reasoning
 ↓
Tool
 ↓
Observation
 ↓
Reasoning
 ↓
Final Answer
        """
    )


# ============================================================
# USER INPUT
# ============================================================

user_input = st.text_area(
    "Ask your question:",
    placeholder="Example: Find the capital of Pakistan and then find its current weather.",
    height=120
)


# ============================================================
# RUN AGENT
# ============================================================

if st.button("Run Agent", type="primary"):

    if not user_input.strip():

        st.warning("Please enter a question.")

    else:

        with st.spinner("Agent is thinking and using tools..."):

            try:

                response = agent_executor.invoke(
                    {
                        "input": user_input
                    }
                )

                st.success("Agent completed the task.")

                st.subheader("Final Answer")

                st.write(response["output"])

            except Exception as e:

                st.error(
                    f"An error occurred while running the agent:\n\n{e}"
                )

