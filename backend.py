import os
import sqlite3
from datetime import date
from typing import TypedDict, Annotated

import requests
from ddgs import DDGS
from dotenv import load_dotenv
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.messages import BaseMessage, AIMessage, ToolMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import StateGraph, START, add_messages
from langgraph.prebuilt import ToolNode, tools_condition


load_dotenv(override=True)

model = ChatOpenAI(model='gpt-6-luna')


# ---------- tools ----------
search_tool = DuckDuckGoSearchRun()


@tool
def news_search(query: str) -> list | str:
    '''Search recent news. Use for any question about news or current events.'''
    try:
        results = DDGS(timeout=20).news(query, timelimit='w', max_results=10)
        return results or 'No results found.'
    except Exception as e:
        return f'News search failed: {e}'


@tool
def get_stock_price(symbol: str) -> dict:
    '''Fetch the latest stock price for a ticker symbol, e.g. 'AAPL' or 'TSLA'.'''
    try:
        url = 'https://www.alphavantage.co/query'

        response = requests.get(url, params={
                                                'function': 'GLOBAL_QUOTE',
                                                'symbol': symbol,
                                                'apikey': os.getenv('ALPHAVANTAGE_API_KEY'),
                                            }, timeout=10)

        return response.json()
    
    except Exception as e:
        return {'error': f'Stock request failed: {type(e).__name__}'}


tools = [search_tool, news_search, get_stock_price]
model_with_tools = model.bind_tools(tools)


# ---------- graph ----------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def repair_history(messages):
    '''Add a placeholder result for any tool call that never got one.'''
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    fixed = []
    for m in messages:
        fixed.append(m)
        if isinstance(m, AIMessage):
            for call in m.tool_calls:
                if call['id'] not in answered:
                    fixed.append(ToolMessage(
                        content='Tool call was interrupted. No result.',
                        tool_call_id=call['id'],
                    ))
    return fixed


def chat_node(state: ChatState):
    system = SystemMessage(content=(
        f'Today is {date.today()}. Use news_search for news and current events. '
        'If a tool fails, say so and do not invent results.'
    ))
    response = model_with_tools.invoke([system] + repair_history(state['messages']))
    return {'messages': [response]}


conn = sqlite3.connect(database='chatbot.db', check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)

graph = StateGraph(ChatState)
graph.add_node('chat_node', chat_node)
graph.add_node('tools', ToolNode(tools, handle_tool_errors=True))

graph.add_edge(START, 'chat_node')
graph.add_conditional_edges('chat_node', tools_condition)
graph.add_edge('tools', 'chat_node')

chatbot = graph.compile(checkpointer=checkpointer)


def retrive_all_threads():
    all_threads = dict()
    for checkpoint in checkpointer.list(None):
        all_threads[checkpoint.config['configurable']['thread_id']] = None
    return list(all_threads)[::-1]
