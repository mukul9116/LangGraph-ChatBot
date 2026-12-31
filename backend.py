from __future__ import annotations

import os
import sqlite3
from datetime import date
from typing import TypedDict, Annotated, Optional, Any, Dict
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
import tempfile

import requests
from ddgs import DDGS
from dotenv import load_dotenv
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.messages import BaseMessage, AIMessage, ToolMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import StateGraph, START, add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.runnables import RunnableConfig


load_dotenv(override=True)


# --------- chat + embeddings model -----------
model = ChatOpenAI(model='gpt-6-luna')
embeddings = OpenAIEmbeddings(model='text-embedding-3-small')


# ---------- pdf retriever store (per thread) ----------
THREAD_RETRIEVERS: Dict[str, Any] = {}
THREAD_METADATA: Dict[str, dict] = {}


def get_retriever(thread_id: Optional[str]):
    '''fetch the retriever for a thread if available'''

    if thread_id and thread_id in THREAD_RETRIEVERS:

         return THREAD_RETRIEVERS[thread_id]
    return None


def ingest_pdf(file_bytes:bytes, thread_id:str, filename:Optional[str] = None) -> dict:
    '''build a faiss retriever for a uploaded pdf and store it for the thread 
    return a summary dict that can surfaced in the UI'''

    if not file_bytes:
        raise ValueError('No bytes recieved for ingestion!')

    with tempfile.NamedTemporaryFile(delete = False, suffix = '.pdf') as temp_file:
        temp_file.write(file_bytes)
        temp_path = temp_file.name

    try:
        loader = PyPDFLoader(temp_path)
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(chunk_size = 1000, chunk_overlap = 200, separators = ['\n\n', '\n', ' ', ''])
        chunks = splitter.split_documents(docs)

        if not chunks:
            raise ValueError('No readable text found. This PDF may be scanned.')

        vector_store = FAISS.from_documents(chunks, embeddings)
        retriever = vector_store.as_retriever(search_type = 'similarity', search_kwargs = {'k':4})

        THREAD_RETRIEVERS[str(thread_id)] = retriever 
        THREAD_METADATA[str(thread_id)] = {
            'filename': filename or os.path.basename(temp_path),
            'documents':len(docs),
            'chunks':len(chunks)
        }

        return {
                    "filename": filename or os.path.basename(temp_path),
                    "documents": len(docs),
                    "chunks": len(chunks),
                }

    finally:
        try:
            os.remove(temp_path)
        except OSError:
            pass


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


@tool
def rag_tool(query:str, config:RunnableConfig) -> dict:
    '''retrieve relevant information from the uploaded pdf for this chat thread 
    always include the thread_id when calling this tool'''

    thread_id = config["configurable"]["thread_id"]

    retriever = get_retriever(thread_id)

    if retriever is None:
        return {
            'error':"No documents indexed for this chat. Upload a pdf first",
            'query':query
        }

    result = retriever.invoke(query)
    context = [doc.page_content for doc in result]
    metadata = [doc.metadata for doc in result]

    return {
        'query':query,
        'context':context,
        'metadata':metadata,
        'source_file':THREAD_METADATA.get(str(thread_id), {}).get('filename')
    }


tools = [search_tool, news_search, get_stock_price, rag_tool]
model_with_tools = model.bind_tools(tools)


# ------------ state ------------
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


# -------------- Nodes --------------
def chat_node(state: ChatState, config = None):
    '''LLM node that may answer or request a tool call'''

    thread_id= None

    if config and isinstance(config, dict):
        thread_id = config.get('configurable', {}).get('thread_id')


    system_message = SystemMessage(content= f"""You are a helpful, accurate, and concise AI assistant with access to four specialized tools. Choose the right tool based on the user's request:

    1. `rag_tool`: Use this FIRST for questions about internal documents, uploaded files, project-specific data, or custom knowledge bases.
    2. `get_stock_price`: Use this for real-time or historical stock prices, ticker symbols, and market figures.
    3. `news_search`: Use this for recent events, breaking news, current headlines, and trending updates.
    4. `search_tool`: Use this for general web queries, facts, definitions, or information not covered by the other three tools.

    Guidelines:
    - Today is {date.today()}
    - include the thread_id `{thread_id}`
    - Do not guess or fabricate real-time data, stock prices, or document contents—always invoke the appropriate tool.
    - You may call multiple tools in sequence or together if a query requires combining information (e.g., checking a stock price and recent news about that company).
    - If a tool returns no useful results, try an alternative tool (e.g., falling back from `rag_tool` to `search_tool`) or clearly state that the information could not be found.
    - Keep your final answers clear, well-structured, and directly focused on the user's question."""
    )

    response = model_with_tools.invoke([system_message] + repair_history(state['messages']), config = config)
    return {'messages': [response]}


tool_node = ToolNode(tools, handle_tool_errors = True)


# ----------- checkpointer -------------
conn = sqlite3.connect(database='chatbot.db', check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)


# ------------- graph --------------
graph = StateGraph(ChatState)
graph.add_node('chat_node', chat_node)
graph.add_node('tools', tool_node)

graph.add_edge(START, 'chat_node')
graph.add_conditional_edges('chat_node', tools_condition)
graph.add_edge('tools', 'chat_node')

chatbot = graph.compile(checkpointer=checkpointer)


# ------------ helper functions -----------
def retrive_all_threads():
    all_threads = dict()
    for checkpoint in checkpointer.list(None):
        all_threads[checkpoint.config['configurable']['thread_id']] = None
    return list(all_threads)[::-1]


def thread_has_document(thread_id:str) -> bool:
    return str(thread_id) in THREAD_RETRIEVERS


def thread_document_metadata(thread_id:str) -> dict:
    return THREAD_METADATA.get(str(thread_id), {})


def delete_thread(thread_id: str) -> None:
    thread_id = str(thread_id)

    checkpointer.delete_thread(thread_id)    

    THREAD_RETRIEVERS.pop(thread_id, None)  
    THREAD_METADATA.pop(thread_id, None)    