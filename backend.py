from langchain_openai import ChatOpenAI
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END, add_messages
from langchain_core.messages import BaseMessage
from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver


load_dotenv()

model = ChatOpenAI(model='gpt-6-luna')

class ChatState(TypedDict):

    messages:Annotated[list[BaseMessage], add_messages]

def chat_node(state:ChatState):

    messages = state['messages']

    response = model.invoke(messages)

    return {'messages':[response]}

checkpointer = InMemorySaver()

graph = StateGraph(ChatState)

graph.add_node('chat_node', chat_node)

graph.add_edge(START, 'chat_node')
graph.add_edge('chat_node', END)

chatbot = graph.compile(checkpointer = checkpointer)

