import streamlit as st
from backend import chatbot, retrive_all_threads
from langchain_core.messages import HumanMessage, AIMessage, AIMessageChunk
import uuid 

# utitlity functions 
def generate_thread_id():
    thread_id = str(uuid.uuid4())
    return thread_id

def reset_chat():
    thread_id = generate_thread_id()
    st.session_state['thread_id'] = thread_id
    add_thread(st.session_state['thread_id'])
    st.session_state['message_history'] = []

def add_thread(thread_id):
    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append(thread_id)

def load_conversation(thread_id):
    state = chatbot.get_state(config={'configurable': {'thread_id': thread_id}})
    return state.values.get('messages', [])

def get_thread_title(thread_id):
    for message in load_conversation(thread_id):

        if(isinstance(message, HumanMessage)):

            title = " ".join(message.text.split())

            return title[:30] + "..." if len(title) > 30 else title

    if (thread_id == st.session_state['thread_id']):
        return "Current Chat"
    
    return "Empty Chat"


# session setup
if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id()

if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads'] = retrive_all_threads()

add_thread(st.session_state['thread_id'])


# side bar UI
st.sidebar.title("LangGraph ChatBot")

if st.sidebar.button("New Chat"):
    reset_chat()

st.sidebar.header("My Conversations")


for thread_id in st.session_state['chat_threads'][::-1]:

    if st.sidebar.button(get_thread_title(thread_id), key = str(thread_id)):

        st.session_state['thread_id'] = thread_id
        messages = load_conversation(thread_id)

        temp_messages = []

        for message in messages:
            if isinstance(message, HumanMessage):
                temp_messages.append({'role': 'user', 'content': str(message.text)})
            elif isinstance(message, AIMessage) and message.text:
                temp_messages.append({'role': 'ai', 'content': str(message.text)})

        st.session_state['message_history'] = temp_messages
        st.rerun()


#loading the conversation history
for message in st.session_state['message_history']:

    with st.chat_message(message['role']):
        st.text(message['content'])


# user input
user_input = st.chat_input(placeholder = 'Type Here: ')

if(user_input):

    #user section UI
    st.session_state['message_history'].append({'role':'user', 'content':user_input})
    with st.chat_message('user'):
        st.text(user_input)


    CONFIG = {
        'configurable':{'thread_id':st.session_state['thread_id']},
        'metadata':{'thread_id':st.session_state['thread_id']},
        'run_name':'chat_turn'
    }
    
    def stream_answer():
        for chunk, metadata in chatbot.stream(
            {'messages': [HumanMessage(content=user_input)]},
            config=CONFIG,
            stream_mode='messages'
        ):
    
            if isinstance(chunk, AIMessageChunk) and chunk.text:
                yield str(chunk.text)

    with st.chat_message('ai'):
        ai_message = st.write_stream(stream_answer())

    st.session_state['message_history'].append({'role':'ai', 'content':ai_message})
    st.rerun()
