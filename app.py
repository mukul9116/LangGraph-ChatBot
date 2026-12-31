import streamlit as st
from backend import chatbot, retrive_all_threads, thread_document_metadata, ingest_pdf, delete_thread
from langchain_core.messages import HumanMessage, AIMessage, AIMessageChunk, ToolMessage
import uuid 


# ---------- utitlity functions -----------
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


def delete_chat(thread_id):
    delete_thread(thread_id)
    st.session_state['chat_threads'].remove(thread_id)
    st.session_state['ingested_docs'].pop(thread_id, None)

    
    if thread_id == st.session_state['thread_id']:
        reset_chat()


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

if 'ingested_docs' not in st.session_state:
    st.session_state['ingested_docs'] = {}

add_thread(st.session_state['thread_id'])


thread_key = st.session_state['thread_id']
thread_docs = st.session_state['ingested_docs'].setdefault(thread_key, {})
threads = st.session_state['chat_threads'][::-1]


# ---------- side bar UI ------------
st.sidebar.title("LangGraph ChatBot")

if st.sidebar.button("New Chat", use_container_width=True):
    reset_chat()
    st.rerun()


if thread_docs:
    latest_doc = list(thread_docs.values())[-1]
    st.sidebar.success(
        f'Using `{latest_doc.get('filename')}`'
        f'({latest_doc.get('chunks')} chunks from {latest_doc.get('documents')} pages)'
    )

else:
    st.sidebar.info("No PDF indexed yet!")


uploaded_pdf = st.sidebar.file_uploader("Upload a PDF for this chat", type=["pdf"], key=f"pdf-{thread_key}")

if(uploaded_pdf):
    if(uploaded_pdf.name in thread_docs):
        st.sidebar.info(f'{uploaded_pdf.name} already processed for this chat!')

    else:
        with st.sidebar.status("Indexing pdf ...", expanded = True) as status_box:

            try:
                summary = ingest_pdf(uploaded_pdf.getvalue(), thread_id=thread_key, filename=uploaded_pdf.name)

                thread_docs[uploaded_pdf.name] = summary

                status_box.update(label="✅ PDF indexed!", state='complete', expanded=False)


            except ValueError as e:
                status_box.update(label=str(e), state='error')


st.sidebar.header("My Conversations")

if not threads:
    st.sidebar.write("No past conversations yet!")

else:
    for thread_id in threads:  
        col_open, col_delete = st.sidebar.columns([5, 1])

        if col_delete.button("🗑️", key=f"delete-{thread_id}"):
            delete_chat(thread_id)
            st.rerun()

        if col_open.button(get_thread_title(thread_id), key=str(thread_id), use_container_width=True):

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


# ------------ Main layout -----------
st.title("Multi Utility Chatbot") 


# ---------- loading the conversation history -------------
for message in st.session_state['message_history']:

    with st.chat_message(message['role']):
        st.markdown(message['content'])


# ------------- user input -------------
user_input = st.chat_input(placeholder = 'Ask about your document or use tools')

if(user_input):

    # ------------- user section UI ------------
    st.session_state['message_history'].append({'role':'user', 'content':user_input})
    with st.chat_message('user'):
        st.markdown(user_input)


    CONFIG = {
        'configurable':{'thread_id':st.session_state['thread_id']},
        'metadata':{'thread_id':st.session_state['thread_id']},
        'run_name':'chat_turn'
    }

    # ------------- tool using UI -------------
    with st.chat_message('ai'):
        status_holder = {'box':None}

        def stream_answer():
            for chunk, metadata in chatbot.stream(
                {'messages': [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode='messages'
            ):

                if isinstance(chunk, ToolMessage):
                    tool_name = getattr(chunk, 'name', 'tool')

                    if(status_holder['box'] is None):
                        status_holder['box'] = st.status(f'🔧using `{tool_name}` ...', expanded = True)
 
                    else:
                        status_holder['box'].update(label = f'🔧using `{tool_name}` ...', state = 'running', expanded = True)
    
                if isinstance(chunk, AIMessageChunk) and chunk.text:
                    yield str(chunk.text)

        ai_message = st.write_stream(stream_answer())

        if(status_holder['box'] is not None):
            status_holder['box'].update(label = "✅ Tool Finished", state = 'complete', expanded = False)

    st.session_state['message_history'].append({'role':'ai', 'content':ai_message})
    st.rerun()

doc_meta = thread_document_metadata(thread_key)

if doc_meta:
    st.caption(
        f"Document indexed: {doc_meta.get('filename')} "
        f"(chunks: {doc_meta.get('chunks')}, pages: {doc_meta.get('documents')})"
    )
