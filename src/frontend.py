import streamlit as st
import requests

API_URL = st.secrets.get("API_URL", "http://localhost:8000/query")

st.title("RAG HR Chatbot")
if "history" not in st.session_state:
    st.session_state.history = []

query = st.text_input("Ask HR policy question:")
if st.button("Send") and query:
    st.session_state.history.append({"role":"user", "text": query})
    with st.spinner("Contacting backend..."):
        r = requests.post(API_URL, json={"q": query})
        r.raise_for_status()
        data = r.json()
    st.session_state.history.append({"role":"bot", "text": data["answer"], "sources": data["sources"]})

for msg in st.session_state.history[::-1]:
    if msg["role"] == "user":
        st.markdown(f"**You:** {msg['text']}")
    else:
        st.markdown(f"**Bot:** {msg['text']}")
        st.markdown(f"**Sources:** {msg.get('sources')}")
