import streamlit as st
from langchain_groq import ChatGroq

def render_chatbot(info):
    st.divider()
    st.subheader("💬 Ask the AQI Assistant")

    try:
        api_key = st.secrets["GROQ_API_KEY"]
    except Exception:
        st.error("Add GROQ_API_KEY to .streamlit/secrets.toml")
        return

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        st.chat_message(msg["role"]).write(msg["content"])

    question = st.chat_input("Ask about this AQI result")
    if not question:
        return

    st.chat_message("user").write(question)
    system = (
        "You are the assistant for an India AQI Prediction System. "
        "Answer only questions about air quality, AQI, pollutants, related "
        "health precautions and this project. For anything else, reply: "
        "'I can only help with AQI and this project.' "
        "Project details: a Random Forest model predicts AQI from state, area, "
        "prominent pollutant, number of monitoring stations and date. "
        "The app has Prediction, Compare Areas and Trends tabs. "
        "Do not invent scores or data you were not given. "
        f"Current prediction: {info}"
    )
    messages = [{"role": "system", "content": system}]
    messages += st.session_state.messages
    messages.append({"role": "user", "content": question})

    try:
        llm = ChatGroq(model="openai/gpt-oss-20b", api_key=api_key)
        answer = llm.invoke(messages).content
    except Exception as e:
        st.error(f"Groq error: {e}")
        return

    st.chat_message("assistant").write(answer)
    st.session_state.messages += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]