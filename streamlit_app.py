import streamlit as st
from agents.inventory_agent import run_inventory_agent

# Page setup
st.set_page_config(page_title="Smart Inventory Agent", layout="centered")
st.title("📦 Smart Inventory Agent")
st.markdown("Ask inventory-related questions and get intelligent responses from your autonomous agent.")

# Initialize chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Input form
with st.form("query_form"):
    user_input = st.text_input("Enter your inventory query:", "")
    submitted = st.form_submit_button("Submit")

# Handle submission
if submitted and user_input:
    response = run_inventory_agent(user_input)
    output = response.get("output") if isinstance(response, dict) else response
    st.session_state.chat_history.append(("You", user_input))
    st.session_state.chat_history.append(("Agent", output))

# Display chat history
if st.session_state.chat_history:
    st.subheader("Conversation History")
    for speaker, message in st.session_state.chat_history:
        st.markdown(f"**{speaker}:** {message}")
