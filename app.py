import streamlit as st
import pickle

model = pickle.load(open('model.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

st.title("📧 Spam Email Classifier")
st.write("Enter any message below to check if it's spam or not.")

user_input = st.text_area("Your message:", height=150)

if st.button("Classify"):
    if user_input.strip():
        vec = vectorizer.transform([user_input])
        pred = model.predict(vec)[0]
        prob = model.predict_proba(vec)[0]
        if pred == 1:
            st.error(f"🚨 SPAM — {prob[1]*100:.1f}% confidence")
        else:
            st.success(f"✅ NOT SPAM — {prob[0]*100:.1f}% confidence")
    else:
        st.warning("Please enter a message first.")