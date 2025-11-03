import streamlit as st
from Ngram_model import generate_sentence, bigram_model, trigram_model, fourgram_model
import pandas as pd

st.set_page_config(page_title="NGram Generator", page_icon="✨", layout="centered")

# --- UI ---
st.markdown("<h2 style='text-align:center;'>✨ N-Gram Text Generator ✨</h2>", unsafe_allow_html=True)
st.write("Type 2-3 starting words and select N to generate sentence.")

start_words = st.text_input("Enter starting words:", placeholder="example: she was")

ngram_option = st.selectbox("Choose N-gram Model", [2,3,4], index=1)

max_len = st.slider("Max sentence length", 5, 30, 12)

if st.button("Generate"):
    if len(start_words.strip().split()) < ngram_option-1:
        st.warning(f"Enter at least {ngram_option-1} starting words!")
    else:
        # choose model
        model = bigram_model if ngram_option==2 else trigram_model if ngram_option==3 else fourgram_model

        # output sentence
        sentence = model.generate_sentence(tuple(start_words.lower().split()), max_len=max_len)
        st.success(sentence)

        # TOP 5 next word predictions
        context = tuple(start_words.lower().split()[-(ngram_option-1):])
        preds = []
        for w in model.vocab:
            preds.append((w, model.prob(context, w)))
        preds = sorted(preds, key=lambda x: x[1], reverse=True)[:5]

        st.subheader("Top 5 Next Word Predictions:")
        df = pd.DataFrame(preds, columns=["word","probability"])
        st.table(df)
