import streamlit as st
from utils import extract_pdf,create_vector_text

from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

st.set_page_config(page_title="help4code placement RAG")
st.title("help4code placement ready AI")

resume_file=st.file_uploader("Upload Resume(PDF)", type=["pdf"])
jd_text = st.text_area("Paste job description")

if st.button("Analyze"):
    if resume_file:
        #extract resume 
        resume_text = extract_pdf(resume_file)

        #combine resume +JD
        combine_text= resume_text + "\n\n"+ jd_text

        #create vector store
        vectorstore= create_vector_text(combine_text)
        retriver= vectorstore.as_retriever()

        #load and integrate Ollama LLM models
        llm= Ollama(model="gemma2:2b")

        #prompt templatr design
        prompt = ChatPromptTemplate.from_template("""
        You are an AI placement coach for help4code.
        Context:
        {context}

        provide:
        1. Skills Gap Analysis
        2. Missing Technology
        3. ATS Score (0-100)
        4. 10 technical questions
        5. Resume Improvement Suggestions

        """)
        chain=(
            {
                "context":retriver,
                "question": RunnablePassthrough()
            }
            | prompt
            | llm
            | StrOutputParser()
        )

        response = chain.invoke("Analyze resume against job description")

        st.subheader("Analysis Result")
        st.write(response)
    else:
        st.warning("Please upload resume and job description")