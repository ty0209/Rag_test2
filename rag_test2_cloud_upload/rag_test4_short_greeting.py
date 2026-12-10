"""RAG_test4: 인사말 분기 + 간결 답변 + 성별 정확성 + 대화 기억 버전.

- 기존 rag_test4.py의 Ollama -> LangServe -> Streamlit 구성을 유지합니다.
- DOCX의 Q/A 묶음을 분리해 검색 시 질문과 가까운 한 묶음만 사용합니다.
- 모델이 여러 문장을 생성해도 화면에는 첫 번째 완결 문장만 표시합니다.
- 인사/감사/작별은 문서검색 및 LLM 호출 없이 간단히 답합니다.
- 이전 답변 번역은 문서를 검색하지 않고 대화 기록을 활용합니다.
- 입력/출력으로 외부 LLM API를 호출하지 않습니다.

실행:
  conda activate lama3_test
  cd /d C:\\streamlit\\langserve_demo_app
  poetry run streamlit run C:\\streamlit\\rag_test4_short.py
"""

import os
import re
import tempfile
from pathlib import Path

import streamlit as st
import tiktoken
from loguru import logger

from langchain_core.documents import Document
from langchain_core.messages import ChatMessage
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langserve import RemoteRunnable

# Cloud: Streamlit App settings > Secrets 에 아래와 같이 설정할 수 있습니다.
# LANGSERVE_URL = "https://현재-ngrok-주소.ngrok-free.dev/llm/"
# Streamlit Cloud는 최상위 Secrets 값을 환경변수로도 제공합니다.
# 로컬에서는 기존 127.0.0.1:8000 주소를 기본으로 사용합니다.
LANGSERVE_URL = os.getenv("LANGSERVE_URL", "http://127.0.0.1:8000/llm/")

# 문서에서 찾은 정보만 짧고 정확하게 답변하도록 강하게 제한합니다.
SYSTEM_RULES = """당신은 한국어 문서 기반 질의응답 챗봇입니다.
규칙:
1. 현재 질문에 직접 필요한 사실만 답하세요. 다른 연구나 이력은 설명하지 마세요.
2. 답변은 원칙적으로 한 문장, 짧게 작성하세요. 목록, 서론, 추가 설명은 금지합니다.
3. 김태연은 남성입니다. 김태연을 '그녀'라고 부르지 마세요. 이름이나 '그'를 사용하세요.
4. 문서에 없는 개인 정보는 추측하지 마세요.
5. '위의 답변을 영어로 바꿔줘'라는 요청은 이전 AI 답변의 의미를 영어 한 문장으로 번역하세요.
6. 질문이 일반상식이고 확실히 알고 있다면 간결하게 답변하세요.
"""


def tiktoken_len(text):
    return len(tiktoken.get_encoding("cl100k_base").encode(text))


def get_text(files):
    documents = []
    with tempfile.TemporaryDirectory() as temp_dir:
        for file in files:
            file_path = Path(temp_dir) / Path(file.name).name
            file_path.write_bytes(file.getvalue())
            suffix = file_path.suffix.lower()
            if suffix == ".pdf":
                loader = PyPDFLoader(str(file_path))
            elif suffix == ".docx":
                loader = Docx2txtLoader(str(file_path))
            else:
                continue
            documents.extend(loader.load())
            logger.info(f"문서 읽음: {file.name}")
    return documents


def get_text_chunks(documents):
    """Q&A 형식 문서는 질문별로 분리하고, 그 외 문서는 일반 청크로 분리."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=230,
        chunk_overlap=25,
        length_function=tiktoken_len,
    )
    result = []
    qa_start = re.compile(r"(?im)^\s*Q\s*\d+\s*[.)]\s*")
    for doc in documents:
        body = doc.page_content.replace("\r\n", "\n")
        matches = list(qa_start.finditer(body))
        if not matches:
            result.extend(splitter.split_documents([doc]))
            continue
        for index, match in enumerate(matches):
            end = matches[index + 1].start() if index + 1 < len(matches) else len(body)
            part = body[match.start():end].strip()
            # 마지막 문항 뒤의 일반 참고 문구는 검색 대상에서 제외
            part = re.split(r"(?m)^\s*참고\s*[:：]", part, maxsplit=1)[0].strip()
            if part:
                result.append(Document(page_content=part, metadata=dict(doc.metadata)))
    return result


@st.cache_resource(show_spinner=False)
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="jhgan/ko-sroberta-multitask",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def get_vectorstore(chunks):
    return FAISS.from_documents(chunks, load_embeddings())


def one_sentence(raw_text, question):
    """장문의 모델 출력이 화면에 나타나지 않도록 첫 번째 답변 문장만 표시."""
    text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"(?is)^.*?</think>", "", text) if "</think>" in text.lower() else text
    text = text.strip()
    text = re.sub(r"^(?:답변|answer)\s*[:：]\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^[\-*•\d.)\s]+(?=\S)", "", text)

    if "김태연" in question:
        # 모델이 문서의 성별과 반대인 대명사를 사용하면 이름으로 바로잡습니다.
        for wrong, correct in (
            ("그녀는", "김태연은"), ("그녀가", "김태연이"),
            ("그녀의", "김태연의"), ("그녀를", "김태연을"),
            ("그녀에게", "김태연에게"), ("그녀", "김태연"),
        ):
            text = text.replace(wrong, correct)

    lines = [s.strip() for s in text.splitlines() if s.strip()]
    if not lines:
        return "답변을 생성하지 못했습니다."
    text = lines[0]
    # 첫 문장 뒤에 추가 설명이 계속되어도 표시하지 않습니다.
    first_end = re.search(r"[.!?。](?=\s|$)", text)
    if first_end:
        text = text[:first_end.end()]
    return text.strip()



def get_smalltalk_response(question: str):
    """짧은 인사/감사/작별에는 문서 검색이나 LLM 호출을 하지 않습니다."""
    normalized = re.sub(r"[\s\.!?~～,，。！？]+", "", question).casefold()
    replies = {
        "안녕": "안녕하세요!",
        "안녕하세요": "안녕하세요!",
        "안뇽": "안녕하세요!",
        "하이": "안녕하세요!",
        "ㅎㅇ": "안녕하세요!",
        "hi": "안녕하세요!",
        "hello": "안녕하세요!",
        "반가워": "반가워요!",
        "반갑습니다": "반갑습니다!",
        "고마워": "천만에요!",
        "고마워요": "천만에요!",
        "감사합니다": "천만에요!",
        "감사해요": "천만에요!",
        "잘가": "다음에 또 만나요!",
        "안녕히계세요": "안녕히 가세요!",
    }
    return replies.get(normalized)

    normalized = re.sub(r"[\s?？]", "", question)

    if "김태연" in normalized and any(
        word in normalized for word in (
            "가족", "가족구성원", "가족관계"
        )
    ):
        return "김태연의 가족 구성원은 김병태, 이선희, 김희연, 김혜연 입니다."


def is_translation_followup(question: str) -> bool:
    """이전 답변을 번역해 달라는 요청은 문서 검색에서 제외합니다."""
    text = re.sub(r"\s+", "", question)
    refers_previous = any(x in text for x in ("위의답변", "방금답변", "이전답변", "그답변", "방금한말"))
    wants_translation = any(x in text for x in ("번역", "영어로", "영문으로"))
    return refers_previous and wants_translation

def main():
    st.set_page_config(page_title="Streamlit_remote_RAG", page_icon="📚")
    st.title("RAG_test4 :red[Q/A Chat] 📚")

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "retriever" not in st.session_state:
        st.session_state.retriever = None
    if "processed_files" not in st.session_state:
        st.session_state.processed_files = []

    with st.sidebar:
        uploaded_files = st.file_uploader(
            "Upload your file", type=["pdf", "docx"], accept_multiple_files=True
        )
        current_files = [(f.name, f.size) for f in (uploaded_files or [])]
        # 이전 DOCX의 벡터 DB를 새 문서로 착각하지 않도록 처리 상태 초기화.
        if current_files != st.session_state.processed_files:
            st.session_state.retriever = None

        if st.button("Process"):
            if not uploaded_files:
                st.warning("PDF 또는 DOCX 파일을 먼저 업로드하세요.")
            else:
                with st.spinner("문서 처리 중..."):
                    try:
                        documents = get_text(uploaded_files)
                        chunks = get_text_chunks(documents)
                        if not chunks:
                            st.error("문서에서 텍스트를 읽지 못했습니다.")
                        else:
                            store = get_vectorstore(chunks)
                            # 여러 문서를 한꺼번에 주지 않고 가장 관련 높은 한 묶음만 검색.
                            st.session_state.retriever = store.as_retriever(
                                search_type="similarity", search_kwargs={"k": 1}
                            )
                            st.session_state.processed_files = current_files
                            st.session_state.messages = []
                            st.success(f"문서 처리 완료 · 검색 묶음 {len(chunks)}개")
                    except Exception as exc:
                        st.error(f"문서 처리 오류: {exc}")

    for msg in st.session_state.messages:
        st.chat_message(msg.role).write(msg.content)

    if question := st.chat_input("메시지를 입력해 주세요"):
        # 먼저 이전 대화만 추출한 후 새 질문을 등록합니다.
        history_messages = st.session_state.messages[-6:]
        history = "\n".join(
            f"{'사용자' if m.role == 'user' else 'AI'}: {m.content}"
            for m in history_messages
        ) or "(이전 대화 없음)"
        st.session_state.messages.append(ChatMessage(role="user", content=question))
        st.chat_message("user").write(question)

        quick_answer = get_smalltalk_response(question)
        with st.chat_message("assistant"):
            if quick_answer is not None:
                # "안녕"은 문서 검색 및 Ollama 생성을 건너뜁니다.
                st.write(quick_answer)
                st.session_state.messages.append(
                    ChatMessage(role="assistant", content=quick_answer)
                )
                return

            translation_followup = is_translation_followup(question)
            if translation_followup:
                # 이전 대화가 이미 history에 있으므로 DOCX를 다시 검색하지 않습니다.
                context = "(이전 AI 답변의 번역 요청: 문서 검색 불필요)"
            elif st.session_state.retriever is not None:
                try:
                    docs = st.session_state.retriever.invoke(question)
                    context = "\n\n".join(doc.page_content for doc in docs)
                except Exception as exc:
                    st.error(f"문서 검색 오류: {exc}")
                    return
            else:
                context = "(검색 문서 없음)"

            prompt = ChatPromptTemplate.from_messages([
                ("system", SYSTEM_RULES),
                ("human", "[검색 문서]\n{context}\n\n[이전 대화]\n{history}\n\n[현재 질문]\n{question}\n\n[간결한 답변]"),
            ])
            chain = prompt | RemoteRunnable(LANGSERVE_URL) | StrOutputParser()
            with st.spinner("답변 생성 중..."):
                try:
                    raw_answer = chain.invoke({
                        "context": context,
                        "history": history,
                        "question": question,
                    })
                    answer = one_sentence(raw_answer, question)
                    st.write(answer)
                    st.session_state.messages.append(ChatMessage(role="assistant", content=answer))
                except Exception as exc:
                    st.error(f"LangServe 연결/응답 오류: {exc}")


if __name__ == "__main__":
    main()
