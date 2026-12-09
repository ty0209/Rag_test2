# RAG Example 5 — Streamlit Community Cloud

이 저장소는 PPT 501~505페이지의 GitHub + Streamlit Cloud 배포용입니다.

## 폴더 구조
- `rag_test4_short_greeting.py`: 인사 분기, 짧은 답변, History, PDF/DOCX 업로드를 포함한 RAG UI
- `requirements.txt`: Streamlit Cloud 설치용 파이썬 패키지
- `.gitignore`: 사용자 문서, 비밀 설정 및 대용량 모델 업로드 방지

## 먼저 사용자 PC에서 실행
1. Ollama CPU 서버: `set OLLAMA_LLM_LIBRARY=cpu_avx2` 후 `ollama serve`
2. LangServe: `cd /d C:\streamlit\langserve_demo_app` 후 `poetry run langchain serve`
3. ngrok: `cd /d C:\streamlit` 후 `ngrok.exe http 8000`
4. `https://<ngrok-domain>/docs`가 열리는지 확인

## Streamlit Community Cloud 설정
1. GitHub 저장소에 이 폴더 안의 파일들을 업로드합니다 (ZIP 자체를 업로드하지 마세요).
2. https://share.streamlit.io 에서 Create app → GitHub 저장소 선택.
3. Main file path: `rag_test4_short_greeting.py`.
4. Advanced settings → Python 3.11 선택.
5. Advanced settings → Secrets에 아래 값을 넣습니다 (실제 Forwarding 도메인으로 변경):

   `LANGSERVE_URL = "https://<ngrok-domain>/llm/"`

6. Deploy. 앱에서는 DOCX를 별도 업로드해 Process를 클릭합니다.

## 주의
- `localhost:8000`은 Cloud 서버의 localhost여서 사용자 PC의 LangServe로 연결되지 않습니다.
- ngrok 터널을 8501이 아닌 **8000**에 연결해야 합니다. Cloud가 8501 Streamlit UI를 제공합니다.
- PC가 꺼지거나 ngrok이 종료되면 Cloud 화면은 떠도 AI 응답은 실패합니다.
- 무료 ngrok 도메인은 실행 상태/설정에 따라 달라질 수 있습니다. 바뀌면 Cloud Secrets 값을 수정하세요.
- 공개 GitHub에 전화번호·개인정보 파일·API 토큰·GGUF 모델을 올리지 마세요.
- Cloud 무료 환경에서 Torch/한국어 임베딩 모델 초기 설치 또는 메모리 사용량으로 문제가 생길 수 있습니다. 설치 오류가 나면 Cloud 관리 화면의 로그로 의존성 버전을 조정해야 합니다.
- 앱이 외부 사용자의 질문을 사용자의 PC에 전달하는 구조이므로 공개범위와 무단 호출에 주의하세요.
