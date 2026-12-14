FROM python:3.12-slim
RUN pip install --no-cache-dir edge-tts==7.3.1
RUN useradd -m -u 1000 user
USER user
ENV PATH=/home/user/.local/bin:/usr/local/bin:$PATH TYCOON_HOSTED=1 TYCOON_AI_RUNTIME=/tmp/tycoon-ai EDGE_TTS=/usr/local/bin/edge-tts PYTHONUNBUFFERED=1
WORKDIR /app
COPY --chown=user bankassist ./bankassist
EXPOSE 10000
CMD ["python3","-u","-m","bankassist.ai_chat_server","--host","0.0.0.0","--port","10000"]
