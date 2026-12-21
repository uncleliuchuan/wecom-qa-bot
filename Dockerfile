FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 语义向量 / 重排（可选，体积较大）：安装失败不阻断主镜像构建。
# 用 hf-mirror 镜像下载模型并固化进镜像，避免运行时依赖境外网络。
COPY requirements-embed.txt .
# 语义向量轻量依赖（onnxruntime + tokenizers，不依赖 torch）。
# 用清华 pypi 源（国内快，实测 6MB/s）；境外源会卡几十分钟。
RUN pip install --no-cache-dir -r requirements-embed.txt \
      -i https://pypi.tuna.tsinghua.edu.cn/simple/ \
      --trusted-host pypi.tuna.tsinghua.edu.cn \
    || echo "WARN: embedding deps install failed, will fallback to hash vector"
# 模型文件（bge-small-zh-v1.5 ONNX ~91MB）不进镜像，由部署时挂载 ./models 提供，
# 避免镜像臃肿；见 README 部署章节。

COPY src/ ./src/
COPY scripts/ ./scripts/

# 知识库数据目录：上传文件、向量库、本地项目都放这里，部署时用 -v 挂载以持久化
RUN mkdir -p /app/data/uploads /app/data/projects /app/data/kb.sqlite3.d /app/projects

ENV PYTHONUNBUFFERED=1 \
    KB_UPLOAD_DIR=/app/data/uploads \
    KB_PROJECT_DIR=/app/data/projects \
    VECTOR_DB_PATH=/app/data/kb.sqlite3

EXPOSE 8000

# 主服务：FastAPI（含 /kb 知识库管理页 + 企微回调）
# 长连接模式请另起容器：python scripts/run_aibot.py
CMD ["uvicorn", "src.server:app", "--host", "0.0.0.0", "--port", "8000"]
