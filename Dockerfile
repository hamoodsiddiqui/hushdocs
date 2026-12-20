# HushDocs in a container (CPU only).
# NOTE: written for v1.0 but NOT built or run on the development machine
# (no Docker there). Treat it as a starting point; GPU use needs a CUDA
# base image and a CUDA torch build instead.
#
#   docker build -t mcp-rag .
#   # index a folder of PDFs (first run downloads ~3 GB of models into the cache volume)
#   docker run --rm -v mcp-rag-cache:/cache -v mcp-rag-data:/work/data \
#       -v "$HOME/papers:/docs:ro" mcp-rag index /docs
#   # MCP server over stdio (-i keeps stdin open); point your client's "command" at this
#   docker run -i --rm -v mcp-rag-cache:/cache -v mcp-rag-data:/work/data \
#       -v "$HOME/papers:/docs:ro" -e MCP_RAG_ALLOWED_DIRS=/docs mcp-rag serve
FROM python:3.11-slim

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    LLAMA_INDEX_CACHE_DIR=/cache \
    HF_HOME=/cache/hf \
    MCP_RAG_STATE_DIR=/work/data/state \
    MCP_RAG_MASK_CONFIG=/work/data/mask.toml

# Shared libraries OpenCV (RapidOCR) needs
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install . && python -m spacy download en_core_web_lg

# Not root. The index (default path data/index/qdrant, relative to the
# working folder) and the session mappings live in the /work/data volume.
RUN useradd --create-home app && mkdir -p /cache /work/data && chown app /cache /work/data
USER app
WORKDIR /work

# Models download on first use into /cache; set HF_HUB_OFFLINE=1 after that.
ENV HF_HUB_OFFLINE=0
VOLUME ["/cache", "/work/data"]
ENTRYPOINT ["mcp-rag"]
CMD ["--help"]
