.PHONY: install install-server-models run

install:
	uv venv --allow-existing --python=3.12
	uv pip install "onnxruntime>=1.24,<2" numpy huggingface-hub tokenizers starlette uvicorn python-multipart websockets "yt-dlp[default]"

install-server-models: install
	uv pip install "transformers[torch,audio] @ git+https://github.com/huggingface/transformers" accelerate

run:
	.venv/bin/python server.py
