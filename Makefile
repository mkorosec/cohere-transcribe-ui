install:
	uv venv --python=3.12
	uv pip install "transformers[torch,audio] @ git+https://github.com/huggingface/transformers" starlette uvicorn python-multipart websockets "yt-dlp[default]"

run:
	.venv/bin/python server.py
