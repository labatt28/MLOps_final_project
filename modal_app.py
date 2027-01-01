"""Modal deployment entrypoint for the Bank Marketing API and Gradio GUI."""

import os

import modal

APP_NAME = "bank-marketing-mlops"
IMAGE_NAME = os.getenv("IMAGE_NAME", "bank-marketing-api")
DOCKERHUB_USERNAME = os.getenv("DOCKERHUB_USERNAME", "abellera")
MODAL_WORKSPACE = os.getenv("MODAL_WORKSPACE", "abellerin")
IMAGE_TAG = os.getenv("IMAGE_TAG", "latest")
DEFAULT_API_URL = f"https://{MODAL_WORKSPACE}--{APP_NAME}-fastapi-app.modal.run"

app = modal.App(APP_NAME)

api_image = modal.Image.from_registry(f"{DOCKERHUB_USERNAME}/{IMAGE_NAME}:{IMAGE_TAG}")

gui_image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install(
        "fastapi>=0.115.0",
        "gradio>=5.0.0",
        "httpx>=0.28.0",
        "pydantic>=2.9.0",
    )
    .env({"API_URL": os.getenv("API_URL", DEFAULT_API_URL)})
    .add_local_dir("gui", remote_path="/root/gui")
    .add_local_file("mylib/__init__.py", remote_path="/root/mylib/__init__.py")
    .add_local_file("mylib/schema.py", remote_path="/root/mylib/schema.py")
)


@app.function(image=api_image, max_containers=1, scaledown_window=60)
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def fastapi_app():
    from api.main import app as web_app

    return web_app


@app.function(image=gui_image, scaledown_window=60)
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def gradio_app():
    import gradio as gr
    from fastapi import FastAPI

    from gui.app import build_demo

    demo = build_demo()
    return gr.mount_gradio_app(FastAPI(), demo, path="/")
