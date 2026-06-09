from __future__ import annotations

import pandas as pd
import streamlit as st

from .ui_export import render_export_module
from .ui_image import render_image_module
from .ui_text import render_text_module
from .ui_video import render_video_module


def initialize_session_state() -> None:
    st.session_state.setdefault("base_url_input", "")
    st.session_state.setdefault("history_base_url_select", "")
    st.session_state.setdefault("api_key_input", "")
    st.session_state.setdefault("available_models", [])
    st.session_state.setdefault(
        "model_catalog",
        {"all": [], "text": [], "image": [], "video": [], "unknown": []},
    )
    st.session_state.setdefault("selected_models", [])
    st.session_state.setdefault("history_loaded_for", "")
    st.session_state.setdefault("history_hint", "")
    st.session_state.setdefault("summary_df", pd.DataFrame())
    st.session_state.setdefault("raw_results_df", pd.DataFrame())
    st.session_state.setdefault("chat_model_select", "")
    st.session_state.setdefault("model_search_keyword", "")
    st.session_state.setdefault("chat_model_search_keyword", "")
    st.session_state.setdefault("chat_prompt", "请介绍一下你自己，并给出三条高性能 Python 异步编程建议。")
    st.session_state.setdefault("chat_output", "")
    st.session_state.setdefault("image_last_response", "")
    st.session_state.setdefault("video_task_id", "")
    st.session_state.setdefault("video_create_response", "")
    st.session_state.setdefault("video_query_response", "")
    st.session_state.setdefault("video_prompt", "A futuristic city street at night, cinematic camera movement")
    st.session_state.setdefault("video_size", "720P")
    st.session_state.setdefault("video_duration", 5)
    st.session_state.setdefault("video_image", "")
    st.session_state.setdefault("video_first_frame_image", "")
    st.session_state.setdefault("video_input_reference", "")
    st.session_state.setdefault("video_images_text", "")
    st.session_state.setdefault("video_audios_text", "")
    st.session_state.setdefault("video_videos_text", "")
    st.session_state.setdefault("video_metadata_json", "{}")
    st.session_state.setdefault("video_auto_poll", False)
    st.session_state.setdefault("video_poll_interval", 3)
    st.session_state.setdefault("video_poll_times", 8)


def main() -> None:
    st.set_page_config(page_title="LLM API Perf Tester", page_icon="📈", layout="wide")
    st.title("LLM API Perf Tester")
    st.write("测试兼容 OpenAI API 的 LLM 服务性能，支持文本、图像、视频接口调试。")

    initialize_session_state()
    tab_text, tab_image, tab_video, tab_export = st.tabs(["文本模型测试", "图像模型测试", "视频模型测试", "报告导出"])

    with tab_text:
        render_text_module()

    with tab_image:
        render_image_module(
            base_url=st.session_state.get("base_url_input", ""),
            api_key=st.session_state.get("api_key_input", ""),
            available_models=st.session_state.get("available_models", []),
            model_catalog=st.session_state.get("model_catalog", {}),
        )

    with tab_video:
        render_video_module(
            base_url=st.session_state.get("base_url_input", ""),
            api_key=st.session_state.get("api_key_input", ""),
            available_models=st.session_state.get("available_models", []),
            model_catalog=st.session_state.get("model_catalog", {}),
        )

    with tab_export:
        render_export_module()
