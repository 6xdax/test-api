from __future__ import annotations

import pandas as pd
import streamlit as st

from .ui_export import render_export_module
from .ui_datasets import render_dataset_module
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
    st.session_state.setdefault("model_search_keyword", "")


def main() -> None:
    st.set_page_config(page_title="LLM API Perf Tester", page_icon="📈", layout="wide")
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True
    )
    st.title("LLM API Perf Tester")
    st.write("测试兼容 OpenAI API 的 LLM 服务性能，支持文本、图像、视频接口调试。")

    initialize_session_state()
    tab_text, tab_image, tab_video, tab_datasets, tab_export = st.tabs(
        ["文本模型测试", "图像模型测试", "视频模型测试", "测试集管理", "报告导出"]
    )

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

    with tab_datasets:
        render_dataset_module()

    with tab_export:
        render_export_module()
