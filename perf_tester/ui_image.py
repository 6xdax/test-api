from __future__ import annotations

import asyncio
import json
import tempfile
import time
from pathlib import Path

import streamlit as st

from .constants import APP_DIR
from .image_models import (
    chat_generate_image,
    chat_generate_image_with_reference,
    decode_b64_image,
    edit_images,
    extract_image_outputs,
    generate_image,
)
from .ui_task_history import (
    now_compact,
    render_artifact_browser,
    render_task_history,
    save_image_outputs_to_local,
    save_task_history,
)


def _apply_image_official_example(provider: str, workflow: str) -> None:
    if provider == "OpenAI" and workflow == "文生图 /v1/images/generations":
        st.session_state["image_model_select"] = "openai/gpt-5-image"
        st.session_state["image_prompt"] = "Draw an orange cat playing guitar on the moon."
        st.session_state["image_size"] = "1024x1024"
        st.session_state["image_n"] = 2
        st.session_state["image_quality"] = "high"
        st.session_state["image_background"] = "transparent"
    elif provider == "DALL-E" and workflow == "图生图编辑 /v1/images/edits":
        st.session_state["image_model_select"] = "dall-e-2"
        st.session_state["image_prompt"] = "Replace the background color of the image with blue."
        st.session_state["image_size"] = "1024x1024"
        st.session_state["image_n"] = 1
    elif provider == "OpenAI" and workflow == "Chat 文生图 /v1/chat/completions":
        st.session_state["image_model_select"] = "openai/gpt-5-image"
        st.session_state["image_prompt"] = "Draw an orange cat playing guitar on the moon."
        st.session_state["image_size"] = "1024x1024"
    elif provider == "OpenAI" and workflow == "Chat 参考图生成 /v1/chat/completions":
        st.session_state["image_model_select"] = "openai/gpt-5-image"
        st.session_state["image_prompt"] = "Generate a high-definition wallpaper based on the style of this image."
        st.session_state["image_reference_url"] = "https://example.com/cat.jpg"
        st.session_state["image_size"] = "1024x1024"


def _render_image_outputs(outputs: list[dict[str, str]]) -> None:
    if not outputs:
        st.warning("未在响应中解析到图片 URL 或 b64_json 字段。")
        return

    preview_width = 420
    st.caption(f"解析到 {len(outputs)} 个图片输出")
    for index, item in enumerate(outputs, start=1):
        if item["type"] == "url":
            st.markdown(f"{index}. {item['value']}")
            st.image(item["value"], caption=f"Image {index}", width=preview_width)
        elif item["type"] == "b64_json":
            try:
                image_bytes = decode_b64_image(item["value"])
                st.image(image_bytes, caption=f"Image {index} (b64)", width=preview_width)
            except Exception as exc:
                st.error(f"第 {index} 张 base64 图片解码失败: {exc}")


def _create_temp_image_files(uploaded_files: list[object]) -> tuple[list[str], list[str]]:
    created_paths: list[str] = []
    errors: list[str] = []
    for uploaded in uploaded_files:
        name = getattr(uploaded, "name", "upload.png")
        suffix = Path(name).suffix or ".png"
        try:
            with tempfile.NamedTemporaryFile(prefix="img_edit_", suffix=suffix, delete=False) as handle:
                handle.write(uploaded.getbuffer())
                created_paths.append(handle.name)
        except Exception as exc:
            errors.append(f"写入临时文件失败: {name} - {exc}")
    return created_paths, errors


def _cleanup_temp_paths(paths: list[str]) -> None:
    for temp_path in paths:
        try:
            Path(temp_path).unlink(missing_ok=True)
        except Exception:
            continue


def render_image_module(base_url: str, api_key: str, available_models: list[str], model_catalog: dict[str, list[str]]) -> None:
    st.subheader("图像模型测试")
    st.caption("支持 /v1/images/generations、/v1/images/edits、/v1/chat/completions 的图像流程调试。")

    if not available_models:
        st.info("建议先在“文本模型测试”页点击“拉取模型”，然后在这里选择图像模型。")

    provider = st.selectbox("Image Provider", options=["OpenAI", "DALL-E", "Custom"], key="image_provider")

    mode = st.radio(
        "测试模式",
        options=[
            "文生图 /v1/images/generations",
            "图生图编辑 /v1/images/edits",
            "Chat 文生图 /v1/chat/completions",
            "Chat 参考图生成 /v1/chat/completions",
        ],
        horizontal=False,
        key="image_test_mode",
    )

    if st.button("一键填充官方示例参数", width="stretch", key="fill_image_example_btn"):
        _apply_image_official_example(provider, mode)
        st.rerun()

    preferred_image_models = model_catalog.get("image", []) if isinstance(model_catalog, dict) else []
    image_models = preferred_image_models or available_models or ["openai/gpt-5-image", "dall-e-2"]
    selected_model = st.selectbox("图像模型", options=image_models, key="image_model_select")

    prompt = st.text_area(
        "图像 Prompt",
        value="Draw an orange cat playing guitar on the moon.",
        height=120,
        key="image_prompt",
    )
    size = st.selectbox(
        "输出尺寸",
        options=["256x256", "512x512", "1024x1024", "1536x1024", "1024x1536"],
        index=2,
        key="image_size",
    )
    count = st.number_input("返回数量 n", min_value=1, max_value=8, value=1, step=1, key="image_n")

    quality = None
    background = None
    uploaded_files: list[object] = []
    reference_url = ""

    if mode == "文生图 /v1/images/generations":
        quality = st.selectbox("质量 quality", options=["", "low", "medium", "high"], key="image_quality")
        background = st.selectbox(
            "背景 background",
            options=["", "transparent", "white", "black"],
            key="image_background",
        )

    if mode == "图生图编辑 /v1/images/edits":
        uploaded_files = st.file_uploader(
            "上传图片（支持多图）",
            type=["png", "jpg", "jpeg", "webp", "gif"],
            accept_multiple_files=True,
            key="image_edit_uploads",
        )
        st.caption("/v1/images/edits 需要 multipart/form-data 上传文件。")

    if mode == "Chat 参考图生成 /v1/chat/completions":
        reference_url = st.text_input(
            "参考图 URL",
            value="https://example.com/cat.jpg",
            key="image_reference_url",
        ).strip()

    if st.button("执行图像测试", type="primary", width="stretch", key="run_image_test"):
        if not base_url.strip():
            st.error("请先填写 Base URL")
            return
        if not api_key.strip():
            st.error("请先填写 API Key")
            return
        if not selected_model.strip():
            st.error("请选择图像模型")
            return
        if not prompt.strip():
            st.error("Prompt 不能为空")
            return

        response_payload: dict[str, object]
        try:
            with st.spinner("正在请求图像接口..."):
                started_at = time.perf_counter()
                if mode == "文生图 /v1/images/generations":
                    response_payload = asyncio.run(
                        generate_image(
                            base_url=base_url,
                            api_key=api_key,
                            model=selected_model,
                            prompt=prompt,
                            n=int(count),
                            size=size,
                            quality=quality or None,
                            background=background or None,
                        )
                    )
                elif mode == "图生图编辑 /v1/images/edits":
                    if not uploaded_files:
                        st.error("请至少上传一张图片")
                        return
                    temp_paths, write_errors = _create_temp_image_files(uploaded_files)
                    if write_errors:
                        for item in write_errors:
                            st.error(item)
                        _cleanup_temp_paths(temp_paths)
                        return
                    try:
                        response_payload = asyncio.run(
                            edit_images(
                                base_url=base_url,
                                api_key=api_key,
                                model=selected_model,
                                prompt=prompt,
                                image_paths=temp_paths,
                                n=int(count),
                                size=size,
                            )
                        )
                    finally:
                        _cleanup_temp_paths(temp_paths)
                elif mode == "Chat 文生图 /v1/chat/completions":
                    response_payload = asyncio.run(
                        chat_generate_image(
                            base_url=base_url,
                            api_key=api_key,
                            model=selected_model,
                            prompt=prompt,
                            size=size,
                        )
                    )
                else:
                    if not reference_url:
                        st.error("请填写参考图 URL")
                        return
                    response_payload = asyncio.run(
                        chat_generate_image_with_reference(
                            base_url=base_url,
                            api_key=api_key,
                            model=selected_model,
                            prompt=prompt,
                            image_url=reference_url,
                            detail="high",
                            size=size,
                        )
                    )
                image_elapsed = round(time.perf_counter() - started_at, 3)
            st.success("图像接口调用完成")
        except Exception as exc:
            st.error(f"图像测试失败: {exc}")
            return

        st.session_state["image_last_response"] = json.dumps(response_payload, ensure_ascii=False, indent=2)
        outputs = extract_image_outputs(response_payload)
        generated_task_id = f"image_{now_compact()}"
        all_urls, local_paths = save_image_outputs_to_local(
            outputs=outputs,
            provider=provider,
            model=selected_model,
            task_id=generated_task_id,
        )
        first_url = ""
        for item in outputs:
            if item.get("type") == "url" and item.get("value"):
                first_url = str(item["value"])
                break

        save_task_history(
            source="image",
            provider=provider,
            workflow=mode,
            base_url=base_url,
            model=selected_model,
            payload=response_payload,
            task_id=generated_task_id,
            status="SUCCESS",
            progress="100%",
            duration_seconds=image_elapsed,
            result_url=first_url,
            result_urls="|".join(all_urls),
            artifact_paths="|".join(local_paths),
        )
        if local_paths:
            st.caption(f"已保存本地产物 {len(local_paths)} 个，目录: {APP_DIR / 'artifacts'}")
        _render_image_outputs(outputs)

    with st.expander("最后一次图像接口原始响应 JSON"):
        raw_response = st.session_state.get("image_last_response", "")
        if raw_response:
            st.code(raw_response, language="json")
        else:
            st.caption("尚未执行图像测试。")

    with st.expander("图像任务状态历史列表（本地）"):
        render_task_history("image")

    with st.expander("图像产物文件浏览器"):
        render_artifact_browser("image")
