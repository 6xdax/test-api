from __future__ import annotations

import asyncio
import json
import time

import streamlit as st

from .ui_task_history import render_artifact_browser, render_task_history, save_task_history, save_video_result_to_local
from .video_models import create_video_task, parse_task_id, parse_task_info, query_video_task


def _apply_video_official_example(provider: str, workflow: str) -> None:
    if provider == "Hailuo" and workflow == "Text to Video":
        st.session_state["video_model_select"] = "MiniMax-Hailuo-2.3"
        st.session_state["video_prompt"] = "A white fox running across a snowy field, cinematic motion and soft lighting"
        st.session_state["video_size"] = "768P"
        st.session_state["video_duration"] = 6
        st.session_state["video_metadata_json"] = "{}"
    elif provider == "Hailuo" and workflow == "Image to Video":
        st.session_state["video_model_select"] = "I2V-01"
        st.session_state["video_prompt"] = "A subtle blink, gentle head movement, and a slow push-in camera"
        st.session_state["video_first_frame_image"] = "https://example.com/source.png"
        st.session_state["video_size"] = "768P"
        st.session_state["video_duration"] = 6
        st.session_state["video_metadata_json"] = "{}"
    elif provider == "Kling" and workflow == "Text to Video":
        st.session_state["video_model_select"] = "kling-v3"
        st.session_state["video_prompt"] = "A silver robot walking through a rainy neon alley"
        st.session_state["video_size"] = "720P"
        st.session_state["video_duration"] = 5
        st.session_state["video_metadata_json"] = '{\n  "mode": "pro",\n  "aspect_ratio": "16:9",\n  "sound": "on",\n  "negative_prompt": "blurry, low quality"\n}'
    elif provider == "Kling" and workflow == "Image to Video":
        st.session_state["video_model_select"] = "kling-v2-6"
        st.session_state["video_prompt"] = "The girl smiles slightly and the camera slowly pushes in"
        st.session_state["video_image"] = "https://example.com/portrait.png"
        st.session_state["video_size"] = "720P"
        st.session_state["video_duration"] = 5
        st.session_state["video_metadata_json"] = '{\n  "mode": "pro",\n  "sound": "off",\n  "negative_prompt": "flicker, blur"\n}'
    elif provider == "Seedance" and workflow == "Text to Video":
        st.session_state["video_model_select"] = "doubao-seedance-1-0-lite-t2v"
        st.session_state["video_prompt"] = "A vintage sports car driving along a coastal road at sunset"
        st.session_state["video_size"] = "1080P"
        st.session_state["video_duration"] = 5
        st.session_state["video_metadata_json"] = '{\n  "duration": 5,\n  "resolution": "1080p",\n  "ratio": "16:9",\n  "generate_audio": true\n}'
    elif provider == "Seedance" and workflow == "Image to Video":
        st.session_state["video_model_select"] = "doubao-seedance-1-0-lite-i2v"
        st.session_state["video_prompt"] = "The subject looks up toward the camera while hair moves gently in the wind"
        st.session_state["video_images_text"] = "https://example.com/input-image.png"
        st.session_state["video_size"] = "720P"
        st.session_state["video_duration"] = 5
        st.session_state["video_metadata_json"] = '{\n  "duration": 5,\n  "resolution": "720p",\n  "ratio": "9:16"\n}'
    elif provider == "Seedance" and workflow == "Seedance Multimodal":
        st.session_state["video_model_select"] = "dreamina-seedance-2-0-260128"
        st.session_state["video_prompt"] = "Use the first-person POV framing from [Video 1] throughout, and use [Audio 1] as the background music throughout. First-person POV fruit tea promotional ad."
        st.session_state["video_images_text"] = "https://ark-doc.tos-ap-southeast-1.bytepluses.com/doc_image/r2v_tea_pic1.jpg\nhttps://ark-doc.tos-ap-southeast-1.bytepluses.com/doc_image/r2v_tea_pic2.jpg"
        st.session_state["video_audios_text"] = "https://ark-doc.tos-ap-southeast-1.bytepluses.com/doc_audio/r2v_tea_audio1.mp3"
        st.session_state["video_videos_text"] = "https://ark-doc.tos-ap-southeast-1.bytepluses.com/doc_video/r2v_tea_video1.mp4"
        st.session_state["video_size"] = "1080P"
        st.session_state["video_duration"] = 10
        st.session_state["video_metadata_json"] = '{\n  "duration": 10,\n  "resolution": "1080p"\n}'
    elif provider == "Happyhorse" and workflow == "Text to Video":
        st.session_state["video_model_select"] = "happyhorse-1.0-t2v"
        st.session_state["video_prompt"] = "An astronaut cat dances on the moon, sci-fi style, high definition."
        st.session_state["video_size"] = "1920*1080"
        st.session_state["video_duration"] = 5
        st.session_state["video_metadata_json"] = "{}"
    elif provider == "Happyhorse" and workflow == "Image to Video":
        st.session_state["video_model_select"] = "happyhorse-1.0-i2v"
        st.session_state["video_prompt"] = "Make the cat in the picture move naturally and smoothly."
        st.session_state["video_input_reference"] = "https://example.com/images/cat.png"
        st.session_state["video_size"] = "720P"
        st.session_state["video_duration"] = 5
        st.session_state["video_metadata_json"] = "{}"


def _split_url_lines(raw_text: str) -> list[str]:
    return [line.strip() for line in raw_text.splitlines() if line.strip()]


def _parse_metadata_json(raw_text: str) -> dict[str, object]:
    text = raw_text.strip()
    if not text:
        return {}
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("metadata 必须是 JSON 对象")
    return parsed


def _extract_video_generation_duration_seconds(payload: object) -> float | None:
    if not isinstance(payload, dict):
        return None
    data = payload.get("data")
    if not isinstance(data, dict):
        return None
    created_at = data.get("created_at")
    updated_at = data.get("updated_at")
    if isinstance(created_at, (int, float)) and isinstance(updated_at, (int, float)) and updated_at >= created_at:
        return round(float(updated_at - created_at), 3)
    return None


def render_video_module(base_url: str, api_key: str, available_models: list[str], model_catalog: dict[str, list[str]]) -> None:
    st.subheader("视频模型测试")
    st.caption("支持创建视频任务 POST /v1/video/generations 与查询任务 GET /v1/video/generations/{task_id}。")

    provider = st.selectbox(
        "Provider",
        options=["Kling", "Hailuo", "Seedance", "Happyhorse", "Custom"],
        key="video_provider",
    )

    default_models = {
        "Kling": ["kling-v3", "kling-v2-6"],
        "Hailuo": ["MiniMax-Hailuo-2.3", "I2V-01"],
        "Seedance": ["doubao-seedance-1-0-lite-t2v", "doubao-seedance-1-0-lite-i2v", "dreamina-seedance-2-0-260128"],
        "Happyhorse": ["happyhorse-1.0-t2v", "happyhorse-1.0-i2v"],
        "Custom": [],
    }

    workflow = st.radio(
        "工作流",
        options=["Text to Video", "Image to Video", "Seedance Multimodal"],
        key="video_workflow",
    )

    if st.button("一键填充官方示例参数", width="stretch", key="fill_video_example_btn"):
        _apply_video_official_example(provider, workflow)
        st.rerun()

    preferred_video_models = model_catalog.get("video", []) if isinstance(model_catalog, dict) else []
    model_options = preferred_video_models[:] if preferred_video_models else (available_models[:] if available_models else [])
    for candidate in default_models.get(provider, []):
        if candidate not in model_options:
            model_options.append(candidate)
    if not model_options:
        model_options = ["kling-v3"]

    selected_model = st.selectbox("视频模型", options=model_options, key="video_model_select")
    prompt = st.text_area(
        "视频 Prompt",
        height=110,
        key="video_prompt",
    )

    size = st.text_input("size", key="video_size")
    duration = st.number_input("duration (seconds)", min_value=1, max_value=30, step=1, key="video_duration")

    image_input = st.text_input("image (Kling 常用)", key="video_image")
    first_frame_image = st.text_input("first_frame_image (Hailuo 常用)", key="video_first_frame_image")
    input_reference = st.text_input("input_reference (Happyhorse 常用)", key="video_input_reference")

    images_text = st.text_area(
        "images (Seedance 等，多行 URL)",
        height=80,
        key="video_images_text",
    )
    audios_text = st.text_area("audios (多行 URL)", height=60, key="video_audios_text")
    videos_text = st.text_area("videos (多行 URL)", height=60, key="video_videos_text")

    default_metadata = {
        "Kling": '{\n  "mode": "pro",\n  "aspect_ratio": "16:9",\n  "sound": "on"\n}',
        "Hailuo": "{}",
        "Seedance": '{\n  "duration": 5,\n  "resolution": "720p",\n  "ratio": "16:9"\n}',
        "Happyhorse": "{}",
        "Custom": "{}",
    }
    if not st.session_state.get("video_metadata_json", "").strip():
        st.session_state["video_metadata_json"] = default_metadata.get(provider, "{}")
    metadata_input = st.text_area(
        "metadata (JSON object)",
        height=140,
        key="video_metadata_json",
    )

    poll_col, interval_col, max_col = st.columns([1, 1, 1])
    with poll_col:
        auto_poll = st.checkbox("创建后自动轮询", key="video_auto_poll")
    with interval_col:
        poll_interval = st.number_input("轮询间隔(秒)", min_value=1, max_value=30, step=1, key="video_poll_interval")
    with max_col:
        poll_times = st.number_input("最大轮询次数", min_value=1, max_value=30, step=1, key="video_poll_times")

    create_col, query_col = st.columns(2)

    with create_col:
        if st.button("创建视频任务", type="primary", width="stretch", key="create_video_task_btn"):
            if not base_url.strip():
                st.error("请先填写 Base URL")
                return
            if not api_key.strip():
                st.error("请先填写 API Key")
                return
            if not selected_model.strip():
                st.error("视频模型不能为空")
                return
            if not prompt.strip():
                st.error("Prompt 不能为空")
                return

            try:
                metadata = _parse_metadata_json(metadata_input)
            except Exception as exc:
                st.error(f"metadata JSON 解析失败: {exc}")
                return

            payload: dict[str, object] = {
                "model": selected_model,
                "prompt": prompt,
                "size": size,
                "duration": int(duration),
            }

            if metadata:
                payload["metadata"] = metadata
            if image_input.strip():
                payload["image"] = image_input.strip()
            if first_frame_image.strip():
                payload["first_frame_image"] = first_frame_image.strip()
            if input_reference.strip():
                payload["input_reference"] = input_reference.strip()

            images = _split_url_lines(images_text)
            audios = _split_url_lines(audios_text)
            videos = _split_url_lines(videos_text)
            if images:
                payload["images"] = images
            if audios:
                payload["audios"] = audios
            if videos:
                payload["videos"] = videos

            with st.spinner("正在创建视频任务..."):
                try:
                    started_at = time.perf_counter()
                    created = asyncio.run(create_video_task(base_url=base_url, api_key=api_key, payload=payload))
                    create_elapsed = round(time.perf_counter() - started_at, 3)
                except Exception as exc:
                    st.error(f"创建失败: {exc}")
                    return

            st.session_state["video_create_response"] = json.dumps(created, ensure_ascii=False, indent=2)
            task_id = parse_task_id(created)
            if task_id:
                st.session_state["video_task_id"] = task_id
                st.success(f"创建成功，task_id: {task_id}")
            else:
                st.warning("创建成功，但未解析到 task_id，请查看原始响应。")

            save_task_history(
                source="video",
                provider=provider,
                workflow=workflow,
                base_url=base_url,
                model=selected_model,
                payload=created,
                task_id=task_id,
                status="SUBMITTED",
                progress="0%",
                duration_seconds=create_elapsed,
            )

            if auto_poll and task_id:
                terminal_status = {"SUCCESS", "FAILURE"}
                current_payload = {}
                for _ in range(int(poll_times)):
                    try:
                        poll_started = time.perf_counter()
                        current_payload = asyncio.run(query_video_task(base_url=base_url, api_key=api_key, task_id=task_id))
                        poll_elapsed = round(time.perf_counter() - poll_started, 3)
                    except Exception as exc:
                        st.error(f"自动轮询失败: {exc}")
                        break
                    st.session_state["video_query_response"] = json.dumps(current_payload, ensure_ascii=False, indent=2)
                    info = parse_task_info(current_payload)
                    duration_seconds = _extract_video_generation_duration_seconds(current_payload) or poll_elapsed
                    artifact_path = ""
                    if (info.get("status") or "").upper() in {"SUCCESS", "SUCCEEDED"} and info.get("result_url"):
                        artifact_path = save_video_result_to_local(
                            provider=provider,
                            model=selected_model,
                            task_id=task_id,
                            result_url=str(info.get("result_url", "")),
                        )
                    save_task_history(
                        source="video",
                        provider=provider,
                        workflow=workflow,
                        base_url=base_url,
                        model=selected_model,
                        payload=current_payload,
                        task_id=task_id,
                        status=info.get("status", ""),
                        progress=info.get("progress", ""),
                        duration_seconds=duration_seconds,
                        result_url=info.get("result_url", ""),
                        result_urls=info.get("result_url", ""),
                        artifact_paths=artifact_path,
                    )
                    st.info(f"轮询状态: {info.get('status') or 'UNKNOWN'} | 进度: {info.get('progress') or 'N/A'}")
                    if (info.get("status") or "").upper() in terminal_status:
                        break
                    time.sleep(int(poll_interval))

    with query_col:
        st.text_input("task_id", key="video_task_id")
        if st.button("查询视频任务", width="stretch", key="query_video_task_btn"):
            if not base_url.strip():
                st.error("请先填写 Base URL")
                return
            if not api_key.strip():
                st.error("请先填写 API Key")
                return
            task_id = st.session_state.get("video_task_id", "").strip()
            if not task_id:
                st.error("请先输入 task_id")
                return

            with st.spinner("正在查询任务..."):
                try:
                    query_started = time.perf_counter()
                    queried = asyncio.run(query_video_task(base_url=base_url, api_key=api_key, task_id=task_id))
                    query_elapsed = round(time.perf_counter() - query_started, 3)
                except Exception as exc:
                    st.error(f"查询失败: {exc}")
                    return
            st.session_state["video_query_response"] = json.dumps(queried, ensure_ascii=False, indent=2)
            info = parse_task_info(queried)
            duration_seconds = _extract_video_generation_duration_seconds(queried) or query_elapsed
            artifact_path = ""
            if (info.get("status") or "").upper() in {"SUCCESS", "SUCCEEDED"} and info.get("result_url"):
                artifact_path = save_video_result_to_local(
                    provider=provider,
                    model=selected_model,
                    task_id=task_id,
                    result_url=str(info.get("result_url", "")),
                )
            save_task_history(
                source="video",
                provider=provider,
                workflow=workflow,
                base_url=base_url,
                model=selected_model,
                payload=queried,
                task_id=task_id,
                status=info.get("status", ""),
                progress=info.get("progress", ""),
                duration_seconds=duration_seconds,
                result_url=info.get("result_url", ""),
                result_urls=info.get("result_url", ""),
                artifact_paths=artifact_path,
            )
            if info.get("status"):
                st.success(f"状态: {info['status']} | 进度: {info.get('progress') or 'N/A'}")
            if info.get("result_url"):
                st.markdown(f"result_url: {info['result_url']}")

    with st.expander("创建任务原始响应 JSON"):
        create_raw = st.session_state.get("video_create_response", "")
        if create_raw:
            st.code(create_raw, language="json")
        else:
            st.caption("尚未创建任务。")

    with st.expander("查询任务原始响应 JSON"):
        query_raw = st.session_state.get("video_query_response", "")
        if query_raw:
            st.code(query_raw, language="json")
        else:
            st.caption("尚未查询任务。")

    with st.expander("视频任务状态历史列表（本地）"):
        render_task_history("video")

    with st.expander("视频产物文件浏览器"):
        render_artifact_browser("video")
