from __future__ import annotations

import pandas as pd
import streamlit as st

from .constants import DATASETS_DIR
from .datasets import (
    DATASET_TYPE_LABELS,
    DATASET_TYPES,
    cases_to_rows,
    dataset_type_filename,
    dataset_path_for_type,
    load_dataset_file,
    parse_uploaded_cases,
    save_dataset_csv,
)


EMPTY_ROWS_BY_TYPE = {
    "text": [
        {
            "type": "text",
            "case_id": "text_case_001",
            "case_name": "基础问答",
            "prompt": "用一句话解释什么是 API 延迟。",
            "tags": "smoke",
        },
    ],
    "image": [
        {
            "type": "image",
            "case_id": "image_case_001",
            "case_name": "基础图像生成",
            "prompt": "Draw an orange cat playing guitar on the moon.",
            "tags": "smoke,1024x1024",
        },
    ],
    "video": [
        {
            "type": "video",
            "case_id": "video_case_001",
            "MODEL_NAME": "dreamina-seedance-2-0-260128",
            "PROMPT_TEXT": "一大片白色的雏菊花田",
            "DURATION_VAL": "5",
        },
        {
            "type": "video",
            "case_id": "video_case_002",
            "MODEL_NAME": "other-model-v1",
            "PROMPT_TEXT": "赛博朋克风格城市",
            "DURATION_VAL": "10",
        },
    ],
}


def _rows_for_type(rows: list[dict[str, object]], source_type: str) -> list[dict[str, object]]:
    typed_rows = []
    for row in rows:
        item = dict(row)
        item["type"] = source_type
        typed_rows.append(item)
    return typed_rows


def render_dataset_module() -> None:
    st.subheader("测试集管理")
    st.caption("每种测试类型使用一个独立文件。执行文本、图像、视频测试时会从对应类型文件中加载用例。")

    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    st.write(f"保存目录: {DATASETS_DIR}")

    selected_type = st.segmented_control(
        "测试集类型",
        options=list(DATASET_TYPES),
        format_func=lambda value: DATASET_TYPE_LABELS.get(value, value),
        default="text",
        key="dataset_manager_type",
    ) or "text"
    dataset_path = dataset_path_for_type(selected_type)
    dataset_filename = dataset_type_filename(selected_type)

    upload_col, file_col = st.columns([1, 1])
    with upload_col:
        uploaded = st.file_uploader(
            f"上传{DATASET_TYPE_LABELS[selected_type]}测试集",
            type=["csv", "jsonl", "json"],
            key=f"dataset_manager_upload_{selected_type}",
        )
        st.text_input("保存文件", value=dataset_filename, disabled=True, key=f"dataset_manager_upload_name_{selected_type}")
        if uploaded is not None and st.button("保存上传文件", width="stretch", key="save_uploaded_dataset_btn"):
            try:
                cases = parse_uploaded_cases(uploaded.getvalue(), uploaded.name, default_type=selected_type)
                rows = _rows_for_type(cases_to_rows(cases), selected_type)
                saved = save_dataset_csv(dataset_filename, rows)
                st.success(f"已保存: {saved}")
                st.rerun()
            except Exception as exc:
                st.error(f"保存失败: {exc}")

    with file_col:
        st.text_input("当前类型文件", value=str(dataset_path), disabled=True, key=f"dataset_manager_path_{selected_type}")
        st.caption("保存时会覆盖当前类型文件。旧的自定义文件不会被删除，可手动迁移到对应类型文件。")

    rows = EMPTY_ROWS_BY_TYPE[selected_type]
    if dataset_path.exists():
        try:
            rows = _rows_for_type(cases_to_rows(load_dataset_file(dataset_path, default_type=selected_type)), selected_type)
        except Exception as exc:
            st.error(f"读取测试集失败: {exc}")
            rows = EMPTY_ROWS_BY_TYPE[selected_type]

    frame = pd.DataFrame(rows)
    edited = st.data_editor(
        frame,
        width="stretch",
        num_rows="dynamic",
        key=f"dataset_editor_{selected_type}",
    )

    action_col, sample_col = st.columns([1, 1])
    with action_col:
        if st.button("保存测试集", type="primary", width="stretch", key="save_dataset_editor_btn"):
            try:
                saved = save_dataset_csv(dataset_filename, _rows_for_type(edited.fillna("").to_dict("records"), selected_type))
                st.success(f"已保存: {saved}")
                st.rerun()
            except Exception as exc:
                st.error(f"保存失败: {exc}")
    with sample_col:
        st.download_button(
            "下载示例 CSV",
            data=pd.DataFrame(EMPTY_ROWS_BY_TYPE[selected_type]).to_csv(index=False).encode("utf-8"),
            file_name=dataset_filename,
            mime="text/csv",
            width="stretch",
        )

    st.markdown("#### Payload 模版示例")
    st.code(
        """{
  "model": "{{MODEL_NAME}}",
  "prompt": "{{PROMPT_TEXT}}",
  "metadata": {
    "duration": {{DURATION_VAL}}
  }
}""",
        language="json",
    )
