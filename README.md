# LLM API Perf Tester

一个面向 OpenAI 兼容接口的本地测试工具，提供以下能力：

- 文本模型流式压测与流式对话
- 图像接口调试（文生图、图生图、Chat 图像）
- 视频任务创建/查询与结果回查
- 结果聚合、图表分析、ZIP 报告导出

项目基于 Streamlit 构建 UI，使用 asyncio + aiohttp 执行异步请求，适合快速验证模型网关、供应商 API 或代理服务的稳定性和性能表现。

## 功能概览

### 文本测试

- 拉取模型：`GET /v1/models`
- 流式压测：`POST /v1/chat/completions`（`stream=true`）
- 指标统计：TTFT、TPOT、Total Time、token/s、Success Rate（Avg/P50/P99）
- 支持多模型、多轮次、并发压测
- 内置流式对话调试（同一协议链路）

### 图像测试

- 文生图：`POST /v1/images/generations`
- 图生图编辑：`POST /v1/images/edits`
- Chat 文生图：`POST /v1/chat/completions`
- Chat 参考图生成：`POST /v1/chat/completions`
- 自动解析 URL / base64 图片并落盘到 `artifacts/image/...`

### 视频测试

- 通用 HTTP 创建任务：默认按 TokenRouter `POST https://api.tokenrouter.com/v1/video/generations` 填充，也可手动输入请求 Method、URL、Headers、Body
- 通用 HTTP 查询/轮询：默认按 TokenRouter `GET https://api.tokenrouter.com/v1/video/generations/{task_id}` 填充，也可手动输入轮询 Method、URL 模板、Headers、Body 模板
- 支持用字段路径解析 `task_id`、`status`、`progress`、`result_url`
- 支持创建后自动轮询、并发创建、并发轮询与实时状态表
- 所有视频创建/轮询请求的参数、响应、耗时和错误会追加写入 `video_request_logs.jsonl`
- 保留 OpenAI 兼容快捷模式：`POST /v1/video/generations` 与 `GET /v1/video/generations/{task_id}`
- 支持创建后自动轮询、状态追踪、结果 URL 落盘
- 支持 Kling / Hailuo / Seedance / Happyhorse / Custom 工作流

### 报告导出

- 单 Base URL 报告导出（ZIP）
- 多 Base URL 对比报告导出（ZIP）
- 导出内容包含明细与模型汇总 CSV

## 技术栈

- Python 3.10+
- Streamlit
- FastAPI
- aiohttp
- pandas
- tiktoken
- uv / uvicorn

## 项目结构

- [app.py](app.py)：Streamlit 启动入口
- [api_server.py](api_server.py)：FastAPI 代理与调试页
- [start_all.sh](start_all.sh)：一键启动 Streamlit + FastAPI
- [perf_tester/ui.py](perf_tester/ui.py)：UI 总入口（四个 Tab）
- [perf_tester/ui_text.py](perf_tester/ui_text.py)：文本压测、对话、图表与历史
- [perf_tester/ui_image.py](perf_tester/ui_image.py)：图像测试与结果展示
- [perf_tester/ui_video.py](perf_tester/ui_video.py)：视频任务创建/查询与自动轮询
- [perf_tester/ui_export.py](perf_tester/ui_export.py)：报告导出
- [perf_tester/storage.py](perf_tester/storage.py)：CSV 读写与 schema 兼容
- [perf_tester/benchmark.py](perf_tester/benchmark.py)：模型拉取与流式请求执行

## 环境要求

1. Python >= 3.10
2. 已安装 uv

## 快速开始

### 1. 安装依赖

```bash
uv sync
```

### 2. 启动 Streamlit（推荐）

```bash
uv run streamlit run app.py
```

默认访问地址通常为 `http://localhost:8501`。

### 3. 启动 FastAPI 代理（可选）

```bash
uv run uvicorn api_server:app --host 0.0.0.0 --port 8002 --reload
```

可用接口：

- `GET /health`
- `GET /playground`
- `POST /proxy/chat/stream`

### 4. 一键启动两个服务

```bash
./start_all.sh
```

可选环境变量：

```bash
STREAMLIT_HOST=0.0.0.0 STREAMLIT_PORT=8501 API_HOST=0.0.0.0 API_PORT=8002 ./start_all.sh
```

按 `Ctrl+C` 可同时停止两个进程。

## 使用说明

### 文本模型压测

1. 在“文本模型测试”填写 Base URL 与 API Key。
2. 点击“拉取模型”。
3. 选择模型，设置并发与轮数，输入 Prompt。
4. 点击“开始压测”，查看汇总指标、图表和明细。

### 流式对话调试

在文本页下方“对话测试（流式）”中直接发送请求，可实时观察模型流输出并将结果写入结果 CSV。

### 图像与视频调试

分别在“图像模型测试”“视频模型测试”页操作，支持：

- 官方示例参数一键填充
- 原始 JSON 响应查看
- 任务历史回查
- 本地产物浏览（图片/视频）

### 报告导出

在“报告导出”页可导出：

- 单个 Base URL 报告
- 多个 Base URL 横向对比报告

## 数据文件

程序在项目根目录维护以下 CSV 文件（不存在时自动创建）：

- `history_config.csv`：连接配置与模型缓存
- `perf_test_results.csv`：文本压测/对话结果明细
- `task_status_history.csv`：图像/视频任务状态历史

图像和视频下载产物默认保存在：

- `artifacts/image/<provider>/<model>/...`
- `artifacts/video/<provider>/<model>/...`

## 指标定义

- `TTFT`：首个有效 token 延迟
- `TPOT`：首 token 后平均每 token 耗时
- `Total Time`：请求总耗时
- `token/s`：`total_tokens / total_time`
- `Success Rate`：成功请求占比

## 代理接口示例

`POST /proxy/chat/stream` 请求体示例：

```json
{
  "base_url": "https://your-api-host",
  "api_key": "sk-xxx",
  "model": "your-model",
  "prompt": "你好，请用三句话介绍你自己"
}
```

返回格式为 `text/event-stream`，可在浏览器 Network 面板观察 `data:` 分块。

## 注意事项

- `history_config.csv` 会保存 API Key 明文，仅建议在受控本地环境使用。
- Base URL 建议填写到服务根路径（无需手动加 `/v1`）。
- 如果网关不支持特定推理控制字段，工具会自动降级重试，尽量兼容更多模型实现。

## 常见问题

### 拉取模型失败

- 检查 Base URL 与 API Key 是否正确。
- 确认目标服务支持 `GET /v1/models`。

### 压测无 token 或成功率低

- 检查服务端是否按 SSE 标准返回 `data:` 行与 `[DONE]`。
- 检查上游限流、超时与模型可用状态。

### 图像/视频未保存本地产物

- 确认响应中是否包含可下载 URL 或有效 base64 数据。
- 检查目标 URL 是否可被当前机器访问。
