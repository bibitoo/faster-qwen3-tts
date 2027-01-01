# faster-qwen3-tts 语音服务（GPT-SoVITS 兼容接口）

在 [faster-qwen3-tts](https://github.com/bibitoo/faster-qwen3-tts)（Qwen3-TTS 的实时推理加速实现）之上开发的本地 HTTP 语音合成服务，
接口与 [GPT-SoVITS `server.py`](https://github.com/bibitoo/GPT-SoVITS) 对齐：
支持**音色列表 / 上传注册 / 删除**、**chunk 级真流式合成**、以及浏览器端**音色试音台**。

服务代码直接位于本仓库的 `faster_qwen3_tts.server` 子包内，复用本仓库的 `FasterQwen3TTS`（torch/CUDA graph）与
`GGMLQwen3TTS`（qwentts.cpp）推理后端，无需额外安装推理框架。

---

## 目录结构

```
server.py                              启动入口（python server.py ...）
faster_qwen3_tts/
  server/
    __init__.py
    cli.py                             参数解析、模型加载、uvicorn 启动
    config.py                          Settings（环境变量 / CLI 配置）
    engine.py                          推理封装（torch / ggml 后端；Base / CustomVoice / VoiceDesign）与克隆 prompt 缓存
    voices.py                          音色存储（voice_samples/*.wav|txt|json，原子写入，防路径穿越）
    audio.py                           分句、重采样、语速变换、PCM16/WAV 编解码
    languages.py                       GPT-SoVITS 风格语言码 → Qwen3-TTS 语言名映射与自动识别
    app.py                             FastAPI 路由（兼容 GPT-SoVITS 的 /tts、/voice/*、/voices 等）
    web/tts-console.html               浏览器试音台（/ 或 /ui）
tests/test_server_*.py + tests/fakes.py  服务测试（100 个，伪引擎驱动，无需 GPU 与模型权重）
```

---

## 安装

```bash
# 1) 服务层依赖（HTTP、音频、测试）
pip install -r requirements-server.txt

# 2) 推理后端（本仓库即 faster-qwen3-tts，按环境安装其运行依赖）
pip install -e .            # torch 后端：需要 NVIDIA（CUDA）或 AMD（ROCm）GPU，PyTorch 2.5.1+
pip install -e ".[ggml]"    # ggml 后端：CUDA / Apple Silicon Metal（qwentts.cpp 运行时）
```

- Torch 后端用 `torch.cuda.CUDAGraph` 加速（官方宣称 6–10 倍），**必须有 CUDA/ROCm GPU**；底层通过 `qwen-tts-hf`
  提供的 `qwen_tts` 包加载模型。Blackwell（RTX 50xx）需要 CUDA 12.8 版 PyTorch；驱动较旧的机器请按 faster-qwen3-tts
  README 安装匹配的 PyTorch wheel。
- GGML 后端在无 CUDA graph 条件（CPU、Apple Silicon 等）下可用，用 `--backend ggml` 显式选择。
- 在仓库 checkout 内直接 `python server.py` 无需 `pip install`（入口会把仓库根加入 `sys.path`）。

模型权重默认从 Hugging Face 按需下载（`Qwen/Qwen3-TTS-12Hz-1.7B-Base` 等），可先用
`huggingface-cli download` 下载到本地，再用 `--model <本地目录>` 加载。

---

## 启动

```bash
# Base 模型（零样本克隆：音色 = 参考音频 + 对应文本）
python server.py --port 9880 --model Qwen/Qwen3-TTS-12Hz-1.7B-Base

# CustomVoice 模型（9 个内置音色：Vivian/Serena/Uncle_Fu/Dylan/Eric/Ryan/Aiden/Ono_Anna/Sohee）
python server.py --model Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice --model-type custom_voice

# VoiceDesign 模型（用文字描述生成音色，通过 instruct 传入描述）
python server.py --model Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign --model-type voice_design

# 无 CUDA graph 条件（CPU / Apple Silicon）时使用 ggml 后端
python server.py --backend ggml --model Qwen/Qwen3-TTS-12Hz-1.7B-Base
```

也可以用模块方式启动：`python -m faster_qwen3_tts.server --port 9880`。

启动后：

- 试音台：`http://localhost:9880/`
- 接口文档（Swagger）：`http://localhost:9880/docs`
- 健康检查：`http://localhost:9880/health`

常用参数：

| 参数 | 说明 | 默认 |
| --- | --- | --- |
| `--host` / `--port` | 监听地址 / 端口 | `0.0.0.0` / `9880` |
| `--model` | 模型 ID 或本地目录 | `Qwen/Qwen3-TTS-12Hz-1.7B-Base` |
| `--model-type` | `auto` / `base` / `custom_voice` / `voice_design` | `auto`（从配置自动识别） |
| `--device` | `cuda:0` / `cpu` 等 | 自动（有 GPU 用 GPU） |
| `--backend` | `auto` / `torch` / `ggml` | `auto`（有 CUDA 用 torch/CUDA graph，否则 ggml） |
| `--dtype` | `auto` / `bfloat16` / `float16` / `float32` | `auto` |
| `--attn-implementation` | `auto` / `sdpa` / `eager` / `flash_attention_2` | `auto` |
| `--voice-dir` | 参考音频音色目录 | `./voice_samples` |
| `--builtin-voices` | Base 模式下受保护、不可删除的音色 id（逗号分隔） | 空 |
| `--split-max-len` | 流式切句最大字数，越小首包越快 | `80` |
| `--preload-voices` / `--no-preload-voices` | 启动时预提取所有参考音频的克隆 prompt | 关闭 |
| `--warmup` / `--no-warmup` | 启动时预热后端（Torch 后端即捕获 CUDA graph） | 关闭 |
| `--log-level` | `debug` / `info` / `warning` / `error` | `info` |

环境变量（CLI 未传参数时生效）：`QWEN_TTS_MODEL`、`QWEN_TTS_MODEL_TYPE`、`QWEN_TTS_DEVICE`、`QWEN_TTS_BACKEND`、`QWEN_TTS_DTYPE`、
`QWEN_TTS_ATTN`、`QWEN_TTS_HOST`、`QWEN_TTS_PORT`、`QWEN_TTS_VOICE_DIR`、`QWEN_TTS_BUILTIN_VOICES`、
`QWEN_TTS_SPLIT_MAX_LEN`、`QWEN_TTS_PRELOAD_VOICES`、`QWEN_TTS_WARMUP`、`QWEN_TTS_MAX_UPLOAD_MB`、`QWEN_TTS_MAX_API_TEXT_LENGTH`。

---

## 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/`、`/ui` | 浏览器音色试音台 |
| GET | `/health` | 服务状态、模型、采样率、模型类型、能力 |
| GET | `/voices` | 音色列表 |
| POST | `/voice/add` | 上传参考音频注册音色（仅 Base 模型） |
| POST | `/voice/delete` | 删除用户音色（内置音色不可删） |
| POST | `/tts` | 语音合成，返回裸 PCM（支持流式） |
| POST | `/synthesize` | OpenTalking 协议：JSON 入参 → 流式 PCM |
| GET | `/api/health`、`/api/voices` | 供 Agent 使用的 JSON 别名 |
| POST | `/api/tts` | JSON / 表单 / 查询参数入参，返回 base64 WAV |

### 音色列表 `GET /voices`

```json
{
  "model": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
  "models": ["Qwen/Qwen3-TTS-12Hz-1.7B-Base"],
  "defaultModel": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
  "sampleRate": 24000,
  "modelType": "base",
  "capabilities": { "voiceClone": true, "instruct": false, "voiceDesign": false, "streaming": "chunk", "backend": "torch" },
  "voices": [{ "id": "孙4", "type": "user", "deletable": true }]
}
```

- `base` 模式：扫描 `--voice-dir` 下 `<id>.wav` + `<id>.txt`（参考文本）+ `<id>.json`（元数据）；`builtin_voices` 中的标记为 `builtin / deletable=false`。
- `custom_voice` 模式：列出模型内置说话人（`type=builtin`, `deletable=false`）。
- `voice_design` 模式：无音色注册表，`voices` 为空。

### 注册音色 `POST /voice/add`（multipart/form-data）

| 字段 | 必填 | 说明 |
| --- | --- | --- |
| `name` | 是 | 音色名，自动只保留字母/数字/中文/`-`/`_`（与 GPT-SoVITS 一致）；重名覆盖 |
| `prompt_wav` | 是 | 参考音频（wav 等，soundfile 可解码），≤ 50 MB（`QWEN_TTS_MAX_UPLOAD_MB`） |
| `prompt_text` | 否 | 参考音频对应文本。**ICL 克隆建议填写** |
| `prompt_lang` | 否 | 参考文本语言，如 `zh`；留空按文本自动识别 |
| `x_vector_only` | 否 | `true/1` 仅用说话人向量，无需 `prompt_text`；默认在 `prompt_text` 为空时自动为 true |
| `model` | 否 | 兼容字段（当前只加载单模型） |

响应：`{"ok": true, "id": "孙4", "model": "...", "prompt_lang": "zh"}`

校验与克隆 prompt 提取在后台线程完成，只有成功后才原子替换旧文件，失败返回 400 且不会破坏同名旧音色。

### 删除音色 `POST /voice/delete`

表单字段 `name`（必填）、`model`（可选）。成功返回 `{"ok": true, "model": "..."}`；删除内置音色返回 400。

### 合成 `POST /tts`（form-data，返回 `application/octet-stream` 裸 PCM s16le 单声道）

| 字段 | 默认 | 说明 |
| --- | --- | --- |
| `tts_text` | 必填 | 待合成文本 |
| `voice` | 第一个可用音色 | 音色 id；找不到时回退到列表第一个（同 GPT-SoVITS） |
| `stream` | `1` | `1` 流式逐句返回；`0` 整段合成后一次返回 |
| `speed` | `1.0` | 语速倍率；`<=0` 或非法值按 1.0 处理 |
| `lang` | 自动识别 | `zh`/`en`/`ja`/`ko`/`all_zh`/`auto`/`Chinese` 等 |
| `instruct` | 空 | CustomVoice/ VoiceDesign 的音色描述或风格指令（VoiceDesign 必填） |
| `model` | 空 | 兼容字段 |

响应头包含 `X-Sample-Rate`（实际采样率）与 `X-Model`。
非法参数（空文本、不支持的语言、缺少 instruct）返回 400；合成失败返回 503 JSON（流式模式下首句就失败时不会返回半截音频）。
注意：浏览器 `<audio>` 不能直接播放裸 PCM，试音台内部用 WebAudio 播放；要直接保存 WAV 请用 `/api/tts`。

### OpenTalking `POST /synthesize`（JSON → 流式 `audio/L16; rate=24000; channels=1`）

请求体：`{"text": "...", "voice": "...", "zero_shot_spk_id": "...", "speed": 1.0, "lang": "zh", "instruction": "..."}`
（`voice` 缺少时取 `zero_shot_spk_id`，并去掉 `cosy13-` 前缀）。首句失败返回 503 JSON，无可用音色返回 400。

### `POST /api/tts`（JSON / form / query 均可）

入参：`text`（或 `tts_text`）、`voice`、`speed`、`lang`、`instruct`（或 `instruction`）；单次文本上限 300 字
（`QWEN_TTS_MAX_API_TEXT_LENGTH`）。返回：

```json
{
  "model": "...", "sampleRate": 24000, "voice": "孙4", "text": "...",
  "pcmBytes": 96000, "durationSeconds": 2.0, "wavBase64": "UklGR..."
}
```

---

## 流式说明

- 文本先按句末标点（。！？；…、换行等）分句，长句再按逗号或最大长度切分（`--split-max-len`）。
- 每个分段调用 faster-qwen3-tts 的原生 `*_streaming` 生成方法：**模型每解码约 1 秒音频（codec chunk_size=12 步）就产出一个
  chunk 并立即写出**，实现真正的 chunk 级流式（比按句粒度首包延迟更低，长句也能边生成边播放）。
- `speed == 1.0` 时，模型返回的音频 chunk 逐个原样转成 PCM16 流式输出；`speed != 1.0` 时为保证变速不产生段内拼接杂音，
  按句整段变速后再输出（仍然逐句流式）。
- 推理锁在单个分段的流式期间持有（CUDA graph 不支持并发执行），并发请求按段排队；客户端断开后会立即关闭生成器并释放资源。
- GGML 后端的流式接口相同，但不支持传入预计算的 torch `voice_clone_prompt`，服务改为每次传参考音频（后端内部缓存提取的
  说话人 latent）。

---

## Web 试音台

`GET /` 提供浏览器控制台：切换音色、上传注册/删除音色、输入文本与 `instruct`、调节语速、勾选流式并在线播放（WebAudio 逐块播放），支持试听与下载 WAV。

---

## 测试与限制

```bash
pip install -r requirements-dev.txt
python -m pytest tests/test_server_api.py tests/test_server_audio.py tests/test_server_languages.py tests/test_server_engine.py tests/test_server_voices.py -q
# 100 passed（无需 GPU / 模型权重；tests/ 下的其余 test_*.py 为库自身的上游测试，需要 torch 环境）
```

服务测试通过可编程伪引擎覆盖：音色 CRUD 与持久化原子性、路径安全、流式首包在第二句完成前到达（真实 uvicorn + socket 验证）、
流式/非流式一致性、错误返回 JSON 503、torch/ggml 两种后端的模型类型识别与生成调用、语言映射、语速与 WAV 编码等。

> **未在本机验证的部分**：当前开发环境未安装 PyTorch，也没有可用 GPU，因此真实模型权重加载与实际听感未在本机运行验证。
> 首次在带 GPU 的机器上启动时，若后端接口与预期有差异，服务会给出明确的启动错误（`启动失败: ...`）。
> 显存要求与后端兼容性请以 faster-qwen3-tts 官方 README 为准。

---

## 与 GPT-SoVITS 参考服务的兼容性

- 对齐的接口：`/`、`/ui`、`/health`、`/voices`、`/voice/add`、`/voice/delete`、`/tts`、`/synthesize`，响应字段（如 `voices[].id/type/deletable`、`X-Sample-Rate`）与行为（找不到音色回退第一个、空参考文本自动 `x_vector_only`）保持一致，现有 GPT-SoVITS 前端/客户端可直接切换。
- 差异：`/voice/add` 在 `custom_voice` / `voice_design` 模式下返回 400（模型不支持上传参考音频）；`/voice/delete` 不生成回收站文件，直接删除；Qwen3-TTS 无"情感参考音频"与"无参考音频文本"参数，`instruct` 仅对 CustomVoice/VoiceDesign 生效。
- 相比参考服务（以及直接用官方 qwen_tts 包）的增强：推理走 faster-qwen3-tts（CUDA graph / ggml 加速），流式粒度从"句"提升到约 1 秒的 codec chunk。
