# auto-sub：全自动视频中英双字幕生成工具

`auto-sub` 是一个基于本地 `faster-whisper` 语音识别、批量对齐翻译与 `FFmpeg/libass` 硬/软字幕渲染的全自动视频中英双字幕 CLI 工具。输入任意 MP4 视频即可一条命令全自动完成：**音频提取 → 词级时间戳转录 → 语义断句 → 双语翻译 → 样式化 ASS/SRT 生成 → 视频压制与按日期/文件名自动归档**。

---

## 核心特性

- **全自动流水线**：一条命令完成识别、翻译、排版、压制与归档，无需人工干预。
- **双引擎极速语音识别（Groq 云端 / 本地离线）**：
  - **Groq 云端 Whisper（`--asr groq`，默认检测到 `GROQ_API_KEY` 自动启用）**：长音频自动按静音点切分（每片约 10 分钟 / ~3.6MB，远低于 25MB 限制），保留词级时间戳并精准对齐标点；内置断点续传检查点，遇到免费层 `429` 限流时自动保存已完成片段。
  - **本地离线 `faster-whisper`（`--asr local`）**：CTranslate2 `int8` CPU 量化 + Silero VAD + 词级时间戳，支持 `--beam-size 1` 加速。
- **全阶段实时进度条**：转录、翻译与 FFmpeg 视频压制均配备 `tqdm` 实时进度条，直观展示当前进度、处理倍速与预计剩余时间（ETA）。
- **Netflix / VideoCaptioner 级断句与字幕平滑**：
  - 单行友好上限：默认英文字幕 `≤ 52` 字符（`split_long_cues` 自动拆分旧缓存中的超长句）。
  - 极短字幕处理优先级：① 过滤夹在对话中的 `< 0.55s` 纯口语附和词（`Yeah.` / `Right.` / `OK.`，可用 `--keep-fillers` 保留）→ ② 优先向相邻静音延展时长至 `≥ 0.90s`（不拉长文字）→ ③ 仅在严格不超单行上限（`EN ≤ 52`、`ZH ≤ 22`、`≤ 2` 句）时才允许合并 → ④ 相邻字幕强制保留 `40ms` 间隔。
- **三引擎字幕翻译（默认 Google 免费翻译）**：
  - **Google Translate 批量接口（`--translator google`，默认）**：免费、高速、无 token 计费与限流等待，严格校验行数一致性，单条失败回退 MyMemory。
  - **Groq `qwen/qwen3.8-27b`（`--translator groq`，按需显式开启）**：Netflix 风格字幕意译，自动精简口语废词、带滑动上下文窗口保证术语一致，内置 `429` OTPM 自动退避与失败回退 Google（需注意 Groq 计费/限流）。
  - **OpenAI 兼容接口（`--translator llm`）**：支持接入任意自定义 LLM 网关。
- **防碰撞双语排版**：基于 1080p 等比例 ASS 画布，每条字幕使用单条 `Dialogue` + `\N{\rEn}` 样式切换，彻底杜绝自动换行时中英文纵向重叠。
- **自动归档与跨天缓存**：默认按 `output/<YYYY-MM-DD>/<视频文件名>/` 分类归档成品；中间转录/翻译缓存统一存放在 `output/.cache/<视频文件名>/`，调整字号、边距或编码参数时秒级命中缓存重渲染。
- **macOS 开箱适配**：自动通过 `scutil --proxy` 探测系统代理；内置 `auto_sub/fonts.conf` 与 CoreText 联动，确保 `PingFang SC` 等中文字体渲染清晰无乱码；路径拷贝至纯 ASCII 临时文件，避免文件名含空格/中文/冒号导致 FFmpeg 滤镜解析失败。

---

## 系统架构与处理流水线

```mermaid
flowchart LR
    V["输入视频 (.mp4)"] --> P["1. ffprobe 探测元信息<br/>& macOS 代理自动配置"]
    P --> E["2a. ffmpeg 提取<br/>16kHz 单声道 WAV"]
    E --> W["2b. faster-whisper<br/>词级时间戳转录 (VAD)"]
    W --> S["2c. segment_cues<br/>语义断句与时间轴对齐"]
    S --> C1[("转录缓存<br/>.cache/<stem>/<stem>.transcript.json")]
    S --> T["3. 翻译引擎<br/>Google 批量 (+MyMemory 回退)<br/>或 OpenAI 兼容 LLM"]
    T --> C2[("翻译缓存<br/>.cache/<stem>/<stem>.translated.json")]
    T --> SUB["4. 生成字幕文件<br/>bilingual.ass / bilingual.srt<br/>zh.srt / en.srt"]
    SUB --> R1["5a. 硬字幕烧录<br/>ffmpeg libx264 + libass"]
    SUB --> R2["5b. 软字幕封装<br/>ffmpeg mov_text"]
    R1 --> OUT["归档输出目录<br/>output/YYYY-MM-DD/<stem>/"]
    R2 --> OUT
```

### 各阶段说明与设计考量

1. **环境探测与视频检查（`env.py` + `media.py`）**
   - 若未显式设置代理环境变量，在 macOS 上自动读取 `scutil --proxy` 并写入 `http_proxy`/`https_proxy`/`HTTP_PROXY`/`HTTPS_PROXY`。
   - 调用 `ffprobe` 获取分辨率、帧率、时长、视频编码与音频编码（MP4 兼容音频如 `aac`/`mp3` 直接 `-c:a copy` 无损拷贝，不兼容时转码为 AAC 192k）。
2. **音频提取与语音转录（`media.py` + `transcribe.py`）**
   - 提取 16kHz 单声道 `pcm_s16le` WAV，交给 `faster-whisper` 进行 `beam_size=5`、`vad_filter=True`（`min_silence_duration_ms=400`）、`word_timestamps=True` 转录。
   - `segment_cues` 按优先级切分：① 句末标点（`.?!。？！`）→ ② 语音停顿（`gap >= 0.45s`）→ ③ 合理长度后的从句标点（`,;:，；：`）→ ④ 最大字符数/词数/时长上限；CJK 文本会自动切换为更紧凑的字符上限（26 字）。
3. **翻译与对齐保障（`translate.py`）**
   - 当 `--tgt-lang auto` 时，自动中英互译（源语言为 `zh*` 时译为 `en`，其余译为 `zh-CN`）。
   - `GoogleBatchTranslator` 默认每批最多 12 条 / 3000 字符，以换行拼接请求并校验返回行数与输入一致；若行数不匹配或报错则递归二分拆分至单条，单条失败再回退 `MyMemoryFallbackTranslator`（仍失败时保留原文，确保不丢行）。
   - 自动清理中文全角标点前后的多余空格。
4. **双语字幕生成（`subtitle.py`）**
   - 同步输出 `.bilingual.srt`、`.zh.srt`、`.en.srt` 和样式化 `.bilingual.ass`。
   - ASS 文件固定 `PlayResY: 1080`，`PlayResX` 按源视频宽高比动态计算，使用 `WrapStyle: 0` 与 `ScaledBorderAndShadow: yes`。每条字幕只写入一条 `Dialogue` 事件（如 `中文内容\N{\rEn}English text`），并转义 `\`、`{`、`}` 等特殊字符以防止误注入样式标签。
5. **压制与归档（`media.py` + `cli.py`）**
   - 硬字幕烧录前将 `.ass` 复制到纯 ASCII 临时目录，并转义 FFmpeg 滤镜路径特殊字符，避免中文/空格/冒号路径报错。
   - 注入 `FONTCONFIG_FILE=auto_sub/fonts.conf` 后调用 `ffmpeg`（`libx264`、`yuv420p`、`+faststart`）输出成品至 `output/<YYYY-MM-DD>/<stem>/`。

---

## 项目目录结构与模块职责

```text
autoTanslate/
├── run.sh                       # 便捷启动脚本（调用 uv run --project ... auto-sub）
├── pyproject.toml               # Python 依赖、构建配置与 CLI 入口定义
├── uv.lock                      # 依赖锁定文件
├── README.md                    # 本文档
├── bin/                         # 本地预置静态二进制（优先于系统 PATH 查找）
│   ├── ffmpeg                   # 含 libass / freetype / fontconfig / harfbuzz / libx264
│   └── ffprobe
├── auto_sub/                    # 核心 Python 包
│   ├── __init__.py              # 包版本与公共 API 导出
│   ├── __main__.py              # 支持 `python -m auto_sub` 调用
│   ├── cli.py                   # CLI 参数解析、归档路径解析、缓存管理与流水线编排
│   ├── env.py                   # macOS 代理自动探测、二进制查找与 fontconfig 环境
│   ├── fonts.conf               # Fontconfig 中文字体目录与 sans-serif 映射配置
│   ├── media.py                 # ffprobe 解析、WAV 提取、硬字幕烧录与软字幕封装
│   ├── transcribe.py            # faster-whisper 调用、数据结构与语义断句算法
│   ├── translate.py             # Google 批量翻译、MyMemory 回退与 OpenAI 兼容 LLM 翻译
│   └── subtitle.py              # SRT / 样式化双语 ASS 文件生成与时间格式化
├── tests/
│   └── test_subtitle.py         # 单元测试（时间格式、断句、翻译清洗、归档、CLI 默认值等）
└── output/                      # 默认输出根目录（自动按日期和文件名归档）
    ├── .cache/
    │   └── <视频文件名>/
    │       ├── <视频文件名>.transcript.json
    │       └── <视频文件名>.translated.json
    └── <YYYY-MM-DD>/
        └── <视频文件名>/
            ├── <视频文件名>_bilingual.mp4
            ├── <视频文件名>_bilingual_soft.mp4   # 仅 --mode soft / both 时生成
            ├── <视频文件名>.bilingual.ass
            ├── <视频文件名>.bilingual.srt
            ├── <视频文件名>.zh.srt
            └── <视频文件名>.en.srt
```

| 文件 | 核心职责 |
|---|---|
| `auto_sub/cli.py` | CLI 参数定义（`build_parser`）、日期+文件名归档（`resolve_run_output_dir`）、JSON 缓存读写、5 步流水线调度 |
| `auto_sub/env.py` | `configure_system_proxy()`、`find_binary()`、`ffmpeg_env()` |
| `auto_sub/media.py` | `VideoInfo`、`probe_video()`、`extract_audio()`、`escape_ffmpeg_filter_path()`、`burn_subtitles()`、`embed_soft_subtitles()` |
| `auto_sub/transcribe.py` | `Word` / `RawSegment` / `SubtitleCue`、`transcribe_audio()`、`segment_cues()` |
| `auto_sub/translate.py` | `resolve_target_lang()`、`clean_translation()`、`GoogleBatchTranslator`、`MyMemoryFallbackTranslator`、`OpenAICompatibleTranslator`、`translate_cues()` |
| `auto_sub/subtitle.py` | `format_srt_time()`、`format_ass_time()`、`escape_ass_text()`、`write_srt()`、`write_bilingual_ass()` |
| `auto_sub/fonts.conf` | 指定 macOS 系统字体目录与 `/tmp/auto_sub_fontconfig` 缓存目录，并将 `sans-serif` 映射至 `PingFang SC` |

---

## 环境要求与安装

- **Python**：`>=3.11,<3.12`（推荐使用 `uv` 管理虚拟环境）
- **FFmpeg / FFprobe**：需包含 `libass`、`freetype`、`fontconfig`、`harfbuzz` 与 `libx264`。可直接放入 `./bin/`（优先使用），或安装至系统 `PATH`。
- **macOS Intel (x86_64) 兼容性说明**：`pyproject.toml` 已锁定存在预编译 wheel 的版本，避免编译失败或缺少 x86_64 wheel：
  - `onnxruntime>=1.14,<=1.19.2`（`>=1.20` 已无 macOS x86_64 wheel）
  - `av>=11,<19`（`>=19` 仅提供 `cp312-abi3`）
  - `ctranslate2>=4.0,<5`
  - `faster-whisper>=1.1.0,<2`

### 安装依赖

```bash
cd /path/to/autoTanslate
uv sync --extra dev
```

- **Groq 云端极速转录（推荐，1 小时视频通常 1–2 分钟出字幕）**：
  在项目根目录 `.env` 中配置 `GROQ_API_KEY`（已被 `.gitignore` 忽略，切勿提交到仓库）：
  ```dotenv
  GROQ_API_KEY=gsk_your_key_here
  ```
  `auto-sub` 启动时会自动加载 `.env` 并默认启用 `--asr auto`（检测到 Key 自动走 Groq，否则自动回退到本地 `faster-whisper`）。
  > **免费套餐说明**：Groq 免费层单次文件限制 25MB 且存在每小时音频时长/请求限额。工具会自动把音频转为 16kHz 单声道 48kbps MP3 并按静音点切片（默认 `--groq-chunk-sec 600`，约 3.6MB/片），每片完成后立即写入断点文件 `output/.cache/<stem>/<stem>.groq_chunks.json`。若中途触发长等待 `429` 限流，稍后重跑完全相同的命令即可自动从断点续传。

若首次下载本地 Whisper 模型时遇到 Hugging Face 匿名 IP 限速，可指定国内镜像：

```bash
HF_ENDPOINT=https://hf-mirror.com ./run.sh /path/to/video.mp4
```

---

## 快速开始与典型场景

### 1. 基础一键生成（默认硬字幕 + 自动归档）

```bash
cd /path/to/autoTanslate
./run.sh /path/to/video.mp4
```

默认输出至 `./output/<当天日期>/<video>/`。

### 2. 使用更大模型提升识别精度

```bash
./run.sh /path/to/video.mp4 --model medium
```

> 若之前已跑过同一视频，需配合 `--no-cache` 才会用新模型重新转录。

### 3. 调整上下顺序（英文在上、中文在下）

```bash
./run.sh /path/to/video.mp4 --order en-zh
```

### 4. 输出软字幕或同时输出硬+软字幕

```bash
# 仅封装可开关的软字幕（不重编码视频，极快）
./run.sh /path/to/video.mp4 --mode soft

# 同时输出硬字幕视频与软字幕视频
./run.sh /path/to/video.mp4 --mode both
```

### 5. 使用兼容 OpenAI 接口的 LLM 翻译

```bash
export LLM_API_KEY="sk-your-key"
export LLM_BASE_URL="https://api.openai.com/v1"   # 可替换为任意兼容网关
export LLM_MODEL="gpt-4o-mini"
./run.sh /path/to/video.mp4 --translator llm
```

### 6. 已有软字幕视频：调整字幕字号/位置并烧录成硬字幕

根据软字幕视频的来源，选择下面对应的方案：

#### 情况 A：由 `auto-sub` 生成的软字幕（推荐，零 API 调用复用缓存）

> **注意**：请传入**原始视频**（如 `./input/video.mp4`），**不要**把已经封装过的 `*_bilingual_soft.mp4` 作为输入；也不要加 `--no-cache`。如果上次跑的时候使用了 `--start`/`--end` 或 `--translator groq`，请**保持这些参数一致**，这样会自动命中 `output/.cache/<stem>/` 中的转录与翻译缓存（日志显示 `命中转录缓存` + `命中翻译缓存`），不会再次调用任何识别或翻译 API。

```bash
# 整片：直接切换为 --mode hard 并调整字号/边距
./run.sh ./input/video.mp4 \
  --mode hard \
  --font-size-zh 64 --font-size-en 45 --margin-v 56 --margin-h 80

# 裁剪片段且之前用过 groq 翻译：保留相同区间和 --translator groq 以命中缓存
./run.sh ./input/video.mp4 \
  --start 00:11:56 --end 00:21:31 \
  --translator groq \
  --mode hard \
  --font-size-zh 64 --font-size-en 45 --margin-v 56 --margin-h 80
```

常用排版微调参考（均基于 1080p 虚拟画布，720p/1080p/4K 会自动等比缩放）：

| 参数 | 效果说明 | 推荐取值 |
|---|---|---|
| `--font-size-zh` / `--font-size-en` | 调整中英文字号（默认 `64 / 45`） | 电脑+手机都清晰：`64 / 45`（单行不折行）；`42 / 30` 偏小 |
| `--margin-v` | 距画面底部边距；**数值越大字幕越往上移**（默认 `156`） | 底部无台标：`48`–`64`；需避开台标/水印：`120`–`160` |
| `--margin-h` | 左右安全边距（默认 `80`） | 常规横屏：`70`–`80`（避免贴边） |

> 如需覆盖上次归档目录里的同名硬字幕视频，可额外加上 `--archive-date YYYY-MM-DD` 指定原归档日期。

#### 情况 B：外部自带软字幕轨的视频（无 `auto-sub` 缓存）

如果手头只有第三方带内嵌软字幕轨的 MP4/MKV，不想重新转录/翻译，可直接用 `ffmpeg` 提取字幕轨、改样式后烧录成硬字幕：

```bash
# 1. 提取视频中的第 1 条软字幕轨为 ASS 文件
./bin/ffmpeg -i input_soft.mp4 -map 0:s:0 sub.ass

# 2. 用编辑器打开 sub.ass，修改 [V4+ Styles] 行中的 Fontsize / MarginV / MarginL / MarginR
#    （若原字幕是单一样式 SRT，也可用 subtitles=sub.srt:force_style='Fontsize=24,MarginV=30'）

# 3. 启用 macOS fontconfig 将修改后的字幕烧录进视频
FONTCONFIG_FILE=auto_sub/fonts.conf ./bin/ffmpeg -i input_soft.mp4 \
  -vf "ass=sub.ass" \
  -c:v libx264 -crf 20 -preset medium -pix_fmt yuv420p \
  -c:a copy -movflags +faststart output_hard.mp4
```

> 若希望直接套用 `auto-sub` 的双语独立样式排版（`Zh` + `En`），直接把该视频传给 `./run.sh input_soft.mp4 --mode hard --font-size-zh 64 --font-size-en 45 --margin-v 56` 重新生成即可。

### 7. 遮盖原视频硬字幕并重压双语字幕

当原视频已经烧录了过大的硬字幕（没有独立软字幕轨）时，可在底部叠加磨砂暗色遮罩或纯黑影院栏覆盖原字幕，再重压统一字号的中英双字幕：

```bash
./run.sh /path/to/video.mp4 \
  --model large-v3-turbo \
  --cover-sub frosted --cover-top 0.695 --cover-bottom 1.0 --cover-opacity 0.72 \
  --font-size-zh 46 --font-size-en 32 --margin-v 105 --margin-h 70
```

### 8. 裁剪指定时间段并配字幕（复用整片缓存）

```bash
./run.sh /path/to/video.mp4 \
  --start 00:11:56 --end 00:21:31 \
  --mode hard --font-size-zh 42 --font-size-en 30 --margin-v 48
```

### 9. 控制输出归档目录

```bash
# 指定自定义归档日期目录（输出到 output/2026-12-27/video/）
./run.sh /path/to/video.mp4 --archive-date 2026-12-27

# 关闭自动归档，直接输出到 --output-dir 根目录
./run.sh /path/to/video.mp4 --flat-output

# 指定其他输出根目录（仍按 YYYY-MM-DD/<stem>/ 归档）
./run.sh /path/to/video.mp4 -o /path/to/my_outputs
```

### 10. 强制忽略缓存重新处理

```bash
./run.sh /path/to/video.mp4 --no-cache
```

### 11. 也可以通过 Python 模块调用

```bash
uv run python -m auto_sub /path/to/video.mp4
```

---

## 完整 CLI 参数配置参考

| 参数 | 类型 | 默认值 | 可选值 / 格式 | 说明 |
|---|---|---|---|---|
| `video` | `Path`（位置参数） | 必填 | MP4 等 FFmpeg 可读取视频 | 输入视频文件路径 |
| `-o`, `--output-dir` | `Path` | `output` | 任意目录路径 | 输出根目录 |
| `--asr` | `str` | `auto` | `auto`, `groq`, `local` | 语音识别引擎：`auto`（有 `GROQ_API_KEY` 自动走云端）/ `groq`（云端极速切片）/ `local`（本地 `faster-whisper`） |
| `--groq-chunk-sec` | `int` | `600` | 正整数 | Groq 长音频自动切片目标时长（秒），默认 10 分钟（约 3.6MB/片） |
| `--model` | `str` | `small` | `tiny`, `base`, `small`, `medium`, `large-v3`, `large-v3-turbo` | Whisper 模型大小（本地默认 `small`；Groq 除 `large-v3` 外均映射至 `whisper-large-v3-turbo`） |
| `--beam-size` | `int` | `5` | 正整数 | 本地 `faster-whisper` 解码 beam size，设为 `1` 可提速约 2 倍 |
| `--src-lang` | `str \| None` | `None`（自动检测） | 如 `en`, `zh`, `ja` | 源视频语音语言代码 |
| `--tgt-lang` | `str` | `auto` | `auto`, `zh-CN`, `zh-TW`, `en` 等 | 目标翻译语言；`auto` 时中→英、非中→简中 |
| `--translator` | `str` | `google` | `google`, `groq`, `llm` | 翻译后端：`google`（默认，免费免限流）/ `groq`（按需开启 Groq LLM 精简意译）/ `llm`（自定义 OpenAI 兼容接口） |
| `--llm-model` | `str \| None` | `None` | 如 `qwen/qwen3.8-27b` | 覆盖 LLM 翻译模型名（`groq` 默认 `qwen/qwen3.8-27b`，`llm` 默认 `gpt-4o-mini`） |
| `--order` | `str` | `zh-en` | `zh-en`, `en-zh` | 双字幕上下排列顺序 |
| `--mode` | `str` | `hard` | `hard`, `soft`, `both` | `hard` 烧录硬字幕 / `soft` 封装 `mov_text` 软字幕 / `both` 两者都输出 |
| `--font-zh` | `str` | `PingFang SC` | 系统已安装中文字体名 | 中文字体名称 |
| `--font-en` | `str` | `Helvetica Neue` | 系统已安装英文字体名 | 英文字体名称 |
| `--font-size-zh` | `int` | `64` | 正整数 | 中文字号（基于 1080p 画布） |
| `--font-size-en` | `int` | `45` | 正整数 | 英文字号（基于 1080p 画布） |
| `--margin-v` | `int` | `156` | 非负整数 | 字幕距底部边距（基于 1080p 画布） |
| `--margin-h` | `int` | `80` | 非负整数 | 字幕左右边距（基于 1080p 画布） |
| `--cover-sub` | `str` | `none` | `none`, `frosted`, `solid` | 遮盖原视频硬字幕区域：`none` 不遮盖 / `frosted` 磨砂暗色遮罩 / `solid` 纯黑影院栏 |
| `--cover-top` | `float` | `0.70` | `0.0`–`1.0` | 遮罩起始高度比例（从画面顶部计） |
| `--cover-bottom` | `float` | `1.0` | `0.0`–`1.0` | 遮罩结束高度比例 |
| `--cover-opacity` | `float` | `0.72` | `0.0`–`1.0` | `frosted` 模式下磨砂黑层不透明度 |
| `--cover-blur` | `int` | `45` | 正整数 | `frosted` 模式下 `boxblur` 模糊半径（自动按尺寸安全钳位） |
| `--start` | `str \| None` | `None` | `HH:MM:SS` / `MM:SS` / 秒数 | 裁剪起始时间（自动复用整片缓存并归零字幕时间轴） |
| `--end` | `str \| None` | `None` | `HH:MM:SS` / `MM:SS` / 秒数 | 裁剪结束时间 |
| `--max-chars` | `int` | `52` | 正整数 | 单条英文字幕最大字符数，越小越不易折行 |
| `--keep-fillers` | `flag` | `False` | 布尔开关 | 保留 `< 0.55s` 纯口语附和词（如 `Yeah.` / `Right.`），默认过滤 |
| `--archive-date` | `str \| None` | `None`（当天日期） | `YYYY-MM-DD` | 覆盖自动归档的日期子目录名 |
| `--flat-output` | `flag` | `False` | 布尔开关 | 关闭按日期/文件名自动归档，直接输出到 `--output-dir` 根目录 |
| `--crf` | `int` | `20` | `0`–`51`（建议 `18`–`24`） | `libx264` 视频画质，越小越清晰、体积越大 |
| `--preset` | `str` | `medium` | `ultrafast` ~ `veryslow` | `libx264` 编码速度/压缩率预设 |
| `--cpu-threads` | `int` | `4` | 正整数 | Whisper CPU 推理线程数 |
| `--no-cache` | `flag` | `False` | 布尔开关 | 忽略已有转录与翻译缓存，强制重新运行 |

---

## 环境变量配置

| 变量名 | 默认值 | 说明 |
|---|---|---|
| `GROQ_API_KEY` | 无（支持写入 `.env`） | Groq 云端 Whisper API 密钥；配置后 `--asr auto` 会自动启用极速云端识别 |
| `http_proxy` / `https_proxy` / `HTTP_PROXY` / `HTTPS_PROXY` | macOS 自动探测 | 未设置时会自动读取 `scutil --proxy`；显式设置时优先使用你的值 |
| `HF_ENDPOINT` | 官方 Hugging Face | 模型下载镜像地址，国内建议设为 `https://hf-mirror.com` |
| `HF_TOKEN` | 无 | 可选；设置 Hugging Face Token 可避免匿名 IP 限速 |
| `LLM_API_KEY` / `OPENAI_API_KEY` | 无 | `--translator llm` 必填（优先读取 `LLM_API_KEY`） |
| `LLM_BASE_URL` / `OPENAI_BASE_URL` | `https://api.openai.com/v1` | OpenAI 兼容接口地址（优先读取 `LLM_BASE_URL`） |
| `LLM_MODEL` | `gpt-4o-mini` | LLM 翻译使用的模型名称 |
| `FONTCONFIG_FILE` | `auto_sub/fonts.conf` | 自定义 Fontconfig 配置文件路径 |

---

## 输出归档与缓存机制

### 归档目录示例

```text
output/
├── .cache/
│   └── 3MjRoXS2q3AaBq4y/
│       ├── 3MjRoXS2q3AaBq4y.transcript.json
│       └── 3MjRoXS2q3AaBq4y.translated.json
└── 2026-12-27/
    └── 3MjRoXS2q3AaBq4y/
        ├── 3MjRoXS2q3AaBq4y_bilingual.mp4
        ├── 3MjRoXS2q3AaBq4y.bilingual.ass
        ├── 3MjRoXS2q3AaBq4y.bilingual.srt
        ├── 3MjRoXS2q3AaBq4y.zh.srt
        └── 3MjRoXS2q3AaBq4y.en.srt
```

- **文件命名清洗**：`stem` 会去除首尾空白和点号，为空时回退为 `video`。
- **缓存共享**：缓存固定位于 `<output-dir>/.cache/<safe_stem>/`，因此即使跨日期重跑（如第二天只调整字号），也能直接命中转录与翻译缓存，无需重复耗时识别。
- **缓存失效条件**：
  - 传入 `--no-cache` 时强制重跑转录与翻译；
  - 切换 `--translator`（如从 `google` 切到 `llm`）时自动使翻译缓存失效并重译，但仍复用转录缓存；
  - 若更换了 `--model` 或 `--src-lang`，请显式加上 `--no-cache`。

---

## 字幕样式与排版默认规格

基于 `PlayResY: 1080`（`PlayResX` 按源视频宽高比等比计算，如 16:9 为 `1920`，8:5 为 `1728`）：

| 样式名 | 字体 | 默认字号 | 加粗 | 主色（ASS ABGR） | 描边 | 阴影 | 对齐 / 边距 |
|---|---|---|---|---|---|---|---|
| `Zh`（中文） | `PingFang SC` | `64` | 是 (`-1`) | 纯白 `&H00FFFFFF` | `3.2`（深灰 `&H00121212`） | `1.6` | 底部居中 (`2`)，左右 `80`，底 `156` |
| `En`（英文） | `Helvetica Neue` | `45` | 否 (`0`) | 浅蓝白 `&H00DCEEFF` | `2.6`（深灰 `&H00121212`） | `1.3` | 底部居中 (`2`)，左右 `80`，底 `156` |

- 默认 `margin_v=156` 可避开常见的底部台标/水印（如电视台右下角角标）；若视频底部无台标，可按需调小（例如 `--margin-v 38`）。
- 更换中文字体可尝试系统自带的 `Hiragino Sans GB` 或 `STHeiti`。

---

## 开发测试与常见问题排查

### 运行单元测试

```bash
cd /path/to/autoTanslate
uv run pytest -v
```

### 常见问题（FAQ）

1. **首次下载 Whisper 模型非常慢或报匿名限速警告**
   - 改用国内镜像下载：`HF_ENDPOINT=https://hf-mirror.com ./run.sh video.mp4`，或设置 `HF_TOKEN`。
2. **字幕中文字显示为方块（豆腐块）**
   - 确认 `./bin/ffmpeg` 包含 `libass` 与 `fontconfig`，并检查 `auto_sub/fonts.conf` 中指定的系统字体目录是否存在；可尝试 `--font-zh "Hiragino Sans GB"`。
3. **翻译或模型下载连接超时**
   - macOS 下程序会自动读取系统代理；如使用自定义代理端口，请显式执行 `export http_proxy=http://127.0.0.1:PORT https_proxy=http://127.0.0.1:PORT`。
4. **Intel Mac 上 `uv sync` 提示找不到轮子（wheel）**
   - 请确保使用 Python 3.11（`requires-python = ">=3.11,<3.12"`）并保留 `pyproject.toml` 中的 `onnxruntime<=1.19.2` 与 `av<19` 版本限制。
5. **想仅修改字幕字号/位置，或把软字幕重压成硬字幕，不想等语音转录**
   - 直接对**原始视频**（不要传 `*_bilingual_soft.mp4`）加上 `--mode hard` 及新的 `--font-size-zh` / `--font-size-en` / `--margin-v` 参数重跑即可（不要加 `--no-cache`）；若之前用了 `--start`/`--end` 或 `--translator groq`，请保持一致，程序会自动复用 `output/.cache/<stem>/` 中的缓存，仅重新渲染视频。详见上方 [6. 已有软字幕视频：调整字幕字号/位置并烧录成硬字幕](#6-已有软字幕视频调整字幕字号位置并烧录成硬字幕)。
