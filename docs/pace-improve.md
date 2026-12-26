# PACE × WhisperLiveKit (`wlk-engine`) — Tài liệu Kiến trúc, Lộ trình & Nhật ký Review

> **Nhánh phát triển:** `feat/improve` (tách từ `main` @ `22e14b3`)  
> **Fork (`origin`):** `https://github.com/lequanghieu2504/WhisperLiveKit.git`  
> **Upstream (`upstream`, `no_push`):** `https://github.com/QuentinFuxa/WhisperLiveKit.git`  
> **Nguyên tắc tích hợp:** Cô lập mã nguồn mới trong `whisperlivekit/pace/`, chỉ chạm tối thiểu `pyproject.toml`, `whisperlivekit/config.py`, `whisperlivekit/parse_args.py`, `whisperlivekit/basic_server.py`; bảo toàn 100% các route gốc (`/`, `/health`, `/asr`, `/v1/listen`, `/v1/realtime`, `/v1/audio/transcriptions`, `/v1/models`).

---

## 1. Kiến trúc & Giao thức đồng bộ (`PACE-BE` (.NET 9) ↔ `PACE-FE` (Next.js 14) ↔ `wlk-engine` (`whisperlivekit/pace/`))

### 1.1 Tổng quan thành phần & Nguyên tắc cô lập

```
┌──────────────────────┐        REST + HMAC gpuToken         ┌──────────────────────────────┐
│   PACE-BE (.NET 9)   │ ──────────────────────────────────▶ │  wlk-engine (FastAPI/UVicorn)│
│  Orchestrator / Auth │ ◀────────── signed turn_final ───── │  whisperlivekit/pace/        │
└──────────┬───────────┘                                     │  - router.py (REST & WS)     │
           │ cấp gpuToken + session_id                       │  - auth.py (HMAC-SHA256)     │
           ▼                                                 │  - session_store.py (TTL)    │
┌──────────────────────┐   WS /api/v1/pace/sessions/{id}/ws  │  - voiceprint.py (WeSpeaker) │
│  PACE-FE (Next.js14) │ ══════════════════════════════════▶ │  - live_turn.py (Pass 1)     │
│  Mic 16kHz PCM +     │ ◀══════ live_update / turn_final ══ │  - turn_refiner.py (Pass 2)  │
│  MediaPipe 10fps     │                                     │  - segmentation.py / av_fusion│
└──────────────────────┘                                     └──────────────────────────────┘
```

- **Cô lập gói (`whisperlivekit/pace/`):** Toàn bộ logic nghiệp vụ PACE nằm trong `whisperlivekit/pace/`. Các file lõi chỉ nhận chỉnh sửa tối thiểu và tương thích ngược:
  - `pyproject.toml`: thêm `"whisperlivekit.pace"` vào `[tool.setuptools] packages` và `"httpx"` vào `[project.optional-dependencies] test`.
  - `whisperlivekit/config.py`: nối các trường `pace*` vào cuối `WhisperLiveKitConfig` (sau `max_sessions_per_client`) để giữ nguyên thứ tự positional construction.
  - `whisperlivekit/parse_args.py`: bổ sung các cờ CLI `--pace`, `--pace-dev-no-auth`, `--pace-shared-secret`, `--pace-embedding-model`, `--pace-segmentation-backend`, `--pace-tts-url`, `--pace-session-ttl`, `--pace-asr-model-size`.
  - `whisperlivekit/basic_server.py`: gắn `pace_router` trong `create_app()` và bổ sung `expose_headers=["X-Audio-Format"]` vào `CORSMiddleware` (phục vụ header định dạng audio khi tích hợp TTS/audio response); giữ nguyên `WebSocketSessionLimitMiddleware`, `keep_query_tokens_out_of_server_logs()` (tự động che `?token=...` trong log uvicorn), và toàn bộ 7 route gốc (`/`, `/health`, `/asr`, `/v1/listen`, `/v1/realtime`, `/v1/audio/transcriptions`, `/v1/models`).

### 1.2 Hợp đồng REST & WebSocket Endpoints

| Giao thức | Endpoint | Scope / Auth | Mục đích |
|---|---|---|---|
| `POST` | `/api/v1/pace/sessions` | `gpuToken` (hoặc `--pace-dev-no-auth`) | Tạo phiên bảo vệ (`DefenseSession`) kèm danh sách `students` và `domain_terms` |
| `GET` | `/api/v1/pace/sessions/{id}` | `gpuToken` | Lấy trạng thái phiên, danh sách sinh viên đã enroll, TTL |
| `DELETE` | `/api/v1/pace/sessions/{id}` | `gpuToken` | Huỷ phiên và giải phóng bộ nhớ/state |
| `POST` | `/api/v1/pace/sessions/{id}/enroll` | `gpuToken` | Upload audio mẫu (WAV / WebM / raw PCM 16kHz) để trích xuất & kiểm tra chất lượng voiceprint |
| `WS` | `/api/v1/pace/sessions/{id}/ws?token=gpuToken` | `gpuToken` trong query param | Kết nối phiên theo từng lượt (`start_turn`, binary PCM, `visual_telemetry`, `end_turn`, `cancel_turn`) |

### 1.3 Bảo mật 2 chiều (Two-Way HMAC-SHA256 Authentication)

- **Secret dùng chung:** `PACE_GPU_SHARED_SECRET` (biến môi trường hoặc `--pace-shared-secret`). Khi bật `--pace-dev-no-auth`, xác thực token được bỏ qua cho phát triển cục bộ (không dùng trong production).
- **Xác thực `gpuToken` (từ `PACE-BE` → `wlk-engine`):**
  - Hỗ trợ đồng thời **2 định dạng** token để tương thích gọn với `PACE-BE` (.NET 9):
    1. **HS256 JWT chuẩn** (`header.payload.sig`, `alg="HS256"`, chữ ký base64url HMAC-SHA256).
    2. **Compact 2-part HMAC token** (`<b64url(claims_json)>.<sig>`, chữ ký HMAC-SHA256 dạng 64-char hex hoặc base64url).
  - Payload gồm tối thiểu: `exp` (Unix timestamp hết hạn), `scope` (chuỗi phân tách khoảng trắng, mảng chuỗi hoặc `"*"`), và tùy chọn `session_id` / `sub`.
  - Kiểm tra chữ ký bằng `hmac.compare_digest`, kiểm tra chưa hết hạn (`now < exp`), đúng `scope`, và khớp `session_id` nếu token có gắn `session_id`.
- **Ký kết quả `turn_final` (`wlk-engine` → `PACE-BE`):**
  - `sign_turn_final(payload, secret)` serialize `payload` theo **canonical JSON**: `json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)`.
  - Tính `HMAC-SHA256(secret, canonical_json).hexdigest()` và gắn vào trường `"signature"` ở mức top-level của bản tin `turn_final` để `PACE-BE` kiểm chứng tính toàn vẹn.

### 1.4 Pipeline 2 Pass (Two-Pass Turn Pipeline)

#### Pass 1 — Live Streaming (`live_turn.py`)
1. Client gửi JSON `start_turn` gồm `turn_id` (hoặc server sinh), `question`, `extra_context`, `language`.
2. `TurnState` khởi tạo bộ đệm PCM 16kHz đầy đủ của lượt (`full_pcm`) và hàng đợi `visual_telemetry` 10fps:
   - Mỗi frame telemetry chứa `t_ms` và danh sách `faces`: `{ "student_id", "face_visible", "lip_modulation" (năng lượng dao động môi 2–6Hz), "gaze_forward" }`.
3. **Bơm ngữ cảnh vào `SessionASRProxy`:**
   - Gộp `domain_terms + question + extra_context` theo ngân sách ký tự `<= 1000` (`MAX_SESSION_CONTEXT_CHARS = 1000` trong `whisperlivekit/session_asr_proxy.py`).
   - Do `SessionASRProxy` cố định `_session_context` và `_session_language` tại thời điểm khởi tạo processor, mỗi lượt tạo một processor mới qua `online_factory(args, engine.asr, language=..., context=...)` để dùng chung `engine.asr` + `_session_lock` mà vẫn cô lập prompt/ngôn ngữ từng lượt.
4. Client stream các frame **binary 16kHz s16le mono PCM** song song với `visual_telemetry`.
5. Song song với streaming ASR, Pass 1 chạy **live voiceprint** trên cửa sổ trượt `1.5s` (RMS normalize `-20 dBFS`, WeSpeaker ONNX 80-dim Kaldi FBank) kết hợp cộng điểm nhẹ từ `lip_modulation` đang khớp thời điểm để suy đoán người đang nói và đẩy `live_update` về `PACE-FE`.
6. Nếu nhận `cancel_turn`, hủy lượt hiện tại, dọn buffer và không phát `turn_final`.

#### Pass 2 — Chốt lượt (`end_turn` → `turn_refiner.py`, `segmentation.py`, `av_fusion.py`)
1. Khi nhận `end_turn`, `turn_refiner.py` chạy **song song**:
   - **Full-Turn ASR:** `faster-whisper` (`beam_size=5`, `word_timestamps=True`, `initial_prompt` chứa câu hỏi AI + thuật ngữ chuyên ngành). Tự động lấy `WhisperModel` từ `FasterWhisperASR.model`, `SimulStreamingASR.fw_encoder`, hoặc instance dự phòng dưới lock.
   - **Turn Segmentation (`TurnSegmenter`):** ưu tiên `PyannoteSegmenter` (`pyannote/segmentation-3.0`, powerset decoding bắt đổi lượt & nói đè) khi có `HF_TOKEN` + GPU + `pyannote.audio`; **tự động fallback** sang `SileroChangePointSegmenter` (Silero VAD ONNX bundled + Embedding Change-Point) khi chạy local/offline hoặc thiếu `HF_TOKEN`.
2. **Confidence-Gated Audio-Visual Late Fusion (`av_fusion.py`):**
   - Với mỗi phân đoạn phát biểu, đối chiếu cửa sổ `±150ms` trên `visual_telemetry`:
     $$S_{\text{final}}(i) = \alpha \cdot S_{\text{audio}}(i) + (1 - \alpha) \cdot S_{\text{visual}}(i)$$
   - Cơ chế gating cho $\alpha$:
     - Đoạn dài và audio chắc chắn → $\alpha = 0.80$.
     - Câu ngắn (`< 1.5s`) hoặc audio phân vân và chỉ có 1 khuôn mặt có `lip_modulation` (2–6Hz) nổi bật → $\alpha = 0.45$.
     - Camera tắt / bị che (`face_visible = False` hoặc không có dữ liệu visual) → $\alpha = 1.0$ (fallback 100% Audio).
   - Xử lý `overlap` (`is_overlap=True`, `overlap_speakers=[...]`, cộng dồn `overlap_duration_s`) và lọc `external_noise` (ghi nhận `external_noise_segments` khi audio dưới ngưỡng tin cậy và `0/N` sinh viên có cử động môi).
3. **Làm mượt theo ranh giới câu (Sentence-Boundary Smoothing):** Gán nhãn người nói nhất quán theo câu/dấu câu cho danh sách từ có timestamp.
4. **Controlled EMA Adaptation (`voiceprint.py`):** Chỉ cập nhật centroid voiceprint của sinh viên khi phân đoạn thỏa mãn đủ 4 điều kiện: thời lượng `>= 2.5s`, không `overlap`, `best_score >= 0.75`, và `margin (best - second_best) >= 0.15`.
5. **Tổng hợp `student_metrics` & `silent_students`:** Điền các chỉ số cơ bản ở Chặng 3 (thời lượng nói, số lượt/câu, từ vựng) và danh sách sinh viên chưa phát biểu (`silent_students`), sẵn sàng cho Chặng 4 mở rộng.
6. **Ký & phát `turn_final`:** Chuẩn JSON schema chính xác:

```json
{
  "type": "turn_final",
  "payload": {
    "session_id": "...",
    "turn_id": "...",
    "duration_s": 0.0,
    "response_latency_s": 0.0,
    "utterances": [
      {
        "student_id": "...",
        "student_name": "...",
        "text": "...",
        "start": 0.0,
        "end": 0.0,
        "confidence": 0.0,
        "is_overlap": false,
        "overlap_speakers": [],
        "fusion_alpha": 0.8,
        "words": [
          { "word": "...", "start": 0.0, "end": 0.0, "prob": 0.0 }
        ]
      }
    ],
    "student_metrics": {},
    "silent_students": [],
    "overlap_duration_s": 0.0,
    "external_noise_segments": [],
    "pass2_latency_ms": 0.0
  },
  "signature": "hmac-sha256-hex"
}
```

---

## 2. Lộ trình đầy đủ cả 5 Chặng

| Chặng | Tên chặng | Phạm vi & Module chính | Trạng thái |
|---|---|---|---|
| **Chặng 0** | Setup Fork, Môi trường Test & Tài liệu Theo dõi | Đổi remote `upstream` (`no_push`) / `origin` fork, nhánh `feat/improve` từ `main`; cài `pytest`, `pytest-asyncio`, `httpx` vào `.venv`; cập nhật `pyproject.toml`; tạo `whisperlivekit/pace/__init__.py` & `docs/pace-improve.md`; đo baseline `ruff` & `pytest` | **Hoàn tất** |
| **Chặng 1** | Config, Auth, Schemas, Session Store & Multi-Embedding Enrollment | `config.py`, `parse_args.py` (`--pace*`); `auth.py` (HMAC-SHA256 `gpuToken` + canonical `sign_turn_final`); `schemas.py`; `voiceprint.py` (`-20 dBFS`, WeSpeaker ONNX + `FakeSpeakerEmbedder`, Silero VAD enrollment QC `>= 3s`, `similar_pairs > 0.72`, EMA gating); `session_store.py` (thread-safe + TTL) | **Hoàn tất** |
| **Chặng 2** | WebSocket Turn-Based & Live Pass 1 Streaming | `live_turn.py` (`TurnState`, PCM buffer, 10fps `visual_telemetry`, `SessionASRProxy` <=1000 chars, live voiceprint 1.5s + lip boost -> `live_update`); `router.py` (REST CRUD + `/enroll` WAV/WebM/PCM + WS đa lượt `start_turn`/`end_turn`/`cancel_turn`); `basic_server.py` (`pace_router`, `expose_headers=["X-Audio-Format"]`) | **Hoàn tất** |
| **Chặng 3** | Pass 2 Chốt Lượt — Full-Turn ASR, Segmentation & Audio-Visual Late Fusion | `segmentation.py` (`PyannoteSegmenter` + `SileroChangePointSegmenter` fallback); `av_fusion.py` (`±150ms`, `0.80`/`0.45`/`1.0`, `overlap`, `external_noise`); `turn_refiner.py` (song song `faster-whisper` `beam_size=5` `word_timestamps=True` + segmenter + AV fusion + sentence smoothing + EMA + `student_metrics` cơ bản + `silent_students` + signed `turn_final`); smoke test model thật | **Hoàn tất** |
| **Chặng 4** | Mở rộng `student_metrics` & TTS Streaming Proxy | `schemas.py` (`PauseEvent`, `FillerEvent`, `VoicedHesitationEvent`, `TtsStreamRequest`, mở rộng `StudentMetrics`); `fluency_metrics.py` (`response_latency_s`, intra-speaker pauses, text fillers + lặp từ + voiced hesitations, `wpm`/`articulation_wpm`, `energy_db`, `eye_contact_ratio`, `lip_engagement`, `share_ratio`); `tts_proxy.py` (`POST /api/v1/tts/stream`, sanitize markdown/URL, `PcmDownsampler` 48kHz→24kHz Int16 mono, `X-Audio-Format`) | **Hoàn tất** |
| **Chặng 5** | Đóng gói Docker GPU & Benchmark Ablation 3 Cấp Độ | `pyproject.toml` extras (`pace`, `pace-pyannote`); `compose.pace.yml` & `.env.pace.example` (1 GPU, 2 container `wlk-engine` + `vieneu-tts`); `scripts/benchmark_pace_council.py` (3-level ablation `sortformer_baseline` / `pace_2pass_audio_only` / `pace_2pass_av_fusion` + tùy chọn `--run-asr`); kiểm thử E2E thực tế trên GPU thuê ngoài với `PACE-BE`/`PACE-FE` chờ triển khai | **Hoàn tất** *(chờ live GPU/E2E)* |

---

## 3. Nhật ký Review Chặng 0–5

### Chặng 0 — Setup Fork, Môi trường Test & Tài liệu Theo dõi

#### Đã làm gì
1. **Khảo sát & Cấu hình Git (`feat/improve`):**
   - Kiểm tra trạng thái repo ban đầu tại nhánh `main` (`22e14b3`, working tree sạch; lưu ý `main` hiện đi sau `upstream/main` 30 commit theo `git status`, giữ nguyên mốc `22e14b3` để tách nhánh sạch theo yêu cầu).
   - Đổi remote `origin` (`https://github.com/QuentinFuxa/WhisperLiveKit.git`) thành `upstream` và cấu hình `git remote set-url --push upstream no_push`.
   - Thêm remote `origin` trỏ tới fork `https://github.com/lequanghieu2504/WhisperLiveKit.git`.
   - Checkout nhánh `feat/improve` từ `main` (`22e14b3`), không push lên remote.
2. **Cài đặt công cụ Test/Lint & Cấu trúc Package:**
   - Cài đặt các gói test còn thiếu vào `.venv` bằng `/home/qhius/.local/bin/uv pip install --python .venv/bin/python pytest pytest-asyncio httpx`: đã cài `pytest==9.2.0`, `pytest-asyncio==1.5.0`, `httpx==0.29.0` (cùng `httpcore==1.0.9`, `iniconfig==2.3.1`, `pluggy==1.7.0`). `ruff==0.17.7` đã có sẵn trong `.venv`.
   - Cập nhật `/data/qtram/WhisperLiveKit/pyproject.toml`: thêm `"httpx"` vào `[project.optional-dependencies] test` và `"whisperlivekit.pace"` vào danh sách tường minh `[tool.setuptools] packages`.
   - Tạo `/data/qtram/WhisperLiveKit/whisperlivekit/pace/__init__.py` và xác nhận `import whisperlivekit.pace` hoạt động (kể cả từ thư mục ngoài `/tmp` qua editable install).
3. **Soạn tài liệu theo dõi `/data/qtram/WhisperLiveKit/docs/pace-improve.md`:**
   - Ghi rõ kiến trúc đồng bộ `PACE-BE` ↔ `PACE-FE` ↔ `wlk-engine`, lộ trình 5 chặng và nhật ký review Chặng 0–3.
4. **Kiểm tra baseline Lint & Test Suite hiện hữu (không chỉnh sửa file test gốc):**
   - Chạy `.venv/bin/ruff check whisperlivekit tests` → sạch hoàn toàn.
   - Chạy thu thập và chạy từng file trên toàn bộ 38 file `tests/test_*.py` để phân loại bài test chạy offline vs phụ thuộc ngoài/tải model nặng.

#### Danh sách commit
- `22e14b3` — *(Baseline từ `main`)* `Merge pull request #514 from marcelfromdeployhouse/feat/cohere-transcribe-2`
- `fb12bd9` — `chore(pace): setup M0 package skeleton, test deps, and tracking doc` (`pyproject.toml`, `whisperlivekit/pace/__init__.py`, `docs/pace-improve.md`)
- `efedc06` — `docs(pace): record M0 setup commit SHA in tracking log` (`docs/pace-improve.md`)

#### Mục complete
- [x] `git remote -v` hiển thị `upstream` (`QuentinFuxa/WhisperLiveKit.git`, push=`no_push`) và `origin` (`lequanghieu2504/WhisperLiveKit.git`).
- [x] Nhánh hiện tại là `feat/improve` tách từ `main` (`22e14b3`), chưa push.
- [x] `.venv/bin/pytest` (`9.2.0`), `pytest-asyncio` (`1.5.0`), `httpx` (`0.29.0`), `.venv/bin/ruff` (`0.17.7`) sẵn sàng.
- [x] `pyproject.toml` khai báo `"whisperlivekit.pace"` và `"httpx"`; `whisperlivekit/pace/__init__.py` import được từ `.venv/bin/python`.
- [x] Tài liệu duy nhất `docs/pace-improve.md` đầy đủ 3 phần: Kiến trúc & giao thức, Lộ trình 5 chặng, Nhật ký Review Chặng 0–3.
- [x] Baseline `ruff` và phân loại toàn bộ 38 file trong `tests/` đã chạy thực tế và ghi nhận số liệu.

#### Mục fail / chưa làm
- Không có mục nào của Chặng 0 bị bỏ sót.
- Lưu ý môi trường đối với **test gốc có sẵn** (không sửa đổi test gốc):
  - `tests/test_deepgram_compat.py::test_current_deepgram_sdk_receives_typed_exactly_once_close_stream` fail (`ModuleNotFoundError: No module named 'deepgram'`) vì `.venv` hiện không cài optional extra `deepgram-sdk`.
  - 3 file E2E/model-download (`tests/test_asr_coalescing_pipeline.py`, `tests/test_canary_backend.py`, `tests/test_pipeline.py`) vượt quá ngưỡng timeout `45s` khi chạy từng file trên CPU dev vì tải/nạp model thật hoặc dataset từ mạng.
  - `tests/test_asr_nemotron_mlx.py` thoát mã `5` do toàn bộ case (1 skipped) yêu cầu macOS Apple Silicon MLX.

#### Phát hiện & Cải tiến tiềm năng
1. **`SessionASRProxy` đã tồn tại sẵn trong `whisperlivekit/session_asr_proxy.py`:**
   - Có sẵn hằng `MAX_SESSION_CONTEXT_CHARS = 1000` và cơ chế `_session_lock`. Tuy nhiên `_session_context` / `_session_cfg.static_init_prompt` là bất biến theo vòng đời mỗi proxy instance.
   - **Cải tiến thiết kế cho Chặng 2:** Tạo `online_factory(args, engine.asr, language=..., context=...)` riêng cho từng lượt (`start_turn`) và có bộ cắt gọn/ưu tiên ngân sách prompt (`domain_terms + question + extra_context` `<= 1000` ký tự) để tránh `ValueError` khi prompt dài.
2. **Sự khác biệt giữa `SimulStreamingASR` và `FasterWhisperASR` cho Pass 2:**
   - `SimulStreamingASR` (mặc định khi `backend_policy == "simulstreaming"`) lưu `faster_whisper.WhisperModel` tại `.fw_encoder` (không phải `.model`) và `SimulStreamingASR.transcribe()` là no-op `pass`! Ngược lại `FasterWhisperASR` lưu tại `.model`.
   - **Cải tiến thiết kế cho Chặng 3:** `turn_refiner.py` cần resolver lấy `WhisperModel` từ `.model` hoặc `.fw_encoder`, hoặc tự nạp/cache `WhisperModel` riêng theo `pace_asr_model_size` / `config.model_size` dưới lock.
3. **Silero VAD đã được đóng gói sẵn trong repo (`whisperlivekit/silero_vad_models/`):**
   - Đã có sẵn `silero_vad.onnx`, `silero_vad_16k_op15.onnx`, `silero_vad_half.onnx`, `silero_vad.jit` cùng `whisperlivekit/silero_vad_iterator.py` (`load_onnx_session`, `OnnxWrapper`, `FixedVADIterator`). Không cần phụ thuộc gói PyPI `silero-vad` hay `torch.hub` download khi chạy offline.
4. **`WebSocketSessionLimitMiddleware` & `keep_query_tokens_out_of_server_logs()` trong `basic_server.py`:**
   - Middleware giới hạn phiên WS áp dụng cho mọi route WS (bao gồm `/api/v1/pace/sessions/{id}/ws`), và bộ lọc log uvicorn tự động che `?token=...` (`?token=gpuToken` sẽ không lộ token thô ra log).
   - Lưu ý khi test với `TestClient(..., lifespan="off")`: state của PACE (`pace_session_store`, v.v.) nên được khởi tạo sạch trên `app.state` trong `create_app()` hoặc lazy-init gắn `app.state` thay vì phụ thuộc hoàn toàn vào `lifespan`.
5. **Hiện trạng `httpx` vs `httpx2` & Hạ tầng máy dev CPU-only:**
   - `.venv` trước Chặng 0 chỉ có `httpx2==2.12.0` (khiến `tests/test_session_limits.py` từng có nguy cơ lỗi nếu `import httpx` trực tiếp); đã bổ sung `httpx==0.29.0` vào `.venv` và `pyproject.toml`.
   - Máy dev hiện chạy **CPU-only** (`torch.cuda.is_available() == False`, `onnxruntime` providers = `['AzureExecutionProvider', 'CPUExecutionProvider']`), `HF_TOKEN` chưa đặt, `pyannote.audio` chưa cài, RAM khả dụng ~4.6 GiB / 15 GiB, 16 luồng CPU, `ffmpeg` 6.1.1 có sẵn, và `Systran/faster-whisper-small` đã có trong `~/.cache/huggingface/hub/`. Vì vậy trên máy dev, `PyannoteSegmenter` sẽ tự động fallback sang `SileroChangePointSegmenter`, và các model công khai (`onnx-community/wespeaker-voxceleb-resnet34-LM` / `Wespeaker/wespeaker-voxceleb-resnet34-LM`, `faster-whisper-tiny`/`small`) đều tải không cần `HF_TOKEN`.
6. **`main` đi sau `upstream/main` 30 commit:**
   - Ghi nhận trạng thái để cân nhắc rebase/merge sau khi hoàn tất Chặng 0–3 nếu cần đồng bộ upstream.

#### Mục cần thêm context
- **Chưa cần block Chặng 1–3, nhưng cần đối chiếu ở Chặng 4–5:**
  - Hợp đồng chi tiết từ `PACE-BE` (.NET 9) về format exact của `gpuToken` (cấu trúc header/payload/base64url hay JWT-like HMAC custom) — trong Chặng 1 sẽ hỗ trợ định dạng chuẩn gọn sạch và tài liệu hóa rõ để đồng bộ 1:1 với `PACE-BE`.
  - Danh sách trường mở rộng cụ thể cho `student_metrics` ở Chặng 4 (WPM, pause threshold ms, filler words tiếng Việt/Anh) và endpoint/payload chuẩn của dịch vụ TTS (`--pace-tts-url`) ở Chặng 5.
  - Xác nhận tensor input/output cụ thể của file `.onnx` WeSpeaker khi tải về ở Chặng 1/smoke test (waveform vs 80-dim Kaldi FBank `[B, T, 80]`).

#### Kết quả kiểm thử / đo đạc thực tế
- **Lint:**
  ```text
  $ .venv/bin/ruff check whisperlivekit tests
  All checks passed!
  ```
- **Kiểm tra phiên bản & import sau cài đặt:**
  ```text
  $ .venv/bin/pytest --version
  pytest 9.2.0
  $ .venv/bin/ruff --version
  ruff 0.17.7
  $ .venv/bin/python -c "import pytest, pytest_asyncio, httpx; print('pytest:', pytest.__version__, 'pytest_asyncio:', pytest_asyncio.__version__, 'httpx:', httpx.__version__)"
  pytest: 9.2.0 pytest_asyncio: 1.5.0 httpx: 0.29.0
  $ .venv/bin/python -c "import whisperlivekit.pace; print(whisperlivekit.pace.__file__)"
  /data/qtram/WhisperLiveKit/whisperlivekit/pace/__init__.py
  ```
- **Baseline `pytest` trên `tests/` (chạy từng file với timeout 45s/file):**
  - Tổng số collect: `.venv/bin/pytest --collect-only -q tests/` → **646 tests** trên **38 file** (`8.42s`).
  - Kết quả chạy từng file:
    - **33/38 file pass sạch (`rc=0`)**, gồm toàn bộ unit/server/limits/context/session tests (`test_server.py`: 24 passed; `test_session_limits.py`: 23 passed; `test_session_context.py`: 13 passed; `test_backends.py`: 45 passed, 1 skipped; `test_audio_formats.py`: 13 passed; `test_pause_segmentation.py`: 21 passed; `test_speaker_boundaries.py`: 15 passed; `test_streaming_lifecycle.py`: 5 passed; `test_wyoming_server.py`: 6 passed, 1 skipped; v.v.).
    - **1/38 file skipped toàn bộ (`rc=5`)**: `tests/test_asr_nemotron_mlx.py` (`1 skipped`, yêu cầu macOS MLX).
    - **1/38 file fail 1 case thiếu optional dep (`rc=1`)**: `tests/test_deepgram_compat.py` (`110 passed, 1 failed` — `test_current_deepgram_sdk_receives_typed_exactly_once_close_stream` thiếu `deepgram-sdk`).
    - **3/38 file timeout >45s (E2E tải/chạy model thật)**: `tests/test_asr_coalescing_pipeline.py`, `tests/test_canary_backend.py`, `tests/test_pipeline.py`.
    - **Tổng hợp 35 file hoàn thành trong ngưỡng 45s:** **544 passed, 27 skipped, 1 failed** (thiếu `deepgram-sdk`).

---

### Chặng 1 — Config, Auth, Schemas, Session Store & Multi-Embedding Enrollment

#### Đã làm gì
1. **Mở rộng cấu hình & CLI (`whisperlivekit/config.py`, `whisperlivekit/parse_args.py`):**
   - Bổ sung `PACE_SEGMENTATION_BACKENDS = ("auto", "pyannote", "silero")` và nối 8 trường `pace*` (`pace`, `pace_dev_no_auth`, `pace_shared_secret`, `pace_embedding_model`, `pace_segmentation_backend`, `pace_tts_url`, `pace_session_ttl_seconds`, `pace_asr_model_size`) vào **cuối** `WhisperLiveKitConfig` (sau `max_sessions_per_client`) để bảo toàn thứ tự positional dataclass construction.
   - Đặt validation của `pace_segmentation_backend` và `pace_session_ttl_seconds` (`int`, không nhận `bool`, `>= 1`) **trước** nhánh `if self.backend == "cohere":` trong `__post_init__` vì nhánh `else: return` phía dưới sẽ thoát sớm với các backend mặc định.
   - Thêm nhóm `PACE defense integration` trong `parse_args.py` với đầy đủ các cờ `--pace*` (kể cả `--pace-session-ttl` ánh xạ vào `dest="pace_session_ttl_seconds"`).
2. **Xác thực 2 chiều (`whisperlivekit/pace/auth.py`):**
   - Triển khai `AuthError`, `TokenClaims`, `resolve_shared_secret()` (ưu tiên tham số tường minh rồi fallback `PACE_GPU_SHARED_SECRET`), `canonical_json()`, `sign_turn_final()`, `issue_gpu_token()`, và `verify_gpu_token()`.
   - Hỗ trợ cả **HS256 JWT** (`header.payload.sig`) lẫn **Compact 2-part token** (`payload.sig` hex/base64url), kiểm tra chữ ký qua `hmac.compare_digest`, `exp`, `scope` (string/list/`*`), `session_id`, và hành vi `--pace-dev-no-auth` (bypass khi thiếu token hoặc thiếu secret, vẫn kiểm tra chặt nếu cả token và secret đều được truyền).
3. **Hợp đồng dữ liệu Pydantic v2 (`whisperlivekit/pace/schemas.py`):**
   - Định nghĩa đầy đủ REST models (`StudentInput`, `CreateSessionRequest`, `StudentStatusResponse`, `SessionResponse`, `SimilarPair`, `EnrollResponse`), WS inbound (`StartTurnMessage`, `FaceTelemetry`, `VisualTelemetryMessage`, `EndTurnMessage`, `CancelTurnMessage`), WS outbound (`LiveUpdateMessage`), và chuẩn `turn_final` chính xác (`WordTimestamp`, `TurnUtterance`, `StudentMetrics` với `extra="allow"`, `ExternalNoiseSegment`, `TurnFinalPayload`, `TurnFinalMessage`).
4. **Voiceprint, Enrollment QC & EMA (`whisperlivekit/pace/voiceprint.py`):**
   - Triển khai `rms_normalize(..., target_dbfs=-20.0)` an toàn trước silence/`NaN`/`Inf`, `cosine_similarity`, `l2_normalize`, `SpeakerEmbedder` Protocol.
   - Triển khai `WeSpeakerOnnxEmbedder` (lazy ONNX Runtime session, lọc provider theo `ort.get_available_providers()`, tự resolve cả `onnx/model.onnx` lẫn `voxceleb_resnet34_LM.onnx`, đọc động tên tensor input/output, 80-dim Kaldi FBank `hamming` + utterance CMVN + L2-norm) và `FakeSpeakerEmbedder` (trực giao phổ 0..2.25 kHz xác định phục vụ test offline).
   - Triển khai `extract_speech_segments()` dùng Silero VAD ONNX đóng gói sẵn trong repo (padding bội 512 và đóng đoạn còn mở tại EOF), `decode_audio_to_16k_mono()` (WAV/FLAC/OGG/WebM/PCM s16le), `enroll_student()` (kiểm tra speech `>= 3.0s`, RMS `>= -45 dBFS`, SNR `>= 5 dB`, `quality_warnings`, cửa sổ 3.0s / hop 1.5s + tail coverage, `similar_pairs` khi cosine `> 0.72`), và `maybe_adapt_ema()` (4 cổng: `duration_s >= 2.5`, `not is_overlap`, `best_score >= 0.75`, `margin >= 0.15`).
5. **Quản lý phiên thread-safe (`whisperlivekit/pace/session_store.py`):**
   - Triển khai `SessionStore` (`threading.RLock`, `DefenseSession`, `StudentProfile`) với `ttl_seconds` có thể cấu hình, sliding refresh trên `get_session(..., touch=True)`, lazy + explicit `purge_expired()`, và injectable `clock` phục vụ kiểm thử TTL tức thời không cần `sleep`.
6. **Unit tests offline (`tests/pace/`):**
   - Tạo 5 bộ test: `test_config.py`, `test_auth.py`, `test_schemas.py`, `test_voiceprint.py`, `test_session_store.py` (ban đầu 28 test cases, mở rộng lên 44 test cases sau vòng hardening Chặng 1) và export tiện ích trong `whisperlivekit/pace/__init__.py`.
7. **Khắc phục biên cạnh sau Adversarial Challenge & Review vòng 1 (`d6050a0`):**
   - `voiceprint.py` (`maybe_adapt_ema`): kiểm tra `math.isfinite` cho `alpha`, `duration_s`, `best_score`, `second_best_score` và `np.all(np.isfinite(...))` / shape khớp nhau cho `centroid`, `new_emb`; trả về `None` sạch nếu phát hiện `NaN`/`±Inf` để không làm lệch centroid.
   - `auth.py` (`canonical_json` / `sign_turn_final`): bật `allow_nan=False` trong `json.dumps(...)` để từ chối giá trị phi hữu hạn (`NaN`/`Infinity`/`-Infinity`) bằng `ValueError`, bảo đảm tương thích RFC 8259 và `.NET 9` `System.Text.Json`.
   - `voiceprint.py` (`decode_audio_to_16k_mono`): chặn fallback raw PCM khi bytes mở đầu bằng magic header container (`RIFF`, `fLaC`, `OggS`, `\x1a\x45\xdf\xa3`, `ID3`, `ftyp` tại offset 4) và chuẩn hoá lỗi `soundfile` khi có `format_hint` tường minh sang `ValueError`.
   - `voiceprint.py` (`enroll_student`): sắp xếp và gộp các đoạn `(start, end)` chồng lấn hoặc liền kề từ `vad_fn` (clamp vào `[0, len(audio)]`) trước khi cắt `speech_chunks` và tính `speech_duration_s` / `noise_samples`.
   - `schemas.py` (`CreateSessionRequest.ttl_seconds`, `VisualTelemetryMessage.t_ms`): dùng `StrictInt` để từ chối boolean JSON (`true`/`false`) thay vì ép kiểu thành `1`/`0`.
   - Bổ sung 16 test hồi quy trong `test_auth.py`, `test_schemas.py`, `test_voiceprint.py` (tổng 44 test cases).

#### Danh sách commit
- `9671af2` — `feat(pace): add PACE configuration fields and CLI flags` (`whisperlivekit/config.py`, `whisperlivekit/parse_args.py`, `tests/pace/__init__.py`, `tests/pace/test_config.py`)
- `0ff4187` — `feat(pace): implement two-way HMAC auth and Pydantic REST/WS schemas` (`whisperlivekit/pace/auth.py`, `whisperlivekit/pace/schemas.py`, `tests/pace/test_auth.py`, `tests/pace/test_schemas.py`)
- `507efa3` — `feat(pace): implement WeSpeaker voiceprint enrollment, Silero VAD QC, and TTL session store` (`whisperlivekit/pace/__init__.py`, `whisperlivekit/pace/voiceprint.py`, `whisperlivekit/pace/session_store.py`, `tests/pace/test_voiceprint.py`, `tests/pace/test_session_store.py`)
- `504eddd` — `docs(pace): record M1 implementation, commits, and test results` (`docs/pace-improve.md`)
- `d6050a0` — `fix(pace): harden M1 edge cases from challenger & reviewer findings` (`whisperlivekit/pace/auth.py`, `whisperlivekit/pace/schemas.py`, `whisperlivekit/pace/voiceprint.py`, `tests/pace/test_auth.py`, `tests/pace/test_schemas.py`, `tests/pace/test_voiceprint.py`)
- `dc140d5` — `docs(pace): record M1 challenger remediation commit and test results` (`docs/pace-improve.md`)

#### Mục complete
- [x] `config.py` & `parse_args.py` mở rộng đầy đủ cờ `--pace*` tương thích ngược 100%, validation chạy với mọi `backend`.
- [x] `auth.py` xác thực `gpuToken` (cả HS256 JWT và compact 2-part hex/base64url), `--pace-dev-no-auth`, và ký `turn_final` canonical JSON (từ chối `NaN`/`Infinity` theo RFC 8259).
- [x] `schemas.py` khớp chính xác contract `turn_final`, chặn boolean coercion bằng `StrictInt` ở `ttl_seconds` / `t_ms`, và cho phép `StudentMetrics` mở rộng ở Chặng 4 (`extra="allow"`).
- [x] `voiceprint.py` hoàn chỉnh `rms_normalize`, `WeSpeakerOnnxEmbedder`, `FakeSpeakerEmbedder`, Silero VAD offline, `decode_audio_to_16k_mono` (chặn PCM fallback trên container lỗi & chuẩn hoá `ValueError`), `enroll_student` (gộp VAD segments & `similar_pairs > 0.72`), và `maybe_adapt_ema` (an toàn trước `NaN`/`±Inf`).
- [x] `session_store.py` thread-safe kèm TTL & kiểm thử đa luồng.
- [x] 44/44 unit tests trong `tests/pace/`, 60/60 tests không hồi quy (`test_server.py`, `test_session_context.py`, `test_session_limits.py`), và `ruff check` đều pass sạch.

#### Mục fail / chưa làm
- Chưa tải/chạy model WeSpeaker ONNX thật từ HuggingFace trong Chặng 1 (dự kiến thực hiện ở smoke test model thật Chặng 3/M4 theo lộ trình; tensor I/O & FBank đã được xác minh trực tiếp qua file ONNX inspector trong khảo sát trước khi code và unit test mock).
- `basic_server.py`, `live_turn.py`, `router.py` thuộc phạm vi Chặng 2 (chưa chạm trong Chặng 1).

#### Phát hiện & Cải tiến tiềm năng
1. **Nhánh thoát sớm `else: return` tại `whisperlivekit/config.py` (trước đây dòng 334):**
   - Bất kỳ logic kiểm tra nào đặt sau khối `if self.backend == "cohere" ... elif self.backend == "funasr" ... else: return` sẽ bị bỏ qua với mọi backend mặc định (`auto`, `faster-whisper`, v.v.). Đã đặt PACE validation trước khối này và thêm test parametrize qua nhiều backend.
2. **Khác biệt schema giữa hai repo WeSpeaker ONNX công khai:**
   - `onnx-community/wespeaker-voxceleb-resnet34-LM` đặt file ở `onnx/model.onnx` với tensor `input_features` → `last_hidden_state`, trong khi `Wespeaker/wespeaker-voxceleb-resnet34-LM` đặt ở `voxceleb_resnet34_LM.onnx` với `feats` → `embs`; cả hai đều xuất embedding **chưa L2-normalize** (norm `~1.0626`) và yêu cầu **external utterance-level CMVN** trên 80-dim Kaldi FBank (`window_type="hamming"`, waveform scale `32768.0`). `WeSpeakerOnnxEmbedder` tự động xử lý cả hai biến thể.
3. **`FixedVADIterator` không tự đóng đoạn thoại tại EOF và bỏ qua đuôi `< 512` mẫu:**
   - `extract_speech_segments()` padding phần đuôi thành bội của `512` mẫu và chủ động đóng đoạn khi `vad.triggered` còn mở ở cuối buffer để không mất đoạn nói ở cuối clip enrollment.
4. **Sai số dấu phẩy động IEEE-754 tại biên `margin >= 0.15` & kiểm soát `NaN`/`Inf`:**
   - Phép trừ `0.95 - 0.80` trong float64 cho kết quả `0.1499999999999999 < 0.15`, đồng thời mọi phép so sánh `<` với `NaN` đều trả về `False`. Đã thêm dung sai `1e-9` (`margin + 1e-9 >= 0.15`) và kiểm tra `math.isfinite` / `np.isfinite` ở đầu `maybe_adapt_ema()`, cùng `allow_nan=False` trong `canonical_json()`.
5. **Hardening giải mã audio & Pydantic v2 `StrictInt`:**
   - Không fallback về raw PCM khi bytes mang magic header container (`RIFF`, `fLaC`, `OggS`, WebM EBML, `ID3`, `ftyp`) và thống nhất ném `ValueError` khi decode container lỗi; dùng `StrictInt` cho `ttl_seconds` và `t_ms` để tránh ép kiểu boolean JSON.

#### Mục cần thêm context
- Không có vướng mắc chặn Chặng 2. Các điểm đối chiếu ở Chặng 4–5 (danh sách chỉ số `student_metrics` mở rộng và endpoint TTS sidecar) tiếp tục giữ nguyên theo Chặng 0.

#### Kết quả kiểm thử / đo đạc thực tế
```text
$ .venv/bin/ruff check whisperlivekit tests
All checks passed!

$ .venv/bin/pytest -v tests/pace/
======================== 44 passed, 1 warning in 3.39s =========================

$ .venv/bin/pytest -q tests/test_server.py tests/test_session_context.py tests/test_session_limits.py
60 passed, 1 warning in 8.22s
```

---

### Chặng 2 — WebSocket Turn-Based & Live Pass 1 Streaming

#### Đã làm gì
1. **Triển khai Pass 1 Live Turn State (`whisperlivekit/pace/live_turn.py`):**
   - Định nghĩa `TurnPhase` (`ACTIVE`, `FINALIZING`, `ENDED`, `CANCELLED`), `SanitizedFaceTelemetry`, `VisualTelemetrySample`, và `TurnState` quản lý trọn vẹn vòng đời 1 lượt hỏi–đáp.
   - Bộ đệm PCM 16kHz s16le (`pcm_buffer: bytearray`) tự xử lý ranh giới frame lẻ byte (`_pending_odd_byte`) và áp ngưỡng an toàn `max_pcm_bytes` (mặc định 32 MB), kèm `full_audio_float32()` và `duration_s`.
   - Hàng đợi `visual_telemetry` giới hạn kích thước (`deque(maxlen=6000)`) kèm timestamp `t_ms` và `server_ms`; làm sạch/chặn các giá trị phi hữu hạn (`NaN`, `±Inf`) cho `lip_modulation` (`[0.0, 10.0]`) và `gaze_forward` (`bool` → `1.0/0.0`, float hữu hạn → `[0.0, 1.0]`, non-finite → `0.0`) trước khi sử dụng hoặc ký `turn_final`.
   - Triển khai `build_turn_prompt(domain_terms, question, extra_context, max_chars=MAX_SESSION_CONTEXT_CHARS)`: loại bỏ `\x00`, cắt ghép có thứ tự ưu tiên và luôn bảo đảm `<= 1000` ký tự vượt qua `normalize_session_context()` mà không ném `ValueError`.
   - Khởi tạo ASR processor theo từng lượt qua `online_factory(args, engine.asr, language=..., context=...)` (chỉ truyền `context` khi `supports_session_context()` trả `True`), đồng thời hỗ trợ tiêm `asr_processor` / `processor_factory` hoặc chạy khi `transcription_engine is None`.
   - `process_audio_chunk()` chạy song song ASR streaming (`insert_audio_chunk(samples, duration_s)` + `process_iter()` dưới lock qua `asyncio.to_thread`) và live voiceprint trên cửa sổ trượt `1.5s` (`24000` mẫu, hop `0.5s` = `8000` mẫu) kết hợp boost nhẹ từ `lip_modulation` gần nhất (`face_visible=True`, clamp `confidence` hữu hạn trong `[0.0, 1.0]`) để phát `LiveUpdateMessage`.
   - `end_turn()` flush `asr_processor.finish()`, gọi hook `refiner.refine_turn(...)` cho Chặng 3 (hỗ trợ cả sync và async) hoặc xuất fallback `TurnFinalMessage` ký HMAC từ dữ liệu Pass 1; `cancel_turn()` dọn toàn bộ buffer/telemetry và không phát `turn_final`.
2. **Triển khai REST & WebSocket Router (`whisperlivekit/pace/router.py` & `whisperlivekit/pace/__init__.py`):**
   - `pace_router = APIRouter(prefix="/api/v1/pace", tags=["pace"])` với dependency resolution an toàn cho `TestClient(..., lifespan="off")` (tự fallback/lazy-init `pace_session_store` và `WeSpeakerOnnxEmbedder` trên `app.state`, đọc an toàn `transcription_engine` và `pace_turn_refiner`).
   - Xác thực `gpuToken` (hỗ trợ `--pace-dev-no-auth`): REST dùng `Authorization: Bearer ...` (`pace:session`, riêng `/enroll` cho phép `pace:session` hoặc `pace:enroll`); WS đọc `?token=` hoặc header qua `websocket_token()` và từ chối trước `accept()` bằng `deny_upgrade()` (`401`/`4401` khi auth lỗi, `404`/`4404` khi thiếu session).
   - Quy đổi timestamp `created_at` / `expires_at` của `SessionResponse` sang Unix epoch giây bằng `time.time() - store._clock()` trong khi giữ `SessionStore` nội bộ chạy `time.monotonic()`.
   - Hoàn chỉnh các endpoint `POST /api/v1/pace/sessions` (`201`, `409`, `400`), `GET /api/v1/pace/sessions/{id}`, `DELETE /api/v1/pace/sessions/{id}`, `POST /api/v1/pace/sessions/{id}/enroll` (hỗ trợ cả `multipart/form-data` và raw audio body WAV/OGG/WebM/PCM, giới hạn 50 MB → `413`, trả `similar_pairs`), và `WS /api/v1/pace/sessions/{id}/ws` hỗ trợ đa lượt liên tiếp (`start_turn`, binary PCM, `visual_telemetry`, `end_turn`, `cancel_turn`, frame lỗi JSON non-fatal).
3. **Gắn vào FastAPI app (`whisperlivekit/basic_server.py`):**
   - Thêm `expose_headers=["X-Audio-Format"]` vào `CORSMiddleware` trong `create_app()`.
   - Khi `config.pace` bật, khởi tạo `pace_session_store`, `pace_embedder=None`, `pace_turn_refiner=None` trên `application.state` và mount `pace_router`; giữ nguyên 100% các route gốc.
4. **Kiểm thử tự động (`tests/pace/`):**
   - Thêm 4 file test mới: `test_live_turn.py`, `test_router_rest.py`, `test_router_ws.py`, và `test_server_regression.py` (tổng 62 test cases sau vòng remediation Chặng 2), phủ đầy đủ PCM odd-byte atomic cap, concurrent telemetry snapshot, auth/scope/session-bound token, multipart & raw PCM/OGG-Opus với Silero VAD ONNX thật, WS đa lượt `start_turn`/`cancel_turn`/`end_turn`, precedence ngôn ngữ, `validation_error`, và bảo toàn `/health`, `/v1/models`, `/asr`, `/v1/listen`, `/v1/audio/transcriptions`.
5. **Khắc phục 3 lỗi & 2 điểm polish từ Adversarial Challenge & Review Chặng 2 (`bae26aa`):**
   - **`live_turn.py` (`TurnState.append_pcm`):** tính `next_pending` và `aligned` cục bộ trước khi kiểm tra `max_pcm_bytes`, chỉ cập nhật `self._pending_odd_byte` và `self.pcm_buffer` sau khi vượt qua ngưỡng kích thước để chunk quá cỡ lẻ byte không làm lệch/hỏng PCM về sau.
   - **`router.py` (`pace_turn_websocket` `start_turn`):** chuẩn hoá/strip `start_msg.language` (`""`/khoảng trắng → `None`), sửa thứ tự ưu tiên ngôn ngữ (`start_msg.language` → `session.language` nếu khác `"auto"` → `None` để không ghi đè `--lan` của server bằng `"auto"` khiến `cohere` sentence trimming lỗi), và bọc `TurnState(...)` trong `try ... except ValueError` để trả khung JSON `validation_error` thay vì rớt WebSocket.
   - **`router.py` (`POST /api/v1/pace/sessions`):** chuẩn hoá/strip `body.session_id` (khoảng trắng → HTTP `400`), kiểm tra `claims.session_id` và từ chối HTTP `401` nếu `gpuToken` gắn `session_id` cố gắng tạo session không ràng buộc (`session_id=None`).
   - **Polish (`live_turn.py`):** bổ sung fallback cắt một dòng cho `build_turn_prompt(..., max_chars <= 2)` khi có nhiều section (`max_chars >= 1`), và bảo vệ/snapshot `visual_telemetry` dưới `_telemetry_lock` trước khi đưa vào `asyncio.to_thread()` để tránh `RuntimeError: deque mutated during iteration`.

#### Danh sách commit
- `297ee48` — `feat(pace): implement Pass 1 live turn state, prompt budgeting, and telemetry sanitization` (`whisperlivekit/pace/live_turn.py`, `tests/pace/test_live_turn.py`)
- `7a0a214` — `feat(pace): implement REST/WS router and wire PACE into basic_server` (`whisperlivekit/pace/router.py`, `whisperlivekit/pace/__init__.py`, `whisperlivekit/basic_server.py`, `tests/pace/test_router_rest.py`, `tests/pace/test_router_ws.py`, `tests/pace/test_server_regression.py`)
- `ceb6398` — `docs(pace): update Chặng 2 review log and roadmap` (`docs/pace-improve.md`)
- `bae26aa` — `fix(pace): harden M2 turn state, WS language handling, and session-bound auth` (`whisperlivekit/pace/live_turn.py`, `whisperlivekit/pace/router.py`, `tests/pace/test_live_turn.py`, `tests/pace/test_router_rest.py`, `tests/pace/test_router_ws.py`)
- `5e8eb57` — `docs(pace): record M2 challenger remediation commit and test results` (`docs/pace-improve.md`)

#### Mục complete
- [x] `live_turn.py` hoàn chỉnh vòng đời `TurnState`, PCM odd-byte atomic buffer, `build_turn_prompt` `<= 1000` ký tự (kể cả `max_chars=1..2`), telemetry clamping + snapshot thread-safe, `SessionASRProxy` isolation theo từng lượt, live voiceprint `1.5s` + `lip_modulation` boost, hook `refiner`, Pass-1 signed `turn_final`, và `cancel_turn`.
- [x] `router.py` hoàn chỉnh REST CRUD + `/enroll` (multipart & raw body) + WS đa lượt, xác thực `gpuToken` (kể cả chặn session-bound token tạo session `session_id=None`) / `--pace-dev-no-auth`, `deny_upgrade()` pre-accept, precedence ngôn ngữ + `validation_error` non-fatal, và tương thích `lifespan="off"`.
- [x] `basic_server.py` thêm `expose_headers=["X-Audio-Format"]`, mount `pace_router` có điều kiện theo `config.pace`, bảo toàn 100% route gốc.
- [x] 62/62 test trong `tests/pace/`, 159/159 test trong 8 bộ hồi quy lõi (1 skipped do phụ thuộc nền tảng), và `ruff check whisperlivekit tests` đều pass sạch.

#### Mục fail / chưa làm
- `segmentation.py`, `av_fusion.py`, và `turn_refiner.py` (Pass 2) thuộc phạm vi Chặng 3 (hiện `TurnState.end_turn()` sử dụng nhánh Pass-1 fallback có chữ ký HMAC chuẩn khi `pace_turn_refiner is None`).
- Smoke test tải WeSpeaker ONNX thật từ HuggingFace và `faster-whisper` trên CPU thuộc Chặng 3 / M4 theo lộ trình.

#### Phát hiện & Cải tiến tiềm năng
1. **Tương thích `TestClient(..., lifespan="off")` trong `basic_server.py`:**
   - `lifespan()` mới khởi tạo `app.state.transcription_engine`; vì vậy việc khởi tạo `pace_session_store` (cùng lazy `pace_embedder`) ngay trong `create_app()` giúp `TestClient` và server chạy `lifespan="off"` hoạt động không phụ thuộc model ASR.
2. **Bảo vệ `OnlineASRProcessor` khi mock ASR & tách biệt ngữ cảnh theo từng lượt:**
   - `OnlineASRProcessor.__init__` đọc trực tiếp `asr.tokenizer`, `asr.confidence_validation`, `asr.buffer_trimming`, `asr.buffer_trimming_sec`, và `SimulStreamingOnlineProcessor.insert_audio_chunk()` bắt buộc tham số thứ 2 `audio_stream_end_time`. `TurnState` luôn truyền đủ 2 tham số `(samples_f32, self.duration_s)` và bỏ qua `context` cho các backend không hỗ trợ prompt (`_NON_PROMPT_BACKENDS` như `cohere`).
3. **Làm sạch giá trị phi hữu hạn trên `VisualTelemetryMessage` và `SessionResponse` epoch timestamps:**
   - `FaceTelemetry` chấp nhận `+Inf` ở `lip_modulation` và `NaN`/`±Inf` ở `gaze_forward`; `TurnState.ingest_visual_telemetry()` chuẩn hóa mọi giá trị này về khoảng hữu hạn ngay khi nhận frame WS để `canonical_json(..., allow_nan=False)` khi ký `turn_final` không bao giờ lỗi.
   - `router.py` quy đổi `SessionStore._clock()` (monotonic) sang Unix epoch giây ở tầng API response mà vẫn giữ TTL miễn nhiễm chỉnh đồng hồ hệ thống bên trong `SessionStore`.
4. **Kiểm thử `/enroll` bằng speech người thật đóng gói sẵn trong repo:**
   - Khám phá sẵn 2 fixture LibriSpeech 16kHz (`tests/fixtures/sortformer_2spk/6930-75918-0000.flac` và `7902-96591-0000.flac`), cho phép test `/enroll` chạy qua Silero VAD ONNX thật và PyAV OGG/Opus encoder không cần mock VAD.
5. **Hardening Chặng 2 (nguyên tử bộ đệm PCM, precedence ngôn ngữ, và token ràng buộc session):**
   - Khi `session.language == "auto"` (mặc định của `CreateSessionRequest`), việc truyền `"auto"` vào `SessionASRProxy` làm `_override_language=True` và ghi đè `--lan` của server; chỉ truyền override khi `start_turn` hoặc `session.language` khác `"auto"` giúp giữ nguyên cấu hình `--lan` và tương thích với `cohere` `sentence` trimming.
   - Với `POST /api/v1/pace/sessions`, kiểm tra tường minh `claims.session_id is not None and normalized_sid is None` ngăn `gpuToken` ràng buộc phiên tạo session UUID ngẫu nhiên ngoài phạm vi được cấp.

#### Mục cần thêm context
- Không có vướng mắc chặn Chặng 3. Khi bước sang Chặng 4–5 vẫn cần đối chiếu hợp đồng mở rộng `student_metrics` và endpoint/payload sidecar TTS từ `PACE-BE` / `PACE-FE`.

#### Kết quả kiểm thử / đo đạc thực tế
```text
$ .venv/bin/ruff check whisperlivekit tests
All checks passed!

$ .venv/bin/pytest -v tests/pace/
======================== 62 passed, 1 warning in 5.91s =========================

$ .venv/bin/pytest -q tests/test_server.py tests/test_session_context.py tests/test_session_limits.py tests/test_backends.py tests/test_audio_formats.py tests/test_pause_segmentation.py tests/test_speaker_boundaries.py tests/test_streaming_lifecycle.py
159 passed, 1 skipped, 1 warning in 10.64s
```

---

### Chặng 3 — Pass 2 Chốt Lượt (Full-Turn ASR + Segmentation + Audio-Visual Late Fusion)

#### Đã làm gì
1. **Khoá đồng bộ trên `DefenseSession` cho cập nhật centroid (`whisperlivekit/pace/session_store.py`):**
   - Bổ sung `_lock: threading.RLock` vào `DefenseSession`, bọc `enrolled_centroids()`, `student_names()`, `to_response()`, và thêm `DefenseSession.update_student_centroid()`.
   - Bảo đảm thứ tự khoá nhất quán **ngoài `SessionStore._lock` → trong `DefenseSession._lock`** ở `update_student_enrollment()` và `update_student_centroid()` để loại bỏ deadlock và race condition khi Pass 2 EMA chạy song song với Pass 1 hoặc REST API.
2. **Triển khai Pass 2 Turn Segmentation (`whisperlivekit/pace/segmentation.py`):**
   - Định nghĩa `AudioSegment` (kẹp hữu hạn `start`, `end`, `confidence`, thuộc tính `duration_s`) và Protocol `TurnSegmenter`.
   - `PyannoteSegmenter`: lazy-import `pyannote.audio` trong `_ensure_loaded()` dưới `threading.Lock`, hỗ trợ `is_available()`, injectable `model_loader`, powerset decoding 7 lớp (`pyannote/segmentation-3.0`: `0` silence, `1..3` single speaker, `4..6` overlap pair), gộp khoảng lặng ngắn `< min_gap_s`, lọc đoạn `< min_segment_s`, và tổng hợp xác suất đa cửa sổ.
   - `SileroChangePointSegmenter`: tái sử dụng `extract_speech_segments()` (Silero VAD ONNX đóng gói sẵn hoặc injectable `vad_fn`), trượt hai nửa cửa sổ trái/phải không chồng lấn với `SpeakerEmbedder` cosine distance, bắt đỉnh cục bộ `>= change_threshold` kèm greedy NMS theo `min_segment_s` (an toàn với lát `< 400` mẫu / RMS thấp).
   - `create_segmenter(backend=...)`: hỗ trợ `"auto"`, `"pyannote"`, `"silero"` — tự động fallback sang `SileroChangePointSegmenter` khi thiếu `pyannote.audio` / `HF_TOKEN` / CUDA GPU, và ném `RuntimeError` rõ ràng khi ép `"pyannote"` mà thiếu điều kiện.
3. **Triển khai Confidence-Gated Audio-Visual Late Fusion (`whisperlivekit/pace/av_fusion.py`):**
   - Triển khai `FusedSegment`, `FusionResult`, và `AudioVisualFusion` theo công thức `S_final(i) = alpha * S_audio(i) + (1 - alpha) * S_visual(i)` trên cửa sổ telemetry `±150ms`.
   - Tự động chọn hệ thời gian `t_ms` (turn-relative) hoặc fallback `server_ms` nếu `t_ms` ở thang epoch; mở rộng lát `< 400` mẫu khi turn audio đủ dài và có năng lượng; kẹp hữu hạn toàn bộ float chống `NaN`/`±Inf` cho `canonical_json(..., allow_nan=False)`.
   - Gating chuẩn: `alpha = 1.0` khi không có telemetry / không có mặt `face_visible`; `alpha = 0.45` khi đoạn `< 1.5s` hoặc `best_audio_score < 0.65` hoặc `margin < 0.10` kèm đúng `1` sinh viên cử động môi; `alpha = 0.80` cho các trường hợp còn lại.
   - Xử lý `external_noise` (`external_noise_segments` khi có enrollment, `best_audio_score < noise_audio_threshold`, có mặt hiển thị và `0/N` cử động môi; bảo toàn segment khi `enrolled_centroids` rỗng) và `overlap` (`is_overlap`, `overlap_speakers`, `overlap_duration_s`).
4. **Triển khai Pass 2 Orchestrator & Gắn kết Router/Server (`whisperlivekit/pace/turn_refiner.py`, `router.py`, `basic_server.py`, `__init__.py`):**
   - `TurnRefiner.refine_turn()` chạy song song qua `asyncio.gather(..., asyncio.to_thread(...))` Full-Turn `faster-whisper` (`beam_size=5`, `word_timestamps=True`, `initial_prompt=turn_state.prompt_context`, `condition_on_previous_text=True`) và `TurnSegmenter`.
   - Tự động phân giải `WhisperModel` từ `asr_fn` → `whisper_model` → `FasterWhisperASR.model` → `SimulStreamingASR.fw_encoder` (kiểm tra không phải thư mục encoder-only thiếu `model.bin`/`decoder.bin`) → `WhisperModel` cache lazy, luôn materialise generator `list(segments_iter)` **bên trong lock**; tương thích M2 khi `config.transcription is False` không có `WhisperModel` bằng cách dùng `turn_state.committed_tokens`.
   - Loại bỏ từ trong `external_noise_segments`, căn chỉnh từ theo đoạn hợp nhất, làm mượt người nói theo ranh giới câu/dấu câu (`.`, `!`, `?`, `。`, `！`, `？`, và khoảng nghỉ `>= 0.8s`) mà không làm hỏng đổi lượt đa câu hoặc `is_overlap`, thực hiện Controlled EMA Adaptation (`maybe_adapt_ema` + `session.update_student_centroid`), tính `student_metrics` cơ bản & `silent_students`, đo `pass2_latency_ms`, và ký HMAC-SHA256 xuất `TurnFinalMessage`.
   - Cập nhật `_get_turn_refiner()` trong `router.py` (lazy-init trên `app.state` hỗ trợ `TestClient(..., lifespan="off")`), khởi tạo sẵn trong `basic_server.py:lifespan()`, và export đầy đủ các biểu tượng Chặng 3 trong `whisperlivekit/pace/__init__.py`.
5. **Kiểm thử tự động & Smoke Test model thật trên CPU (`tests/pace/`):**
   - Bổ sung `tests/pace/test_segmentation.py` (6 tests), `tests/pace/test_av_fusion.py` (3 tests), `tests/pace/test_turn_refiner.py` (5 tests), mở rộng `tests/pace/test_session_store.py` (+1 concurrency test) và `tests/pace/test_router_ws.py` (+1 test auto-wiring Pass 2 WS) → tổng **78 tests** trong `tests/pace/`.
   - Chạy smoke test end-to-end trên CPU với model thật (`onnx-community/wespeaker-voxceleb-resnet34-LM`, `silero_vad.onnx` đóng gói sẵn, và `Systran/faster-whisper-small` int8) trên 2 mẫu LibriSpeech 16kHz (`tests/fixtures/sortformer_2spk/`).

#### Danh sách commit
- `ec9c55b` — `feat(pace): add DefenseSession lock and Pass 2 TurnSegmenter backends` (`whisperlivekit/pace/session_store.py`, `whisperlivekit/pace/segmentation.py`, `tests/pace/test_session_store.py`, `tests/pace/test_segmentation.py`)
- `40cc3d9` — `feat(pace): implement confidence-gated AudioVisualFusion` (`whisperlivekit/pace/av_fusion.py`, `tests/pace/test_av_fusion.py`)
- `7c57f8f` — `feat(pace): implement TurnRefiner Pass 2 pipeline and wire router/server` (`whisperlivekit/pace/turn_refiner.py`, `whisperlivekit/pace/router.py`, `whisperlivekit/pace/__init__.py`, `whisperlivekit/basic_server.py`, `tests/pace/test_turn_refiner.py`, `tests/pace/test_router_ws.py`)
- `6807126` — `docs(pace): record M3 Pass 2 implementation, smoke test, and test results` (`docs/pace-improve.md`)
- `f42ba7c` — `docs(pace): record M3 verification status after quota interruption` (`docs/pace-improve.md`)
- `aa59cdb` — `fix(pace): harden M3 Pass 2 EMA guard, async fusion offload, noise check, and VAD sort` (`whisperlivekit/pace/segmentation.py`, `whisperlivekit/pace/av_fusion.py`, `whisperlivekit/pace/turn_refiner.py`, `tests/pace/test_segmentation.py`, `tests/pace/test_av_fusion.py`, `tests/pace/test_turn_refiner.py`)
- *(Doc commit ngay sau `aa59cdb`: `docs(pace): record M3 independent review fixes and final verification`)*

#### Mục complete
- [x] `DefenseSession` thread-safe với `_lock` (`RLock`) và thứ tự khoá an toàn cùng `SessionStore`.
- [x] `segmentation.py` hoàn chỉnh `PyannoteSegmenter` (powerset + multi-window), `SileroChangePointSegmenter` (Silero VAD ONNX + embedding change-point + greedy NMS + sắp xếp đoạn VAD trước khi gộp), và `create_segmenter` auto fallback.
- [x] `av_fusion.py` hoàn chỉnh cửa sổ `±150ms`, timebase fallback `t_ms`/`server_ms`, gating `0.80`/`0.45`/`1.0`, lọc `external_noise` (chỉ khi đã có `audio_scores`), xử lý `overlap`, bảo vệ `< 400` mẫu và `NaN`/`±Inf`.
- [x] `turn_refiner.py` hoàn chỉnh chạy song song Full-Turn `faster-whisper` + `TurnSegmenter`, offload `av_fusion.fuse()` sang `asyncio.to_thread()`, resolver `WhisperModel` kèm materialise generator trong lock, làm mượt ranh giới câu, Controlled EMA (chặn thích nghi khi visual ghi đè audio top-1), `student_metrics` cơ bản & `silent_students`, `pass2_latency_ms`, và ký HMAC `turn_final`.
- [x] `router.py`, `basic_server.py`, `pace/__init__.py` gắn kết Pass 2 trọn vẹn mà vẫn tương thích `lifespan="off"` và bảo toàn 100% route gốc.
- [x] 79/79 tests trong `tests/pace/`, 159/159 tests trong 8 bộ hồi quy lõi (1 skipped), `ruff check`, và smoke test model thật trên CPU đều pass sạch.

#### Mục fail / chưa làm
- Chưa test thực tế `PyannoteSegmenter` với `pyannote/segmentation-3.0` thật do máy dev là CPU-only và không có `HF_TOKEN` / `pyannote.audio` (đã kiểm chứng powerset decoding & multi-window aggregation qua mocked `model_loader`).
- Các chỉ số lưu loát và hành vi nâng cao của `student_metrics` (WPM, pause/hesitation ratio, gaze/lip engagement) thuộc Chặng 4; tích hợp TTS sidecar và E2E `PACE-BE`/`PACE-FE` thuộc Chặng 5.

#### Phát hiện & Cải tiến tiềm năng
1. **`importlib.util.find_spec("pyannote.audio")` ném `ModuleNotFoundError` khi thiếu package cha `pyannote`:**
   - Trong Python 3.12, gọi `find_spec("pyannote.audio")` khi chưa cài `pyannote` không trả `None` mà ném `ModuleNotFoundError`; đã bọc `try ... except ModuleNotFoundError` trong `PyannoteSegmenter.is_available()`.
2. **Bảo vệ trường hợp chưa enroll (`enrolled_centroids == {}`) trước nhiễu thị giác nhỏ:**
   - Khi chưa có centroid nào được enroll, dù `lip_modulation` có nhiễu rất nhỏ (`~0.02`), `AudioVisualFusion` không được gắn nhãn nhầm sang một sinh viên chưa mở miệng (`active_lip_count == 0`) và không được lọc nhầm thành `external_noise`; chỉ gán `student_id` khi có tín hiệu audio dương hoặc khuôn mặt thực sự cử động môi (`>= lip_active_threshold`).
3. **Materialise lazy generator `WhisperModel.transcribe()` bên trong lock & guard `SimulStreamingASR.fw_encoder`:**
   - `faster_whisper.WhisperModel.transcribe()` trả về generator lười nên toàn bộ giải mã CTranslate2 chỉ chạy khi lặp `list(segments_iter)`; bắt buộc giữ lock cho tới khi materialise xong. Đồng thời kiểm tra sự tồn tại của `model.bin`/`decoder.bin` nếu `fw_encoder` trỏ tới thư mục cục bộ để tránh lỗi khi backend dùng `--encoder-model-path` chỉ có encoder.
   - Lưu ý cho Chặng 5 (tối ưu concurrency GPU): `SimulStreamingOnlineProcessor` ở Pass 1 gọi `fw_encoder.encode()` không qua `_session_lock`, nên ở cấu hình 1 GPU nhiều phiên song song có thể cân nhắc chia sẻ lock hoặc tách worker/model riêng giữa Pass 1 và Pass 2.
4. **Cầu nối thời gian `t_ms` vs `server_ms` và tương thích M2 `transcription=False`:**
   - Client/test có thể gửi `t_ms` tương đối theo lượt (`0..duration_ms`) trong khi `TestClient` chạy nhanh hơn thời gian thực (`server_ms ~ 1–5ms`), hoặc ngược lại client gửi Unix epoch `t_ms` (`> 1e12`). Heuristic chọn `t_ms` khi nằm trong biên lượt và fallback `server_ms` khi ở thang epoch giúp căn khớp chính xác `±150ms` ở cả hai kịch bản.

#### Mục cần thêm context
- Không có vướng mắc chặn Chặng 4. Trước khi triển khai Chặng 4–5 cần chốt với `PACE-BE` / `PACE-FE`: (1) danh sách khóa mở rộng cụ thể trong `student_metrics` (WPM, pause threshold ms, filler words tiếng Việt/Anh, `gaze_forward_ratio`, `lip_engagement`), và (2) URL/payload chuẩn của dịch vụ TTS sidecar (`--pace-tts-url`).

#### Trạng thái cổng kiểm định Chặng 3
- **PASSED** (đã hoàn tất review & adversarial hardening thủ công độc lập tại commit `aa59cdb`).
- 4 lỗi biên cạnh đã phát hiện và khắc phục kèm regression test:
  1. `segmentation.py` (`SileroChangePointSegmenter._get_vad_regions`): sắp xếp các đoạn VAD theo `(s, e)` trước khi gộp để không làm rơi đoạn sớm khi `vad_fn` trả về chưa sắp thứ tự.
  2. `av_fusion.py` (`AudioVisualFusion.fuse`): bổ sung điều kiện `and bool(audio_scores)` khi lọc `external_noise` để không loại nhầm lời nói khi `embedder is None` hoặc chưa tính được điểm audio.
  3. `turn_refiner.py` (`TurnRefiner._run_ema_adaptation`): chỉ cập nhật centroid EMA khi `seg.student_id` thực sự là người đứng đầu điểm audio trong `seg.audio_scores` (so sánh trực tiếp với `max(seg.audio_scores.values())` thay vì `best_audio_score` đã làm tròn 4 chữ số), tránh cập nhật nhầm giọng khi visual gating (`alpha=0.45`) ghi đè.
  4. `turn_refiner.py` (`TurnRefiner.refine_turn`): offload `self.av_fusion.fuse(...)` sang `asyncio.to_thread(...)` để không chặn event loop.

#### Kết quả kiểm thử / đo đạc thực tế
- **Lint & Test tự động (trạng thái code Chặng 3 `aa59cdb`):**
```text
$ .venv/bin/ruff check whisperlivekit tests
All checks passed!

$ .venv/bin/pytest -v tests/pace/
======================== 79 passed, 1 warning in 7.97s =========================

$ .venv/bin/pytest -q tests/test_server.py tests/test_session_context.py tests/test_session_limits.py tests/test_backends.py tests/test_audio_formats.py tests/test_pause_segmentation.py tests/test_speaker_boundaries.py tests/test_streaming_lifecycle.py
159 passed, 1 skipped, 1 warning in 11.33s
```
- **Smoke test model thật trên CPU (`onnx-community/wespeaker-voxceleb-resnet34-LM` + `silero_vad.onnx` + `Systran/faster-whisper-small` int8, audio ghép 2 người nói LibriSpeech dài `7.1s`, enroll nhân đôi clip để đạt `>= 3.0s` speech QC):**
```text
LOAD wespeaker_ms=840.0 fw_small_ms=1627.4 segmenter=silero
RUN=cold pass2_latency_ms=3761.44 duration_s=7.1 silent=[] sig_ok=True
  [1.06..3.66] s1 alpha=1.0 conf=0.6902 words=8: Concorde returned to its place amidst the tents.
  [4.46..6.24] s2 alpha=1.0 conf=0.6835 words=8: I'm from the cutter lying off the coast.
RUN=warm pass2_latency_ms=3488.88 duration_s=7.1 silent=[] sig_ok=True
  [1.06..3.66] s1 alpha=1.0 conf=0.6902 words=8: Concorde returned to its place amidst the tents.
  [4.46..6.24] s2 alpha=1.0 conf=0.6835 words=8: I'm from the cutter lying off the coast.
```

---

### Chặng 4 — Mở rộng `student_metrics` (Delivery/Fluency) & TTS Streaming Proxy

#### Đã làm gì
1. **Delivery/Fluency Metrics (`whisperlivekit/pace/schemas.py`, `fluency_metrics.py`, `turn_refiner.py`, `__init__.py`):**
   - Bổ sung `PauseEvent`, `FillerEvent`, `VoicedHesitationEvent`, `TtsStreamRequest`, và mở rộng `StudentMetrics` (giữ nguyên toàn bộ trường Chặng 3 + `extra="allow"`): `student_name`, `share_ratio`, `wpm`, `articulation_wpm`, `pause_count`, `long_pause_count`, `total_pause_s`, `longest_pause_s`, `pauses`, `filler_count`, `fillers`, `voiced_hesitation_count`, `voiced_hesitations`, `energy_db_mean`, `energy_db_std`, `eye_contact_ratio`, `lip_engagement`.
   - `fluency_metrics.py`: đo `response_latency_s`, khoảng khựng nội bộ cùng sinh viên (`>= 0.5s`, dài `>= 1.2s`, bỏ qua khoảng đổi lượt), từ đệm Việt–Anh chuẩn hóa NFC (đa từ trước đơn từ để không đếm trùng) + lặp từ liên tiếp, `voiced_hesitations` 2 loại (`untranscribed_vad` & `stretched_word`), `wpm` vs `articulation_wpm`, năng lượng RMS dBFS theo khung `50ms` (bỏ qua đoạn overlap & dưới `-65 dB`), và chỉ số camera `eye_contact_ratio` / `lip_engagement` (`None` khi tắt cam).
   - Gắn trực tiếp vào `TurnRefiner.refine_turn()` (cả fast-path `< 400` mẫu).
2. **TTS 24kHz PCM Streaming Proxy (`whisperlivekit/pace/tts_proxy.py`, `config.py`, `parse_args.py`, `basic_server.py`):**
   - Bổ sung `--pace-tts-api-key`, `--pace-tts-model`, `--pace-tts-source-rate`, `--pace-tts-output-rate` (kèm validation đặt trước nhánh thoát sớm `cohere`/`funasr`).
   - Triển khai `sanitize_text_for_speech()` (lọc markdown ảnh, fenced code block, URL, unwrap inline backtick), `PcmDownsampler` (căn biên `2 * factor` byte kể cả khi `factor == 1`, trung bình/clip Int16 `<i2`), và `POST /api/v1/tts/stream` xác thực `pace:tts`/`pace:session`, lỗi cấu hình/upstream → `503`, text rỗng sau lọc → `400`, stream `X-Audio-Format: pcm_s16le;rate=24000;channels=1` + `X-Accel-Buffering: no`.
   - Đóng `app.state.pace_tts_http_client` gọn gàng trong `basic_server.py:lifespan()` `finally:`.
3. **Kiểm thử tự động:** `tests/pace/test_fluency_metrics.py`, `tests/pace/test_tts_proxy.py`, mở rộng `tests/pace/test_config.py`.

#### Danh sách commit
- `741fc31` — `feat(pace): implement Chặng 4 delivery fluency metrics and wire into TurnRefiner`
- `c3c4bb0` — `feat(pace): implement TTS 24kHz PCM streaming proxy (/api/v1/tts/stream)`

#### Mục complete
- [x] `fluency_metrics.py` + `schemas.py` + tích hợp `TurnRefiner` (đầy đủ pause/filler/voiced hesitation/WPM/energy/gaze/share_ratio).
- [x] `tts_proxy.py` (`POST /api/v1/tts/stream`) + CLI flags + lifecycle cleanup + CORS `X-Audio-Format`.
- [x] 86/86 tests trong `tests/pace/` và `ruff check` sạch sau Chặng 4.

#### Mục fail / chưa làm
- Chưa kết nối thật tới container `vieneu-tts` (đã test đầy đủ bằng `httpx.MockTransport` cho cả happy path 48k→24k và lỗi 400/401/503).

---

### Chặng 5 — Đóng gói Docker GPU & Bộ Benchmark Ablation 3 Cấp Độ

#### Đã làm gì
1. **Packaging & Docker GPU (`pyproject.toml`, `compose.pace.yml`, `.env.pace.example`):**
   - Thêm optional extras `pace` (`httpx`, `onnxruntime`, `scipy`) và `pace-pyannote` (`pyannote.audio>=3.3,<4`) vào `pyproject.toml`.
   - Tạo `compose.pace.yml` (1 máy GPU, 2 container `wlk-engine` + `vieneu-tts` cô lập dependency trên internal bridge network `pace-net`, volume `hf-cache`, healthcheck `/health`) và `.env.pace.example`.
2. **3-Level Capstone Ablation Benchmark (`scripts/benchmark_pace_council.py`, `tests/pace/test_benchmark_script.py`):**
   - So sánh 3 cấp độ: `sortformer_baseline` (ghi nhận trần cứng 4 người nói), `pace_2pass_audio_only`, và `pace_2pass_av_fusion` (bóc tách `Overall Acc`, `Short <1.5s`, `Similar Voices`, `Noise Reject`, `DER 10ms`, `Latency P50/P95`), kèm tùy chọn `--run-asr` đo WER & Domain Term Recall (có/không `context + question`).
   - Hỗ trợ cả `--synthetic` (5 người nói có câu ngắn, cặp giọng gần nhau, overlap, external noise) lẫn `--manifest <json>` cho audio hội đồng thu thật.

#### Danh sách commit
- `2c7c94a` — `chore(pace): add pyproject pace extras and GPU docker-compose deployment`
- `66fb2ea` — `feat(pace): add 3-level Capstone ablation benchmark harness`
- *(Doc commit cuối: `docs(pace): record Chặng 4 and Chặng 5 implementation, commits, and benchmark results`)*

#### Mục complete
- [x] `pyproject.toml` extras `pace` / `pace-pyannote`, `compose.pace.yml` và `.env.pace.example` hợp lệ cú pháp.
- [x] `scripts/benchmark_pace_council.py` chạy sạch cả chế độ `--embedder fake` (unit test) lẫn `--embedder wespeaker` (model ONNX thật).
- [x] 87/87 tests trong `tests/pace/`, 159/159 tests hồi quy lõi (1 skipped), và `ruff` đều pass sạch.

#### Mục fail / chưa làm (chờ GPU server thuê ngoài & dữ liệu thật)
- Chưa dựng thực tế `docker compose -f compose.pace.yml up --build` (máy dev chưa có GPU CUDA active và chưa có image `vieneu-tts:v3-turbo` / `HF_TOKEN`).
- Chưa chạy `scripts/benchmark_pace_council.py --manifest <real_audio.json> --run-asr` trên bản ghi hội đồng 5 sinh viên thật (tiếng Việt + thuật ngữ code) để lấy bảng số liệu cuối cùng đưa vào báo cáo Capstone.
- Chưa kiểm thử E2E trực tiếp với `PACE-BE` (.NET 9) và `PACE-FE` (Next.js 14).

#### Phát hiện & Cải tiến tiềm năng
1. **Hành vi `WeSpeaker` trên audio tổng hợp (synthetic harmonic tones):**
   - Với `FakeSpeakerEmbedder`, AV Fusion đạt `Noise Reject = 100%` và giảm DER rõ rệt so với Audio-only. Với WeSpeaker ONNX thật trên sóng hài tổng hợp, embedding của các sóng sine nằm khá gần nhau nên `Noise Reject` trên `--synthetic` là `0.0%` và `DER` cao hơn — điều này bình thường vì WeSpeaker được huấn luyện trên giọng người thật; số liệu `DER`/`Noise Reject` đưa vào báo cáo nên chạy qua `--manifest` với audio ghi âm thật.
   - Dù vậy, ngay cả trên audio tổng hợp khó, AV Fusion vẫn kéo độ chính xác câu ngắn `< 1.5s` từ **`0.0%` → `100.0%`** và Overall từ **`85.7%` → `100.0%`**.
2. **`--synthetic` cần bypass Silero VAD khi chạy `--embedder wespeaker`:**
   - Silero VAD chỉ nhận `0.38s` trên sóng hài tổng hợp (`< 3.0s` enrollment QC); đã xử lý tự động trong `run_benchmark()` để chế độ `--synthetic` luôn chạy được mà không hạ ngưỡng QC thật.
3. **NeMo Sortformer đã có trong `.venv` nhưng bị chặn do máy dev không có GPU (`skipped_no_gpu`):**
   - Khi triển khai lên máy GPU thuê ngoài, `benchmark_pace_council.py` đã sẵn sàng nhận diện Sortformer để so sánh trực tiếp Level 0 vs Level 1 vs Level 2.

#### Kết quả kiểm thử / đo đạc thực tế (Chặng 4 & Chặng 5)
```text
$ .venv/bin/ruff check whisperlivekit tests scripts/benchmark_pace_council.py
All checks passed!

$ .venv/bin/pytest -q tests/pace/
87 passed, 1 warning in 19.45s

$ .venv/bin/pytest -q tests/test_server.py tests/test_session_context.py tests/test_session_limits.py tests/test_backends.py tests/test_audio_formats.py tests/test_pause_segmentation.py tests/test_speaker_boundaries.py tests/test_streaming_lifecycle.py
159 passed, 1 skipped, 1 warning in 10.57s
```
- **Real-model WeSpeaker ONNX 3-level ablation (`--synthetic --embedder wespeaker --repeats 2`):**
```text
## PACE Capstone 3-Level Ablation — `synthetic_5spk_council`

- Speakers: **5** | Audio duration: **13.70s** | Embedder: `wespeaker`

| Level | Status | Overall Acc | Short (<1.5s) | Similar Voices | Noise Reject | DER | Latency P50 (ms) | Latency P95 (ms) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `sortformer_baseline` | skipped_no_gpu | — | — | — | — | — | — | — | Sortformer installed; hard 4-speaker cap vs 5 council speakers |
| `pace_2pass_audio_only` | ok | 85.7% | 0.0% | 100.0% | 0.0% | 74.8% | 390.7 | 399.0 | 5-speaker capable |
| `pace_2pass_av_fusion` | ok | 100.0% | 100.0% | 100.0% | 0.0% | 54.7% | 382.3 | 383.9 | 5-speaker capable |
```

### Quyết định kiến trúc TTS — Chọn Azure AI Speech Neural TTS (Top 1)

- **Lý do chọn Azure AI Speech trên `PACE-BE` (.NET 9) thay vì mặc định self-host `vieneu-tts`:**
  1. **Giải phóng 100% VRAM máy GPU** cho `wlk-engine` (`faster-whisper large-v3` + `pyannote/segmentation-3.0` + `WeSpeaker`).
  2. **Viseme events chính chủ** trả kèm luồng audio để avatar giảng viên trên `PACE-FE` nhép miệng khớp khẩu hình thật (thay vì ước lượng theo biên độ âm lượng).
  3. **SSML song ngữ Việt–Anh** (`<lang xml:lang="en-US">...</lang>`) giúp đọc tự nhiên các thuật ngữ CNTT (*JWT, PostgreSQL, microservice, race condition*) không bị ngọng.
  4. **Tận dụng Azure for Students** (\$100 credit) và đồng bộ trực tiếp với stack `PACE-BE` (.NET 9).
- **Cấu hình 3 giọng hội đồng đề xuất (SSML):**
  - Giảng viên 1: `vi-VN-NamMinhNeural` (mặc định: `rate="0%"`, `pitch="0%"`).
  - Giảng viên 2: `vi-VN-HoaiMyNeural` (mặc định: `rate="0%"`, `pitch="0%"`).
  - Giảng viên 3: biến thể `vi-VN-NamMinhNeural` (hoặc `vi-VN-HoaiMyNeural`) tinh chỉnh `pitch="-6%"` / `rate="-4%"` để phân biệt rõ sắc thái hội đồng.
- **Triển khai Docker Compose (`compose.pace.yml`):**
  - Mặc định `docker compose -f compose.pace.yml --env-file .env.pace up --build -d` chỉ chạy container `wlk-engine` (`depends_on` đã gỡ, `PACE_TTS_URL` mặc định rỗng).
  - Profile tùy chọn `--profile vieneu` vẫn được giữ lại nếu sau này muốn tự host `vieneu-tts` hoặc proxy OpenAI-compatible TTS qua `/api/v1/tts/stream`.

---

### Chặng 6 — Hậu kiểm thực chiến quán cafe & Nâng cấp Maximum Speaker/ASR Accuracy

#### Nguyên nhân gốc tìm được từ ảnh test thực tế (`00:05–00:07` Red-X)
1. **Lỗi dấu X (`00:05–00:07` SV1 bị gán nhầm sang SV2):** Segmenter gộp câu hỏi `"Hello 12343 bây giờ mình đang ở quán gì?"` (SV1) dính liền với câu sau `"tôi đang ở quán Lam Chieu..."` (SV2) không có khoảng lặng → nhúng chung embedding 1 lần bị câu dài phía sau nuốt mất.
2. **Lỗi `"Chưa rõ · conf 1.00"` (`00:03` `"Hello"`):** Khi `best_sid is None`, `av_fusion.py` fallback về `seg_conf = 1.0` của segmenter thay vì `0.0`.
3. **Điểm cosine thấp (`0.21–0.42`) ở môi trường ồn & giọng thật:** `WeSpeaker ResNet34-LM` thực tế cho cosine tự nhiên chỉ ~`0.49–0.56` (clean) và ~`0.32–0.46` (6–8dB ồn) — khiến EMA cũ (`>= 0.75`) gần như không bao giờ học thích nghi được trong phòng họp/quán cafe.
4. **Mù ranh giới đa cửa sổ ở `PyannoteSegmenter._decode_multi_window`:** So sánh exact-frame `>= 0.5` bỏ sót các chuyển người bị lệch ±1–2 frame giữa các cửa sổ trượt chồng lấp.
5. **Whisper lặp chữ / hallucination khi ồn (`"wow wow wow wow"`):** Thiếu `vad_filter`, `repetition_penalty`, `no_speech_threshold`, `hallucination_silence_threshold`, và `hotwords`.

#### 7 nâng cấp đã triển khai
1. **Multi-Prototype Voiceprint Bank & Room-Adapted Exemplars** (`voiceprint.py`, `session_store.py`, `router.py`, `turn_refiner.py`): giữ tới 12 exemplar enrollment + FIFO 6 exemplar sạch tự thu trong phiên (điều kiện `>= 2.5s`, `!overlap`, `best >= 0.45`, `margin >= 0.18`, `winner == max_audio`).
2. **Multi-Window Change-Point Smoothing** (`segmentation.py`): gom mật độ `change_votes` trong cửa sổ ±100ms + peak-picking cách nhau ≥ `min_segment_s` (khắc phục lỗi lệch ±1–2 frame).
3. **AudioVisualFusion nâng cao** (`av_fusion.py`): mở rộng an toàn slice `< 0.5s` theo ranh giới `[prev_end, next_start]`, cắt im lặng bằng Silero VAD cho đoạn `>= 1.2s` (với WeSpeaker thật), multi-window `3.0s/1.5s` cho đoạn `>= 4.5s`, session-mean debiasing (`shrinkage=0.5`, blend `0.25`), signed fallback khi cosine `<= 0`, sửa triệt để `"Chưa rõ · conf 0.0"`, và calibrated posterior confidence (`T=0.15`).
4. **Leave-One-Out In-Turn Acoustic Anchor Graph & Viterbi Short-Burst Continuity** (`speaker_refiner.py`): tinh chỉnh các đoạn không chắc chắn bằng tâm giọng neo thực tế trong cùng phòng (trừ chính nó, yêu cầu ≥ 2 speaker neo) và nối các mẩu siêu ngắn `< 0.55s` (`"Hello"`) bị đứt đoạn.
5. **ASR-Guided Clause Splitting** (`turn_refiner.py`): tự tách segment không overlap `>= 1.4s` tại dấu `.`, `?`, `!` hoặc khoảng dừng `>= 0.35s` (mỗi vế ≥ `0.55s`) **trước** khi gọi AV Fusion.
6. **Whisper Anti-Hallucination & Hotwords** (`turn_refiner.py`): tự động bật `vad_filter=True`, `vad_parameters={"min_silence_duration_ms": 350}`, `repetition_penalty=1.1`, `no_speech_threshold=0.6`, `hallucination_silence_threshold=1.0`, `hotwords` từ `domain_terms` khi model hỗ trợ.
7. **Khuyến nghị `Wespeaker/wespeaker-voxceleb-resnet293-LM` trên GPU** (`compose.pace.yml`, `.env.pace.example`): giữ `onnx-community/wespeaker-voxceleb-resnet34-LM` cho CPU nhẹ; *(không thêm high-pass 80Hz vì thực nghiệm làm giảm margin trên giọng nam)*.

#### Danh sách commit (Chặng 6)
- `4be5c3f` — `feat(pace): add multi-prototype voiceprint bank and room-adapted exemplars`
- `90e7ccf` — `fix(pace): smooth multi-window pyannote speaker-change votes across overlapping windows`
- `3d941f8` — `feat(pace): add VAD-stripped multi-window scoring, session debiasing, and calibrated confidence in AVFusion`
- `6db3028` — `feat(pace): add leave-one-out in-turn acoustic anchor refinement and Viterbi short-burst continuity`
- `7e15a4d` — `feat(pace): wire ASR-guided clause splitting, anchor refinement, Whisper anti-hallucination, and room exemplars`

#### Kết quả ablation thực tế (LibriSpeech + 6dB pink cafe noise + zero-gap `?` switch + burst 0.35s)
| Model | BEFORE word_acc | AFTER word_acc | Conf `SV1` (câu chính) | Conf `SV1` (`Hello` + câu ngắn) | Conf `SV2` (câu sau) |
|---|---:|---:|---:|---:|---:|
| `wespeaker-voxceleb-resnet34-LM` | 8/11 (72.7%) | **11/11 (100.0%)** | 0.899 | 0.437 | 0.243 |
| `wespeaker-voxceleb-resnet293-LM` | 8/11 (72.7%) | **11/11 (100.0%)** | 0.906 | **0.551** | **0.377** |

---

### Chặng 6b — Demo Hardening (Xử lý Edge Case #3, #4, #5, #6, #7)

- **#3 Multi-Sample Append Enrollment & Iterative Turn-1 Anchor Refinement:**
  - `SessionStore.append_student_enrollment(...)` + cờ `append=true` ở `POST /api/v1/pace/sessions/{id}/enroll` cho phép nhấn **`+ Bổ sung`** thu thêm mẫu giọng (giọng hỏi / vị trí khác) và tự cập nhật lại centroid + `similar_pairs`.
  - `refine_with_in_turn_anchors(..., max_iters=2)` chạy tối đa 2 vòng leave-one-out giúp lượt 1 chưa có `session_exemplars` vẫn chuẩn hơn.
- **#4 Unpunctuated Zero-Gap Word-Boundary Splitting & `/api/v1/pace/status`:**
  - `TurnRefiner._split_unpunctuated_switches(...)` bắt đổi người ngay cả khi 2 SV nói nối tiếp `< 0.35s` không dấu câu bằng cách chấm embedding trái/phải tại các ranh giới từ Whisper.
  - `GET /api/v1/pace/status` hiển thị rõ `segmenter_active` (`pyannote`/`silero`), `segmenter_fallback_reason`, `embedding_model`, `embedder_providers` (`CUDA`/`CPU`), và `embedder_ema_ms` ngay trên badge trạng thái của Voice Studio.
- **#5 Adaptive Pass 1 Hop & `onnxruntime-gpu`:**
  - `WeSpeakerOnnxEmbedder` theo dõi `active_providers` + `ema_embed_ms`.
  - `TurnState._effective_vp_hop_samples()` tự giãn hop live voiceprint (`0.5s → 2.0s`) khi chạy CPU chậm (`ema_embed_ms > 60ms`), đồng thời Pass 1 sử dụng chung `score_student_prototypes` + `enrolled_exemplars`.
  - Kaggle notebook Cell 1 tự cài `onnxruntime-gpu` khi có CUDA và Cell 4 dùng `Wespeaker/wespeaker-voxceleb-resnet293-LM`.
- **#6 Cloudflare Quick Tunnel WS Keepalive & Pass 2 Progress:**
  - Background `heartbeat` mỗi 15s (ngủ trước khi gửi), `ping`/`pong`, `turn_warning` khi lượt nói `>= 120s`, và `finalizing_progress` mỗi 2s khi Pass 2 chạy lâu để UI cập nhật bộ đếm trực tiếp và giữ kết nối tunnel.
  - `live_mic_tester.html` bật `echoCancellation: true, autoGainControl: true` (kèm fallback `{ audio: true }`).
- **#7 Room & Mic Pre-Flight Check (`POST /api/v1/pace/mic-check`) & Overlap/Noise UX:**
  - Nút **`Kiểm tra phòng & mic (3s)`** ngay trong Voice Studio đo `RMS`, `SNR`, `clipping` và đưa khuyến nghị tiếng Việt trước giờ bảo vệ.
  - `live_mic_tester.html` map `overlap_speakers` sang tên thật và hiển thị số đoạn ồn đã lọc (`external_noise_segments`).
