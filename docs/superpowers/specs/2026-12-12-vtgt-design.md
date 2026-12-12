# Bản Thiết Kế Kỹ Thuật: Hệ Thống VTGT (Visual Triplet-based Graph Transformation) cho Nghiên Cứu & Ứng Dụng Truy Vấn Ảnh

- **Ngày lập:** 2026-12-12
- **Tài liệu gốc:** *LLM-powered scene graph representation learning for image retrieval via visual triplet-based graph transformation* (Jeong et al., *Expert Systems With Applications*, Vol. 286, 2025, 127926).
- **Mục tiêu hệ thống:** Vừa tái hiện chính xác thực nghiệm & ablation studies phục vụ nghiên cứu khoa học (trên VG-COCO hoặc tập con), vừa cung cấp engine đánh chỉ mục & truy vấn ảnh thực tế (Image-to-Image Retrieval) không phụ thuộc caption thủ công lúc suy luận, tích hợp bộ điều phối xoay vòng **3 Groq API keys** tốc độ cao.

---

## 1. Mục Đích & Bối Cảnh (Intent & Why)

Các hệ thống truy vấn ảnh dựa trên CNN (như ResNet) thường chỉ bắt được đặc trưng thị giác bề mặt (màu sắc, độ sáng), còn các phương pháp GNN truyền thống trên Scene Graph lại bỏ qua tính bất đối xứng của quan hệ (`girl -> flies -> kite` khác hẳn `kite -> flies -> girl`), thiếu ngữ cảnh toàn cục và đánh đồng tầm quan trọng của mọi thực thể trong ảnh.

Khung **VTGT** giải quyết 3 điểm yếu này bằng cách:
1. Biến mỗi bộ ba thị giác `t = (s -> r -> o)` thành một **đỉnh (node)** cơ sở của đồ thị mới `SG = (T, R)`.
2. Mã hóa đặc trưng cục bộ theo đúng trình tự `s -> r -> o` bằng **GRU** (`y_local`), kết hợp với ngữ cảnh tri thức toàn cục sinh từ **VLM/LLM qua Chain-of-Thought prompt** được mã hóa bởi LM Encoder (`y_global`), nối thành `y_t = y_local || y_global`.
3. Nối cạnh giữa **top `k%`** cặp triplet có độ tương đồng cosine cao nhất, đưa qua mạng **Multi-Head GAT (hàm kích hoạt ELU)** và **Attention Pooling** để tạo vector biểu diễn duy nhất `z` cho toàn ảnh, tối ưu bằng **Triplet Margin Loss với Extreme Sampling** và truy vấn theo mô hình **2-Stage Re-ranking** (lọc top-100 bằng ResNet-152, xếp hạng lại bằng VTGT).

Vì nhóm tác giả chưa công bố mã nguồn, dự án này xây dựng lại toàn bộ codebase chuẩn hóa từ đầu theo hướng **tách biệt Offline Feature Store và Lightweight Dynamic Graph Engine**, tận dụng **3 Groq API keys** để tăng gấp 3 thông lượng trích xuất ngữ cảnh VLM và đảm bảo chạy mượt trên môi trường Windows.

---

## 2. Mục Tiêu, Phi Mục Tiêu & Ràng Buộc Tránh (Goals, Non-Goals, Anti-Goals)

### Goals (Mục tiêu bắt buộc)
1. **Đúng chuẩn toán học của bài báo:** Bám sát Equations (1)–(17) và Algorithms 1–2 trong bài báo (GRU local encoding, CoT VLM global context, top-`k%` cosine graph transformation, 2-layer Multi-Head GAT với ELU, Attention Pooling, Extreme Triplet Loss `s=20`, 2-Stage ResNet-152 top-100 Re-ranking, đánh giá `nDCG@K` và `mAP@K` tại `K in {5, 10, 20, 30, 40, 50}`).
2. **Hỗ trợ đầy đủ 4 nhóm Ablation cho nghiên cứu (Sec 5.4.3):**
   - Bật/tắt Graph Transformation (`VTGT` vs `VTGT_w/o_trans` — chạy GNN trực tiếp trên object nodes của Scene Graph gốc).
   - Thay đổi bộ mã hóa cục bộ: `gru` (mặc định) | `avg` | `mlp` (Table 4).
   - Bật/tắt nhánh đặc trưng: `full` (`y_local || y_global`) | `local_only` (`VTGT_w/o_global`, cho phép kiểm thử toàn bộ pipeline GNN với chi phí API = 0) | `global_only` (`VTGT_w/o_local`) (Table 5).
   - Thay đổi cơ chế Pooling: `attention` (mặc định) | `max` | `avg` | `bbox` (trọng số cố định tỉ lệ với diện tích bounding box hợp nhất của triplet) (Table 6), cùng siêu tham số `k%` (`5, 10, 20, 40, 60` — Table 7).
3. **Điều phối thông minh 3 Groq API Keys (`GroqKeyPool`):**
   - Nhận danh sách 3 API keys từ biến môi trường (`GROQ_API_KEY_1`, `GROQ_API_KEY_2`, `GROQ_API_KEY_3` hoặc `GROQ_API_KEYS`).
   - Gộp toàn bộ danh sách triplets `T_L` của 1 ảnh vào **1 lần gọi CoT VLM duy nhất** (theo Fig. 4 & Appendix A, tiết kiệm ~25 lần quota so với gọi lẻ từng triplet).
   - Tự động cân bằng tải bất đồng bộ (`asyncio`), đọc header rate-limit của Groq (`x-ratelimit-remaining-requests`, `x-ratelimit-remaining-tokens`, `retry-after`), tự động chuyển key (failover) ngay khi 1 key chạm ngưỡng HTTP `429`, và lưu kết quả tức thời xuống SQLite cache để chạy tiếp (resume) an toàn 100% nếu ngắt giữa chừng.
4. **Chế độ Ứng dụng thực tế (Application Mode):**
   - Đánh chỉ mục (`vtgt index`) bất kỳ thư mục ảnh thực tế nào (không yêu cầu có sẵn caption MS-COCO) và truy vấn ảnh tương tự (`vtgt search --image <path> --top-k 10`) trả về danh sách ảnh xếp hạng kèm giải thích trọng số chú ý `beta_i` của các visual triplets quan trọng nhất.

### Non-Goals (Không nằm trong phạm vi hiện tại)
- Không cài đặt lại từ đầu 6 mô hình baseline so sánh khác trong Table 2 (GCN thuần, GAT thuần không qua framework cấu hình, GMN, IRSGS-GIN/GCN, Hi-SIGIR); riêng **ResNet-152** và **BLIP-2 caption/feature** vẫn có mặt vì là thành phần của pipeline 2-stage retrieval và sampling.
- Không huấn luyện lại trọng số của EGTR, BLIP-2, ResNet-152 hay SentenceBERT (sử dụng frozen pretrained weights đúng như bài báo).
- Chưa xây dựng giao diện Web UI phức tạp ở giai đoạn đầu (cung cấp CLI chuẩn + Python SDK sạch để dễ tích hợp vào web/app sau này).

### Anti-Goals (Những điều tuyệt đối tránh)
- **Không gọi LLM lẻ tẻ cho từng triplet** hoặc gọi LLM trực tiếp bên trong vòng lặp huấn luyện GNN.
- **Không phụ thuộc vào các thư viện C++/CUDA kén phiên bản trên Windows** như `torch-scatter`, `torch-sparse`: vì mỗi ảnh có tối đa `|T| <= 25` triplets (hoặc `|V| <= 36` objects ở bản `w/o_trans`), toàn bộ phép biến đổi đồ thị và Multi-Head GAT được cài đặt bằng **Dense Masked Tensor Operations thuần PyTorch**, vừa khớp tuyệt đối công thức (5)–(12), vừa vector hóa theo batch trên GPU cực nhanh và không bao giờ lỗi build wheel trên Windows.
- **Không để crash hoặc sinh `NaN`** khi gặp ảnh thực tế không phát hiện được triplet nào (`|T| = 0`), chỉ có 1 triplet (`|T| = 1`), bị VLM từ chối do bộ lọc an toàn (như 590 ảnh bài báo nêu ở Sec 5.3), hoặc khi `IDCG = 0` lúc tính `nDCG@K`.

---

## 3. Các Phương Án Kiến Trúc Đã Cân Nhắc (Approaches)

### Phương án A: Pipeline Nguyên Khối End-to-End (Load toàn bộ Backbone trong lúc Train)
- **Cách làm:** Đưa ảnh thô qua EGTR + BLIP-2 + Groq API ngay trong `Dataset` / vòng lặp huấn luyện GNN.
- **Đánh đổi:** Ngốn >24GB VRAM, cực chậm khi chạy 100 epochs, rủi ro đứt gãy khi vướng rate limit API và phải chạy lại từ đầu mỗi khi thử ablation. **Loại.**

### Phương án B: Tiền Xử Lý Tĩnh Toàn Bộ Đồ Thị (Đóng băng cả `y_local` và ma trận kề `R` trước khi Train)
- **Cách làm:** Tính cứng vector triplet và ma trận kề `R` một lần bên ngoài, chỉ huấn luyện mỗi mạng GAT.
- **Đánh đổi:** Sai lệch bản chất bài báo vì mô-đun **GRU** (Eq. 1) chứa tham số học được (`learnable parameters`) cần cập nhật đồng thời cùng GAT dưới hàm mục tiêu Triplet Loss; khi trọng số GRU thay đổi, `y_local` và độ tương đồng cosine `sim(i, j)` giữa các triplets cũng thay đổi theo. **Loại.**

### Phương án C (Được Chọn — Lựa chọn kỹ thuật tối ưu mặc định): Kho Đặc Trưng Offline Đa Tầng + Động Cơ Huấn Luyện Đồ Thị Động Thuần PyTorch (Offline Feature Store + Dynamic Masked-GAT Engine)
- **Cách làm:** Tách hệ thống thành 3 tầng độc lập giao tiếp qua định dạng lưu trữ chuẩn trên ổ cứng:
  1. **Tầng 1 — Offline Extraction & 3-Key Groq Pool:** Chạy tuần tự từng model nặng một (ResNet-152 $\rightarrow$ SentenceBERT $\rightarrow$ SGG/EGTR $\rightarrow$ BLIP-2 $\rightarrow$ 3-Key Groq VLM + LM Encoder) để giải phóng VRAM sau mỗi bước. Lưu ra kho đặc trưng (`FeatureStore`: `.pt` shards / per-image tensors + SQLite cache cho Groq).
  2. **Tầng 2 — Dynamic VTGT Model & Trainer:** Chỉ nạp các tensor đặc trưng nhẹ `(x_s, x_r, x_o, y_global, bboxes)` vào RAM/VRAM. Ở mỗi bước forward, chạy `Projection -> GRU -> Concat -> Dynamic Top-k% Adjacency Mask -> 2-Layer Multi-Head Masked GAT (ELU) -> Attention Pooling -> z`. Huấn luyện 100 epochs chỉ mất vài phút.
  3. **Tầng 3 — Dual-Mode Evaluator & Search Index:** Chạy 2-stage re-ranking cho cả tập test nghiên cứu VG-COCO (`nDCG@K`, `mAP@K`) lẫn kho ảnh ứng dụng thực tế (`SearchIndex`).
- **Lý do chọn:** Tối ưu VRAM cho máy cá nhân/workstation, bảo toàn 100% tính chất toán học của GRU + đồ thị động, tận dụng tối đa 3 API Groq mà không tốn lại quota khi chạy hàng chục kịch bản ablation, và dùng chung một kiến trúc duy nhất cho cả nghiên cứu lẫn ứng dụng.

---

## 4. Thiết Kế Chi Tiết Từng Phân Hệ (Detailed Architecture)

```
[Ảnh đầu vào / VG-COCO]
        │
        ├──► (1) Stage-1 Visual Extractor (ResNet-152) ──────────► resnet_embeds [N, 2048]
        │
        ├──► (2) Scene Graph Generator (Adapter: EGTR / Precomputed / GroqVLM-SGG)
        │         └── Tối đa 36 objects, 25 triplets: (s_idx, r_label, o_idx, bbox_s, bbox_o)
        │
        ├──► (3) Local Feature Extractor (BLIP-2 ITM: Salesforce/blip2-itm-vit-g)
        │         └── Crop bbox_s, bbox_o -> Image Encoder: x_s, x_o [|T|, d_img]
        │         └── Relation text r     -> Text Encoder:  x_r      [|T|, d_txt]
        │
        └──► (4) Global Context Extractor (3-Key Groq VLM Pool + LM Encoder)
                  └── 1 CoT Prompt / ảnh qua meta-llama/llama-4-scout-17b-16e-instruct
                  └── SQLite Cache + Fallback an toàn khi bị filter
                  └── LM Encoder (SentenceBERT / BLIP-2 Text) -> y_global [|T|, d_global]

══════════════════════════════ OFFLINE FEATURE STORE ══════════════════════════════

        ▼ (Train / Inference Forward Pass cho mỗi ảnh)
[x_s, x_r, x_o] ──► Linear Projections (d_local=128) ──► GRU(s -> r -> o) ──► y_local [|T|, 128]
[y_global]      ──► Linear Projection / Norm (d_proj=128) ──────────────────► y_global_p [|T|, 128]
                                                                                   │
                    ┌──────────────────────────────────────────────────────────────┘
                    ▼
          y_t = y_local || y_global_p  [|T|, 256]  (hoặc 128 nếu local_only / global_only)
                    │
                    ▼
     Dynamic Graph Builder: Cosine sim(i, j), giữ top k=20% cặp (i != j) + Self-loops I
                    │
                    ▼
     2-Layer Multi-Head Masked GAT (ELU):
       - Layer 1: d_in -> 128 (K=4 heads x 32-D, concat + ELU)
       - Layer 2: 128  -> 64  (K=4 heads x 16-D, concat + ELU)  ──► h_i [|T|, 64]
                    │
                    ▼
     Attention Pooling: omega_i = b^T h_i -> masked softmax beta_i -> z = sum(beta_i * h_i)
                    │
                    ▼
     L2-Normalized Scene Graph Embedding z [64]
```

### 4.1. Phân hệ Chuẩn Hóa Dữ Liệu & Scene Graph Generation (`vg_coco.py`, `scene_graph.py`)
* **Định dạng Manifest thống nhất (`manifest.jsonl`) [Lựa chọn kỹ thuật của Builder]:**
  - Mọi tập dữ liệu (VG-COCO đầy đủ, tập con nghiên cứu, hay kho ảnh ứng dụng) đều được chuẩn hóa về các dòng JSONL: `{"image_id": str, "image_path": str, "captions": list[str], "split": "train"|"val"|"test"}`.
  - Với dữ liệu gốc Visual Genome (`image_data.json` + thư mục ảnh) và MS-COCO 2014 (`captions_train2014.json`, `captions_val2014.json`), bộ chuyển đổi `prepare_vg_coco` ghép theo `coco_id`, kiểm tra file ảnh tồn tại, và lọc bỏ các caption mơ hồ/thiếu thông tin (Sec 5.1) theo quy tắc tường minh: chỉ giữ các caption có `>= 3` từ chữ cái và `>= 15` ký tự không tính khoảng trắng; loại bỏ ảnh không còn caption hợp lệ nào, sau đó chia ngẫu nhiên cố định seed (`seed = 42`) theo tỉ lệ `7:2:1` (`train` / `val` / `test`).
* **[Theo bài báo - Sec 5.1]:** Giới hạn tối đa `max_objects = 36`, `max_triplets = 25` (chọn top-25 triplets có điểm tin cậy cao nhất).
* **[Lựa chọn kỹ thuật của Builder]:** Vì repo gốc `naver-ai/egtr` ghim các phiên bản `pytorch-lightning`/`transformers` cũ và script Cython trên Linux dễ xung đột với `BLIP-2` trên Windows, hệ thống định nghĩa giao diện `SceneGraphGenerator` trả về `SceneGraphRecord(image_id, objects, triplets)` (trong đó mỗi `triplet` tham chiếu chỉ số `subject_idx, object_idx` thuộc `0..|V|-1`) với 3 backend không cần biên dịch C++:
  1. `PrecomputedSceneGraphBackend`: Đọc trực tiếp file JSON xuất sẵn từ `naver-ai/egtr` hoặc `scene_graphs.json` gốc của Visual Genome (tự động cắt top-36 objects, top-25 relationships).
  2. `EGTRAdapterBackend`: Gọi tiến trình suy luận EGTR độc lập (qua CLI/JSON bridge nếu người dùng cài môi trường `egtr` riêng) hoặc đọc thư mục kết quả xuất từ checkpoint EGTR để tách biệt hoàn toàn xung đột thư viện.
  3. `GroqVLMSceneGraphBackend`: Dùng chính cụm **3 Groq API Keys** (`meta-llama/llama-4-scout-17b-16e-instruct`) sinh trực tiếp danh sách tối đa 36 objects (kèm hộp bao chuẩn hóa `[x1, y1, x2, y2]`) và tối đa 25 triplets `s -> r -> o` từ ảnh thô — giúp chế độ **Ứng dụng thực tế** và chạy thử nghiệm trên Windows hoạt động ngay lập tức mà không cần tải checkpoint SGG ngoài.
* **Xử lý biên `|V| = 0` hoặc `|T| = 0`:** Nếu ảnh không có object nào, tạo 1 object mặc định `"scene"` bao toàn khung ảnh `[0, 0, W, H]`. Nếu `|T| = 0`, tự động tạo 1 triplet dự phòng `(subject_idx=0, relation="contains", object_idx=0)` để đảm bảo mọi ảnh luôn có `1 <= |V| <= 36` và `1 <= |T| <= 25`.

### 4.2. Phân hệ Local Feature Extraction, `FeatureStore` & Encoding
* **[Theo bài báo - Sec 4.1.1 & 5.1]:** Trích xuất `x_s, x_o` từ vùng crop bounding box của subject/object qua BLIP-2 Image Encoder và `x_r` từ nhãn quan hệ qua BLIP-2 Text Encoder; mã hóa chuỗi `(x_s, x_r, x_o)` bằng GRU (Eq. 1).
* **Tối ưu hóa trích xuất theo Object-level Indexing [Lựa chọn kỹ thuật của Builder]:**
  - Thay vì chạy BLIP-2 Image Encoder lặp lại `2 * |T| <= 50` lần cho từng cặp `(s, o)` trùng lặp trong 1 ảnh, hệ thống chỉ crop và mã hóa **mỗi object duy nhất `v in V` đúng 1 lần** (`obj_features: [|V|, d_img]`, với `|V| <= 36`), kèm chỉ số cạnh `triplet_indices: [|T|, 2]` (`s_idx, o_idx`). Khi cần đặc trưng triplet, chỉ việc truy xuất `x_s = obj_features[s_idx]` và `x_o = obj_features[o_idx]`. Cách này giảm 3–4 lần thời gian chạy GPU và dung lượng ổ cứng, đồng thời cung cấp sẵn toàn bộ `obj_features` (kể cả các object cô lập) cho chế độ ablation `VTGT_w/o_trans` (Table 3).
  - Sử dụng checkpoint HuggingFace **`Salesforce/blip2-itm-vit-g`** (`Blip2ForImageTextRetrieval`, `fp16` trên CUDA / `fp32` trên CPU): chứa đầy đủ EVA-CLIP ViT-g + Q-Former cho cả ảnh và văn bản mà không tải khối LLM OPT 2.7B dư thừa. Hỗ trợ đổi sang backbone nhẹ (hoặc `DummyFeatureBackbone` cho unit tests).
  - Cache vector đặc trưng của nhãn quan hệ `x_r` (`rel_features: [|T|, d_txt]`) theo từ điển trong bộ nhớ vì số lượng nhãn predicate lặp lại rất cao.
  - Cấu trúc bản ghi `ImageFeatureBundle` trong `FeatureStore` (`.pt`):
    - `image_id: str`
    - `obj_features: FloatTensor[|V|, d_img]` (`1 <= |V| <= 36`)
    - `obj_bboxes_norm: FloatTensor[|V|, 4]` (chuẩn hóa `[0, 1]` theo `W, H` của ảnh)
    - `triplet_obj_indices: LongTensor[|T|, 2]` (`[s_idx, o_idx]`, `1 <= |T| <= 25`)
    - `rel_features: FloatTensor[|T|, d_txt]`
    - `global_features: Optional[FloatTensor[|T|, d_global]]` (`None` khi chỉ mới trích xuất nhánh local)
  - Trong mạng huấn luyện `TripletLocalEncoder`: dùng 2 lớp chiếu tuyến tính `W_vis: Linear(d_img, 128)` và `W_txt: Linear(d_txt, 128)`, xếp thành tensor `[N_triplets, 3, 128]` theo đúng thứ tự `[s, r, o]` đưa qua `nn.GRU(128, 128, batch_first=True)` và lấy trạng thái ẩn bước cuối `h_3` làm `y_local` (`[N_triplets, 128]`).
  - Hỗ trợ 2 biến thể ablation Table 4: `avg` (`mean([x_s', x_r', x_o'])`) và `mlp` (`Linear(384, 128) -> ELU -> Linear(128, 128)`).

### 4.3. Phân hệ Global Context Extraction với Cụm 3 Groq API Keys (`GroqKeyPool`)
* **[Theo bài báo - Sec 4.1.1, Fig. 4, Appendix A]:** Đưa ảnh `I`, danh sách triplets `T_L`, và prompt Chain-of-Thought `P` vào VLM để sinh mô tả ngữ cảnh 2–3 câu cho từng triplet (màu sắc, chất liệu, hình dáng, hành động), sau đó mã hóa bằng `LM_encoder` (SentenceBERT `sentence-transformers/all-MiniLM-L6-v2` hoặc `all-mpnet-base-v2`, cấu hình được; mặc định `all-mpnet-base-v2` 768-D chiếu về `128-D` qua lớp `Linear` học được để cân bằng quy mô norm với `y_local` 128-D trước khi nối `y_t = y_local || y_global` có chiều `256-D`).
* **Thiết kế chi tiết `GroqKeyPool` cho 3 API của người dùng:**
  - **Model mặc định trên Groq:** `meta-llama/llama-4-scout-17b-16e-instruct` (tùy chọn đổi sang `meta-llama/llama-4-maverick-17b-128e-instruct` trong file config).
  - **Tiền xử lý ảnh trước khi gửi:** Thu phóng ảnh giữ nguyên tỉ lệ sao cho cạnh dài nhất `<= 768px`, nén JPEG quality `85` trước khi mã hóa Base64 (`data:image/jpeg;base64,...`) nhằm giữ dung lượng dưới ngưỡng 4MB của Groq API và tối ưu số lượng vision tokens.
  - **Đánh chỉ số triplet chống trùng nhãn:** Một ảnh thường có nhiều triplets trùng tên (ví dụ 2 người khác nhau cùng có nhãn `"man -> wearing -> shirt"`). Prompt gửi lên Groq sẽ đính kèm chỉ số và vùng tọa độ tương đối chuẩn hóa `[0..100]`:
    `[0] man (box: 12,20,45,88) -> wearing -> shirt (box: 15,30,42,60)`
    và yêu cầu trả về JSON chuẩn `{"contexts": {"0": "...", "1": "..."}}` dựa trên đúng ví dụ CoT `"man has racket"` ở Fig. 4 của bài báo.
  - **Cơ chế xoay vòng & chịu lỗi 3 Keys (`AsyncKeySlot`):**
    - Mỗi key trong 3 keys được quản lý bởi một `KeySlot` theo dõi: `cooldown_until` (monotonic clock), `remaining_requests`, `remaining_tokens`, và `in_flight_count`.
    - Bộ điều phối chọn key đang không bị cooldown có `in_flight_count` thấp nhất (ưu tiên key còn nhiều `remaining_tokens` nhất).
    - Khi gặp lỗi `429 Too Many Requests`: đọc header `Retry-After` để đặt `cooldown_until` riêng cho key đó và **lập tức chuyển request sang 1 trong 2 keys còn lại** mà không làm nghẽn toàn hệ thống. Nếu cả 3 keys đều đang cooldown, `asyncio.sleep` đúng đến thời điểm `min(cooldown_until)` sớm nhất.
    - **Fallback an toàn (xử lý hiện tượng 590 ảnh bị safety filter ở Sec 5.3):** Nếu ảnh bị VLM từ chối nội dung hoặc một chỉ số triplet bị thiếu trong JSON trả về sau tối đa 2 lần thử, hệ thống ghi nhận cờ `is_fallback = True` và dùng câu mô tả mẫu `"In the image, {subject} {relation} {object}."` để mã hóa `y_global`, đảm bảo 100% triplets đều có vector hợp lệ.
  - **SQLite Persistent Cache (`groq_context_cache.sqlite`):** Khóa chính `(image_sha256, prompt_hash, triplets_hash, model_id)`. Ghi xuống đĩa ngay khi từng ảnh hoàn tất (WAL mode), cho phép dừng/chạy lại bất cứ lúc nào mà không tốn lại 1 token nào đã gọi.

### 4.4. Phân hệ Biến Đổi Đồ Thị & Mạng Hierarchical Masked GAT (Sec 4.1.2 & 4.2)
* **Biến đổi đồ thị theo độ tương đồng (Algorithm 1 & Eq. 5):**
  - Cho batch gồm `B` ảnh, đệm (pad) về `T_max` (`<= 25`) với mặt nạ đỉnh hợp lệ `node_mask: [B, T_max]`.
  - Tính ma trận cosine similarity `S: [B, T_max, T_max]` từ `y_t` đã chuẩn hóa L2.
  - Với mỗi ảnh có `n = |T|` đỉnh:
    - Nếu `n <= 1`: ma trận kề `R = diag(node_mask)` (chỉ có self-loop).
    - Nếu `n >= 2`: xét `M = n * (n - 1)` phần tử ngoài đường chéo chính `i != j`. Chọn ngưỡng tương ứng với `m = max(1, round(M * k / 100))` giá trị lớn nhất (mặc định `k = 20`), bật đối xứng `R(i, j) = R(j, i) = 1`, đồng thời **bật đường chéo chính `R(i, i) = 1`** (self-loop chuẩn của GAT để đỉnh cô lập không bị vector 0 hoặc `-inf` trong softmax).
* **Mạng 2-Layer Multi-Head Masked GAT (Algorithm 2, Eq. 6–9 & Sec 5.3):**
  - **[Theo bài báo - Sec 5.3]:** Hidden dimension = `128`, Final visual triplet embedding dimension = `64`, hàm kích hoạt $\sigma = \text{ELU}$.
  - **[Lựa chọn kỹ thuật của Builder]:** Số lượng attention heads mặc định `K = 4` (cấu hình được: `K in {1, 2, 4, 8}`).
    - **GAT Layer 1:** Mỗi head chiếu `d_in -> 32` (`W_1^{(k)} y_i`), tính điểm chú ý $e_{ij}^{(k)} = \text{ELU}(a_1^{(k)T} [W_1^{(k)} y_i \parallel W_1^{(k)} y_j])$, che mặt nạ `-inf` tại các vị trí `R(i, j) == 0`, chuẩn hóa `softmax` theo `j`, tổng hợp và qua `ELU`, nối `4` heads thành `128-D`.
    - **GAT Layer 2:** Tương tự từ `128 -> 64` (`4` heads x `16-D`, nối lại + `ELU`), thu được biểu diễn triplet `h_i` (`[B, T_max, 64]`).
* **Attention Pooling & Chuẩn hóa đầu ra (Eq. 10–12):**
  - Tính $\omega_i = b^T h_i$ (`b` là vector học được `64-D`), che `-inf` tại các vị trí padding `~node_mask`, tính $\beta_i = \text{softmax}(\omega_i)$, tổng hợp $z = \sum_i \beta_i h_i \in \mathbb{R}^{64}$, sau đó chuẩn hóa L2 (`F.normalize(z, p=2, dim=-1)`) để phục vụ tính khoảng cách cosine ổn định.
  - Hỗ trợ đầy đủ các chế độ ablation Table 6: `max`, `avg`, và `bbox` ($\beta_i$ là softmax trên diện tích hộp bao hợp nhất `union_bbox(bbox_s, bbox_o)` đã chuẩn hóa theo diện tích ảnh).
* **Kiến trúc nhánh Ablation `VTGT_w/o_trans` (Table 3) [Lựa chọn kỹ thuật của Builder]:**
  - Khi đặt `use_graph_transform = False`, mô hình bỏ qua toàn bộ bước biến đổi đồ thị visual-triplet ở Mục 4.1 (không dùng `x_r`, GRU, hay `y_global` cấp triplet) và chạy trực tiếp trên Scene Graph gốc `G = (V, E)` đúng theo mô tả ở Mục 5.4.1 & 5.4.3 của bài báo:
    - Đỉnh là `|V|` objects với đặc trưng đầu vào `W_vis(obj_features)` (`[B, V_max, 128]`).
    - Ma trận kề `R_obj: [B, V_max, V_max]` được dựng từ các cạnh `(s_idx, o_idx)` trong `triplet_obj_indices` theo hướng vô hướng đối xứng `R_obj[s, o] = R_obj[o, s] = 1` kèm self-loops `R_obj[v, v] = 1` (hỗ trợ cờ `directed_scene_graph = False` mặc định để các đỉnh lá vẫn trao đổi thông tin hai chiều trong GAT), sau đó đi qua cùng khối `2-Layer Multi-Head Masked GAT (128 -> 128 -> 64, ELU)` và `Pooling` để xuất ra `z` (`64-D`).

### 4.5. Phân hệ Huấn Luyện, Đánh Giá 2-Stage & Tìm Kiếm Ứng Dụng (Sec 4.3 & 5.3)
* **Extreme Sampling & Triplet Loss (Sec 4.3, Eq. 13):**
  - Với mỗi ảnh có nhiều caption (như ~5 captions của MS-COCO), tính vector của từng caption rồi **lấy trung bình cộng và chuẩn hóa L2** để thu được 1 vector đại diện caption duy nhất cho ảnh đó (áp dụng thống nhất cho cả BLIP-2 caption embedding ở bước Extreme Sampling lẫn SentenceBERT caption embedding ở bước Ground-truth đánh giá).
  - Với mỗi ảnh Anchor `A` trong tập Train: chọn ngẫu nhiên Positive `P` từ **top `s = 20`** ảnh Train giống `A` nhất (không tính chính `A`), và chọn ngẫu nhiên Negative `N` từ **bottom `s = 20`** ảnh Train ít giống `A` nhất theo BLIP-2 caption cosine similarity. (Nếu tập dữ liệu thử nghiệm nhỏ có `N_train <= 2*s`, tự động co `s_eff = max(1, (N_train - 1) // 2)`).
  - Khoảng cách cosine: $d(u, v) = 1 - \frac{u \cdot v}{\|u\| \|v\|}$.
  - Hàm mất mát: $\mathcal{L} = \max(d(f(A), f(P)) - d(f(A), f(N)) + \lambda, 0)$, với biên mặc định `lambda = 0.2` `[Lựa chọn kỹ thuật của Builder, cấu hình được]`.
  - Tối ưu hóa (Sec 5.3): **Adam** (`lr = 0.001`, `weight_decay = 0.005`), `max_epochs = 100`, `early_stopping_patience = 10` dựa trên Validation Triplet Loss, `batch_size = 64` `[Lựa chọn kỹ thuật của Builder]`.
* **Đánh giá 2-Stage Re-ranking (Sec 5.3, Eq. 14–17):**
  - **Phạm vi tập truy vấn & tập ứng viên (`gallery_scope`) [Lựa chọn kỹ thuật của Builder]:** Mặc định đánh giá trên tập `test` theo chuẩn độc lập tập (`query = test`, `gallery = test`, loại bỏ chính ảnh truy vấn — chỉ cần trích xuất đặc trưng và gọi Groq API trên các tập thực sự sử dụng); đồng thời hỗ trợ tham số `--gallery-scope all` (`query = test`, `gallery = train + val + test`) trong CLI để mở rộng quy mô thực nghiệm khi cần.
  - **Stage 1:** Dùng vector ResNet-152 lấy **top `M = min(100, |gallery| - 1)`** ảnh ứng viên có cosine similarity cao nhất.
  - **Stage 2:** Tính cosine similarity giữa vector `z` của VTGT trên ảnh truy vấn và `M` ảnh ứng viên này, sắp xếp giảm dần được danh sách xếp hạng lại $r_1, r_2, \dots, r_M$.
  - **Công thức chuẩn hóa Ground-truth & Metrics (khớp tính chất đơn điệu của Table 2):**
    - Độ tương đồng SentenceBERT $s_i = \cos(c_{\text{query}}, c_{r_i})$; nhãn nhị phân $\text{rel}_i^{\text{bin}} = \mathbb{I}[s_i > 0.5]$.
    - **`AP@K` & `mAP@K` (Eq. 16–17):** Mẫu số $m = \sum_{i=1}^{K} \text{rel}_i^{\text{bin}}$ là số lượng ảnh relevant xuất hiện trong top-`K` vị trí đầu (đây là định nghĩa duy nhất khớp toán học với kết quả `mAP@K` giảm dần đơn điệu từ `K=5` (`0.931`) xuống `K=50` (`0.883`) ở Table 2); nếu $m = 0$ thì `AP@K = 0.0`.
    - **`DCG@K`, `IDCG@K` & `nDCG@K` (Eq. 14–15):** `IDCG@K` được tính bằng cách sắp xếp giảm dần điểm relevance của **chính tập `M` (`<= 100`) ứng viên Stage-1** rồi lấy `DCG@K` lý tưởng trên tập re-rank đó (khớp với việc Stage 2 là bài toán re-ranking top-100 và `nDCG@K` tăng dần từ `K=5` (`0.863`) lên `K=50` (`0.902`) ở Table 2); nếu `IDCG@K == 0` thì `nDCG@K = 0.0`. Hệ thống báo cáo `nDCG@K` với $\text{rel}_i^{\text{bin}} \in \{0, 1\}$ làm chỉ số chính và log kèm `nDCG_cont@K` (với $\text{rel}_i = \max(0, s_i)$) để đối chiếu.
* **Chế độ Ứng dụng (`SearchIndex`):**
  - Lưu trữ cặp `(resnet_embeds, vtgt_embeds, image_paths, triplets_metadata)` xuống file chỉ mục `.pt`.
  - Khi người dùng đưa vào 1 ảnh truy vấn mới `I_q`: chạy Stage-1 lọc top-`M` (hoặc toàn bộ kho nếu kho `< 500` ảnh) bằng ResNet-152, trích xuất scene graph + features cho `I_q`, suy luận ra `z_q` và vector trọng số chú ý `beta`, trả về top-`K` ảnh giống nhất kèm top-3 visual triplets có `beta_i` cao nhất giải thích lý do khớp ngữ nghĩa.

---

## 5. Tổng Hợp Các Quyết Định Kỹ Thuật Mặc Định Của Builder (What's Left to Builder & Explicit Defaults)

Các thông số bài báo đã chốt được giữ nguyên tuyệt đối; các chi tiết bài báo không ghi số tường minh được ấn định mặc định hợp lý và mở hoàn toàn trong file cấu hình YAML/`VTGTConfig`:

| Hạng mục | Giá trị trong Bài báo | Quyết định mặc định trong Thiết kế (`VTGTConfig`) |
| :--- | :--- | :--- |
| Giới hạn Scene Graph | `36` objects, `25` links | `max_objects = 36`, `max_triplets = 25` |
| Tỉ lệ nối cạnh `k%` | `k = 20%` | `link_ratio_pct = 20.0` (kèm self-loops `R(i,i)=1`) |
| Kích thước GAT | Hidden `128`, Output `64`, `ELU` | 2-layer GAT (`d_in -> 128 -> 64`), `num_heads = 4`, `ELU` |
| Chiều chiếu `y_local` & `y_global` | Không nêu rõ chiều trước concat | `d_local = 128`, `d_global_proj = 128` $\rightarrow$ `d_in = 256` (`128` khi chạy single-branch ablation) |
| Triplet Loss & Optimizer | `s = 20`, Adam `lr=1e-3`, `wd=5e-3`, `100` epochs, patience `10` | Giữ nguyên; đặt `margin_lambda = 0.2`, `batch_size = 64` |
| VLM sinh Global Context | Gemini 1.0 Pro-Vision + GPT-4o | Cụm **3 Groq API Keys** chạy `meta-llama/llama-4-scout-17b-16e-instruct` + JSON CoT + SQLite cache + Template fallback |
| Local Feature Backbone | BLIP-2 Image & Text Encoder | `Salesforce/blip2-itm-vit-g` (`Blip2ForImageTextRetrieval`) |
| LM Encoder (Eq. 3 & GT Sec 5.3) | SentenceBERT | `sentence-transformers/all-mpnet-base-v2` (hỗ trợ đổi sang `all-MiniLM-L6-v2`) |

---

## 6. Cấu Trúc Thư Mục Dự Kiến Của Dự Án

```text
VTGT/
├── pyproject.toml                  # Cấu hình package, dependencies, entry-point CLI `vtgt`
├── .env.example                    # Mẫu cấu hình GROQ_API_KEY_1..3 và đường dẫn dữ liệu
├── configs/
│   ├── default.yaml                # Cấu hình chuẩn tái hiện full VTGT
│   └── ablations/                  # Các preset cấu hình cho Table 3, 4, 5, 6, 7
├── src/
│   └── vtgt/
│       ├── __init__.py
│       ├── config.py               # Dataclasses / Pydantic cấu hình toàn hệ thống
│       ├── schemas.py              # Cấu trúc dữ liệu: BoundingBox, VisualTriplet, SceneGraphRecord
│       ├── data/
│       │   ├── vg_coco.py          # Bộ đọc & chia tập 7:2:1 cho VG-COCO + tạo synthetic mini-dataset kiểm thử
│       │   ├── feature_store.py    # Đọc/ghi tensor đặc trưng offline an toàn & PyTorch Dataset
│       │   └── sampler.py          # Extreme Triplet Sampler (top-s / bottom-s theo BLIP-2 caption similarity)
│       ├── extractors/
│       │   ├── resnet.py           # Trích xuất vector ResNet-152 cho Stage-1 retrieval
│       │   ├── scene_graph.py      # Giao diện SGG + Precomputed / EGTR / GroqVLM-SGG backends + xử lý |T|=0
│       │   ├── blip2_local.py      # Trích xuất x_s, x_r, x_o bằng BLIP-2 (có dictionary cache cho x_r)
│       │   └── sentence_lm.py      # Mã hóa caption GT và ngữ cảnh C_i bằng SentenceBERT
│       ├── groq_pool/
│       │   ├── key_pool.py         # Điều phối xoay vòng 3 Groq API keys, theo dõi header rate-limit & failover 429
│       │   ├── cache.py            # SQLite WAL persistent cache cho kết quả sinh ngữ cảnh VLM
│       │   ├── prompts.py          # CoT Prompt theo Fig. 4 & Appendix A + trình phân tích JSON/fallback
│       │   └── vlm_client.py       # Pipeline bất đồng bộ thu phóng ảnh, gửi batch theo ảnh & gom kết quả
│       ├── models/
│       │   ├── local_encoder.py    # GRU (mặc định), Average, và MLP encoders cho chuỗi (x_s, x_r, x_o)
│       │   ├── graph_transform.py  # Xây dựng ma trận kề động top-k% cosine similarity + self-loops
│       │   ├── masked_gat.py       # 2-Layer Multi-Head Masked GAT với hàm kích hoạt ELU thuần PyTorch
│       │   ├── pooling.py          # Attention Pooling (mặc định), Max, Avg, và BBox-area Pooling
│       │   └── vtgt_net.py         # Mô hình tổng hợp VTGTModel (hỗ trợ cả chế độ w/o_trans trên object graph)
│       ├── training/
│       │   ├── losses.py           # Cosine Triplet Margin Loss (Eq. 13)
│       │   └── trainer.py          # Vòng lặp train 100 epochs, Adam, early stopping 10 epochs, lưu checkpoint
│       ├── evaluation/
│       │   ├── metrics.py          # DCG@K, IDCG@K, nDCG@K (binary & continuous), AP@K, mAP@K (Eq. 14-17)
│       │   └── reranker.py         # Quy trình đánh giá 2-Stage: ResNet-152 top-100 -> VTGT re-rank
│       ├── application/
│       │   └── search_engine.py    # Đánh chỉ mục thư mục ảnh bất kỳ & truy vấn ảnh thực tế kèm giải thích triplet
│       └── cli.py                  # Giao diện dòng lệnh: prepare, extract, train, evaluate, index, search
└── tests/                          # Bộ kiểm thử đơn vị & tích hợp toàn trình (chạy không cần tải weights nặng hay tốn API thật)
```
