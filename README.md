# Phát hiện hành vi trong văn phòng qua camera

Đề án: phát hiện và cảnh báo 3 hành vi trong phòng làm việc từ camera — **dùng điện thoại**, **rời vị trí**, **tụ tập (từ 3 người trở lên)** — bằng YOLO, huấn luyện trên Google Colab.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nguyenhanvincom-eng/PhatHienHanhVi-DeAn/blob/main/PhatHienHanhVi_Final.ipynb)

## Thử nhanh với video của bạn (khoảng 3–5 phút, không huấn luyện)

Mở [PhatHienHanhVi_TestVideo.ipynb](https://colab.research.google.com/github/nguyenhanvincom-eng/PhatHienHanhVi-DeAn/blob/main/PhatHienHanhVi_TestVideo.ipynb) → **Runtime → Change runtime type → T4 GPU** → **Run all** → chọn video ở ô cuối. Model đã huấn luyện (`model/phathienhanhvi.pt`) được tự tải về.

## Chạy toàn bộ đề án, có huấn luyện (khoảng 1,5–2 giờ, cần GPU)

1. Bấm nút **Open in Colab** ở trên.
2. **Runtime → Change runtime type → T4 GPU → Save**.
3. **Runtime → Run all.** Khi Colab báo *"This notebook was not authored by Google"*, bấm **Run anyway**.

Không cần tài khoản GitHub, token hay API key. Notebook tự tải ảnh từ kho dữ liệu công khai [office-phone-usage-dataset](https://github.com/nguyenhanvincom-eng/office-phone-usage-dataset) rồi huấn luyện. Khi kho đó có sẵn model (`model/phone_v3_best.pt`) thì notebook dùng luôn, không huấn luyện lại.

Kết quả chính cần xem:
- **Bước 7**: Precision, Recall, F1 của model điện thoại so với YOLO gốc.
- **Bước 10**: chọn video → bảng kết quả 3 hành vi, video đã vẽ khung (tự tải `.mp4` về máy).

## Cách hoạt động

| Hành vi | Cách phát hiện |
|---|---|
| Dùng điện thoại | Tầng 1: YOLO11 tìm người (BoT-SORT có nhận dạng ngoại hình để giữ ID) → Tầng 2: cắt từng người, model YOLO11s tự huấn luyện và YOLO11s gốc cùng tìm điện thoại trong ảnh cắt rồi cùng quyết định |
| Rời vị trí | Mỗi bàn là một ID cố định; ai ngồi đủ 3 giây là "chủ ghế"; chủ ghế vắng → `ABSENT`, tính thời gian |
| Tụ tập | Nhóm từ 3 người: đứng quanh bàn một người (cách nhau < 1 lần chiều cao người, ít nhất 2 người không ngồi bàn mình) hoặc quá gần nhau (< 0,7 lần); ngồi làm việc ở bàn cạnh nhau không tính; chủ ghế đang trong nhóm → ghế hiện `GATHERING` |

Cảnh báo khi hành vi kéo dài quá `NGUONG_GIAY` (0 = chỉ phát hiện, 600 = 10 phút).

## Dữ liệu

| Nguồn | Vai trò |
|---|---|
| **FPI-Det** — Gao et al., *FPI-Det: a face–phone Interaction Dataset for phone-use detection and understanding*, arXiv:2509.09111 ([GitHub](https://github.com/KvCgRv/FPI-Det), giấy phép MIT) | 22.879 ảnh camera giám sát, khoảng 8.600 điện thoại gán nhãn |
| **COCO 2017** — [cocodataset.org](https://cocodataset.org) | Người cầm điện thoại đời thường và mẫu dễ nhầm (laptop, sách, cốc...); phần `val2017` chỉ dùng để đánh giá trên ảnh lạ |
| **Ảnh văn phòng** cắt từ video miễn phí [Pexels](https://www.pexels.com) (nguồn từng video: `vp_video/nguon_video.csv` trong kho dữ liệu), **nhãn duyệt tay từng ảnh** | Văn phòng thật, nhiều góc camera; hơn 50% tập train; tập đánh giá `test_vp` |
| **OA18** — Chawky et al., *OA18: A New Office Actions Benchmark*, ICICIS 2019 (Kaggle) | Video văn phòng thật, camera cố định; kho chỉ lưu nhãn đã duyệt, notebook tự tải video; tập đánh giá `test_oa` |
| **Open Images V7** — [storage.googleapis.com/openimages](https://storage.googleapis.com/openimages/web/index.html) | Mẫu dễ nhầm: người cầm sổ, sách, hộp, máy tính bảng...; tập `test_nham` để đếm báo nhầm |

Ảnh văn phòng tạo bằng AI và nhãn gán tự động (Grounding DINO) **không dùng** để huấn luyện: soát tay thấy gần như không có người cầm điện thoại, người bị méo, nhãn sai.

## Tệp trong kho

- `PhatHienHanhVi_Final.ipynb` — **notebook chính để chạy**: 10 bước, mỗi bước có giải thích "Code làm gì và tại sao" và "Insight". Tải dữ liệu có sẵn, không tạo ảnh; huấn luyện nếu kho chưa có model.
- `PhatHienHanhVi_TestVideo.ipynb` — thử nhanh: đưa video vào, nhận kết quả 3 hành vi (tự tải model đã huấn luyện `model/phathienhanhvi.pt` trong kho này).
- `model/phathienhanhvi.pt` — model YOLO11s tìm điện thoại, huấn luyện bằng `PhatHienHanhVi_Final.ipynb` (27/12/2026).
- `PhatHienHanhVi_Colab.ipynb` — notebook tạo dữ liệu (V3, bản cũ): tạo ảnh AI, gán nhãn tự động, huấn luyện rồi đẩy lên kho dữ liệu. Chỉ chủ kho dùng (cần token GitHub); ảnh AI hiện không còn dùng để huấn luyện.
- `hanhvi.py` — logic 3 hành vi, chủ ghế, vẽ màn hình giám sát (dùng chung cho Colab và máy chạy camera).
- `chay_camera.py` — chạy trực tiếp từ webcam/camera IP trên máy cấu hình yếu:
  `python chay_camera.py --model nguoi.onnx --model-phone phone.onnx --source 0 --ban ban.json --nguong 600`
