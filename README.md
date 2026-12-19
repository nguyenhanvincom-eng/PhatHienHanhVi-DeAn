# Phát hiện hành vi trong văn phòng qua camera

Đề án: phát hiện và cảnh báo 3 hành vi trong phòng làm việc từ camera — **dùng điện thoại**, **rời vị trí**, **tụ tập (từ 3 người trở lên)** — bằng YOLO, huấn luyện trên Google Colab.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nguyenhanvincom-eng/PhatHienHanhVi-DeAn/blob/main/PhatHienHanhVi_Final.ipynb)

## Chạy thử (khoảng 15–20 phút)

1. Bấm nút **Open in Colab** ở trên.
2. **Runtime → Change runtime type → T4 GPU → Save**.
3. **Runtime → Run all.** Khi Colab báo *"This notebook was not authored by Google"*, bấm **Run anyway**.

Không cần tài khoản GitHub, token hay API key. Notebook tự tải ảnh, nhãn và **model đã huấn luyện** từ kho dữ liệu công khai [office-phone-usage-dataset](https://github.com/nguyenhanvincom-eng/office-phone-usage-dataset), **không huấn luyện lại**. Muốn huấn luyện lại từ đầu, đặt `DUNG_MODEL_TREN_KHO = False` ở Bước 6 (thêm khoảng 1–1,5 giờ GPU).

Kết quả chính cần xem:
- **Bước 7**: Precision, Recall, F1 của model điện thoại so với YOLO gốc.
- **Bước 10**: chọn video → bảng kết quả 3 hành vi, video đã vẽ khung (tự tải `.mp4` về máy).

Chỉ muốn thử video: mở [PhatHienHanhVi_TestVideo.ipynb](https://colab.research.google.com/github/nguyenhanvincom-eng/PhatHienHanhVi-DeAn/blob/main/PhatHienHanhVi_TestVideo.ipynb), không tải dữ liệu, không huấn luyện.

## Cách hoạt động

| Hành vi | Cách phát hiện |
|---|---|
| Dùng điện thoại | Tầng 1: YOLO11 tìm người (BoT-SORT có nhận dạng ngoại hình để giữ ID) → Tầng 2: cắt từng người, model YOLO11s đã huấn luyện tìm điện thoại trong ảnh cắt |
| Rời vị trí | Mỗi bàn là một ID cố định; ai ngồi đủ 3 giây là "chủ ghế"; chủ ghế vắng → `ABSENT`, tính thời gian |
| Tụ tập | Nhóm từ 3 người: đứng quanh bàn một người (cách nhau < 1 lần chiều cao người, ít nhất 2 người không ngồi bàn mình) hoặc quá gần nhau (< 0,7 lần); ngồi làm việc ở bàn cạnh nhau không tính; chủ ghế đang trong nhóm → ghế hiện `GATHERING` |

Cảnh báo khi hành vi kéo dài quá `NGUONG_GIAY` (0 = chỉ phát hiện, 600 = 10 phút).

## Dữ liệu

| Nguồn | Vai trò |
|---|---|
| **FPI-Det** — Gao et al., *FPI-Det: a face–phone Interaction Dataset for phone-use detection and understanding*, arXiv:2509.09111 ([GitHub](https://github.com/KvCgRv/FPI-Det), giấy phép MIT) | 22.879 ảnh camera giám sát, khoảng 8.600 điện thoại gán nhãn |
| **Ảnh văn phòng tạo bằng AI** (LCM Dreamshaper v7), gán nhãn tự động bằng **Grounding DINO** | Phủ đều 8 góc camera × 5 tình huống (dùng điện thoại, vật dễ nhầm, làm việc, tụ tập, ghế trống) |

## Tệp trong kho

- `PhatHienHanhVi_Final.ipynb` — **notebook chính để chạy**: 10 bước, mỗi bước có giải thích "Code làm gì và tại sao" và "Insight". Tải dữ liệu và model có sẵn từ kho dữ liệu, không tạo ảnh.
- `PhatHienHanhVi_TestVideo.ipynb` — thử nhanh: đưa video vào, nhận kết quả 3 hành vi (dùng model đã huấn luyện trên kho dữ liệu).
- `PhatHienHanhVi_Colab.ipynb` — notebook tạo dữ liệu (V3): tạo ảnh AI, gán nhãn tự động, huấn luyện rồi đẩy lên kho dữ liệu. Chỉ chủ kho dùng (cần token GitHub).
- `hanhvi.py` — logic 3 hành vi, chủ ghế, vẽ màn hình giám sát (dùng chung cho Colab và máy chạy camera).
- `chay_camera.py` — chạy trực tiếp từ webcam/camera IP trên máy cấu hình yếu:
  `python chay_camera.py --model nguoi.onnx --model-phone phone.onnx --source 0 --ban ban.json --nguong 600`
