# oct-weight-averaging

Mã thực nghiệm của đề tài **Chẩn đoán bệnh võng mạc từ ảnh OCT** (học phần Phương pháp nghiên cứu khoa học).

Câu hỏi đề tài: một mô hình duy nhất tạo bằng cách gộp trọng số có giữ được độ chính xác của tổ hợp 4 mạng ResNet50 không, trong khi chi phí suy luận chỉ còn khoảng 1/4.

Repo này chỉ chứa mã nguồn. Dữ liệu ảnh, trọng số đã huấn luyện, kết quả, biểu đồ và báo cáo không có ở đây.

## Các mô hình

| Mô hình | Cách tạo |
|---|---|
| M1 | Một ResNet50 đơn; số liệu là trung bình của 4 lần huấn luyện với 4 hạt giống (11, 22, 33, 44) |
| M2 | Tổ hợp 4 ResNet50 trên (trung bình xác suất), theo cách làm của Li và cs. (2019) |
| M3a | Gộp đều trọng số của 4 thành viên M2 (uniform soup) |
| M3b | Gộp tham lam theo tập kiểm định (greedy soup) |
| M4 | Trung bình trọng số dọc đường huấn luyện (SWA), thêm 4 epoch ở tốc độ học 5e-5 |
| M5 | Chưng cất tổ hợp M2 sang một EfficientNet-B0 |

Ba bộ dữ liệu: Kermany 2018 (chia 6 khối theo LACNN), NEH-UT và OCTDL (dùng làm dữ liệu ngoài). Cấu hình huấn luyện nằm trong [`code/octsoup/config.py`](code/octsoup/config.py).

## Cấu trúc thư mục

```
code/
  octsoup/   thư viện: tiền xử lý, huấn luyện, gộp trọng số, chưng cất, đánh giá, thống kê
  tools/     tạo notebook Kaggle, đẩy và theo dõi job, vẽ biểu đồ
  app/       ứng dụng Gradio chạy trên máy (xem code/app/README.md)
  tests/     kiểm thử pytest
```

## Chạy thực nghiệm trên Kaggle

Toàn bộ quá trình huấn luyện và đánh giá chạy trên Kaggle (GPU T4 x2). Máy cá nhân chỉ dùng để tạo notebook, đẩy job lên và tải kết quả về.

1. Cài Kaggle CLI và đăng nhập. Khai báo tên tài khoản Kaggle bằng `--user <tên>`, hoặc ghi vào tệp `code/tools/settings.json` (tệp này đã nằm trong `.gitignore`):
   ```json
   {"user": "<tên tài khoản Kaggle>"}
   ```
2. Đẩy các job theo thứ tự: tiền xử lý → 6 khối huấn luyện → đánh giá.
   ```
   python code/tools/kaggle_runner.py push prepare --run-id lan01
   python code/tools/kaggle_runner.py push khoi1 khoi2 khoi3 khoi4 khoi5 khoi6 --run-id lan01 --xep-hang
   python code/tools/kaggle_runner.py watch --run-id lan01
   python code/tools/kaggle_runner.py push evaluate --run-id lan01
   ```
   Lệnh `watch` tự đẩy các job đang xếp hàng (tối đa 2 job chạy cùng lúc) và tải kết quả về `runs/`. Khi chỉ muốn xem notebook trước khi đẩy, dùng `python code/tools/build_notebooks.py all --run-id lan01`; notebook được ghi vào `build/`.
3. Tập test chỉ được mở một lần, ở job `evaluate`, sau khi đã chốt cấu hình dựa trên tập kiểm định.
4. Vẽ biểu đồ từ kết quả đã tải về:
   ```
   python code/tools/make_figures.py
   ```

Các thư mục `runs/`, `build/` và `so-sanh/` được tạo khi chạy và không được đưa lên git.

## Kiểm thử

```
python -m pytest code/tests -q
```

Môi trường đã dùng: Python 3.11, torch 2.0.1, torchvision 0.15.2, numpy 1.26.4. Ứng dụng cần thêm các gói trong `code/app/requirements.txt`. Các bài kiểm thử cần mô hình đã đóng gói sẽ được bỏ qua khi chưa có mô hình.

## Dữ liệu

Không có ảnh nào trong repo. Các notebook Kaggle đọc thẳng từ những bộ dữ liệu công khai sau; khi dùng, cần tuân theo giấy phép của từng bộ:

- Kermany 2018: `paultimothymooney/kermany2018`
- NEH-UT: `orvile/neh-ut-oct-dataset`
- OCTDL: `orvile/octdl-optical-coherence-tomography-dataset`
