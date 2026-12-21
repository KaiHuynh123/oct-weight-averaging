# Ứng dụng hỗ trợ chẩn đoán bệnh võng mạc từ ảnh OCT

Chọn một ảnh OCT (JPEG hoặc PNG) → bấm **Phân tích** → xem nhãn dự đoán, xác suất bốn lớp (CNV, DME, DRUSEN, NORMAL),
vùng ảnh hưởng (Grad-CAM), cảnh báo khi mô hình không chắc chắn, rồi xuất phiếu kết quả PDF hoặc CSV.
Mô hình là M3a (ResNet50, gộp đều 4 trọng số). **Kết quả chỉ mang tính hỗ trợ, không thay thế chẩn đoán của bác sĩ.**

## Mở ứng dụng
Bấm đúp `Mo-ung-dung.bat`. Trình duyệt tự mở tại `http://127.0.0.1:7860/`. Đóng cửa sổ đen để tắt ứng dụng.
Ứng dụng chỉ nghe trên máy này, không gửi ảnh hay dữ liệu đi đâu, không lưu ảnh (tệp tạm bị xóa khi tắt).
Máy chỉ cần CPU, mỗi ảnh xử lý khoảng 0,1 giây.

## Cài đặt (một lần)
```
python -m venv --system-site-packages D:\venvs\oct-app
set TMP=D:\tmp & set TEMP=D:\tmp
D:\venvs\oct-app\Scripts\python -m pip install --no-cache-dir -r requirements.txt
D:\venvs\oct-app\Scripts\python -m pip install -U aiofiles
D:\venvs\oct-app\Scripts\python package_model.py
```
Môi trường dùng lại torch 2.0.1, torchvision 0.15.2, numpy 1.26.4 của Python hệ thống. `package_model.py` chọn bản M3a có
macro-F1 kiểm định cao nhất (khối 1), tính nhiệt độ T và ngưỡng τ trên tập kiểm định, ghi `mo-hinh/cau-hinh.json`.

## Thư mục
- `core.py` kiểm tra ảnh, tiền xử lý, suy luận, hiệu chuẩn, Grad-CAM (không dùng gradio)
- `report.py` phiếu PDF và CSV; `app.py` giao diện; `make_gradcam_figure.py` vẽ hình Grad-CAM cho báo cáo
- `anh-mau/` ảnh mẫu hiện trong giao diện; `anh-kiem-tra/` ảnh và logit đối chiếu; `anh-chup/` ảnh chụp màn hình
  (ba thư mục này và `mo-hinh/` không có trong repo; `package_model.py` tạo `mo-hinh/` từ trọng số đã huấn luyện)
- Kiểm thử: `D:\venvs\oct-app\Scripts\python -m pytest code\tests\test_app.py`

## Giới hạn
Chỉ ảnh B-scan vùng hoàng điểm, bốn lớp; yếu hơn với DRUSEN và ảnh từ máy khác loại máy huấn luyện. Chi tiết trong mục “Về mô hình”.
