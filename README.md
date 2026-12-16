# Phân loại âm thanh động vật bằng Custom CNN V2

Đồ án PBL5 nhận diện 10 nhóm âm thanh động vật từ tệp WAV. Mô hình đạt **58/60 dự đoán đúng (96,67%)** trên tập kiểm thử đi kèm. Mỗi lớp chỉ có 6 mẫu kiểm thử, nên kết quả này chưa đại diện cho mọi điều kiện thu âm.

## Kiểm tra mô hình đã huấn luyện

Tải hoặc clone kho mã, mở terminal tại thư mục chứa `app.py`. Cấu hình đề xuất là Python 3.10 64-bit và môi trường ảo mới. Có thể đánh giá bằng CPU.

**Windows PowerShell**

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe evaluate.py
```

**Linux**

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python evaluate.py
```

Chương trình đọc `animal_sound_model_v2.h5`, `X_test.npy` và `y_test.npy`. Thư mục `charts_v2/` sẽ chứa ma trận nhầm lẫn, biểu đồ chỉ số theo lớp và `test_predictions_v2.csv`. Các hình trong [results](results/) là kết quả tham chiếu.

| Chỉ số trên tập kiểm thử | Giá trị |
|---|---:|
| Accuracy | 96,67% |
| Macro Precision | 97,14% |
| Macro Recall | 96,67% |
| Macro F1 | 96,64% |
| Cross-entropy trung bình, không cộng L2 | 0,2079 |

Hai lỗi quan sát được là một mẫu cow được gán nhãn insects và một mẫu frog được gán nhãn dog.

![Ma trận nhầm lẫn trên 60 mẫu](results/confusion_matrix.webp)

## Chạy ứng dụng Flask

Trên Windows, chạy `.\.venv\Scripts\python.exe app.py`. Trên Linux, chạy `python app.py` sau khi kích hoạt môi trường. Mở [giao diện cục bộ](http://127.0.0.1:5000), chọn tệp WAV và gửi để dự đoán. Giới hạn toàn bộ yêu cầu tải lên là 20 MiB. Dừng máy chủ bằng Ctrl+C.

Có thể dự đoán trực tiếp bằng `python predict.py "sample.wav"` trong môi trường đã kích hoạt. Thay `sample.wav` bằng đường dẫn đến tệp của bạn.

Hệ thống chỉ xét 5 giây đầu và đệm số 0 nếu âm thanh ngắn hơn. Kết quả luôn thuộc một trong 10 lớp. Điểm Softmax cao vẫn có thể đi kèm dự đoán sai.

## Mô hình và dữ liệu

Âm thanh mono 22.050 Hz được chuyển thành Log-Mel-Spectrogram kích thước 128 × 216 × 1. Bốn khối CNN dùng lần lượt 32, 64, 128 và 192 bộ lọc, mỗi khối có hai lớp Conv2D. Mô hình nối kết quả Global Average Pooling và Global Max Pooling trước lớp Dense 128 và Softmax 10 đầu ra. Tổng số tham số là 893.226.

Dữ liệu nguồn từ [ESC-50 của Karol J. Piczak](https://github.com/karolpiczak/ESC-50) theo [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/). Các tệp kiểm thử đi kèm gồm đặc trưng Log-Mel đã biến đổi và nhãn số. Thứ tự nhãn từ 0 đến 9 cũng là tên các thư mục con cần tạo trong `animal_audio/` khi huấn luyện lại.

```text
cat  cow  crow  dog  frog  hen  insects  pig  rooster  sheep
```

| Tập | Bản ghi gốc | Số mẫu sau xử lý |
|---|---:|---:|
| Huấn luyện | 280 | 1.120 |
| Xác thực | 60 | 60 |
| Kiểm thử | 60 | 60 |

Dữ liệu được chia phân tầng theo lớp với seed 42 trước khi tăng cường. Phép chia này khác quy trình đánh giá 5 fold của ESC-50.

## Huấn luyện lại (tùy chọn)

Thực hiện trong **bản sao riêng** vì các lệnh sau ghi đè tập kiểm thử, trọng số và lịch sử. Kho này không kèm WAV gốc. Chuẩn bị 40 tệp WAV cho mỗi thư mục lớp ở trên. Tên và thứ tự tệp có thể ảnh hưởng đến cách chia mẫu.

1. Chạy `python prepare_data.py` để tạo các mảng huấn luyện, xác thực và kiểm thử.
2. Chạy `python train.py` để huấn luyện với Adam, batch size 16, tối đa 70 epoch và SpecAugment trên tập huấn luyện.
3. Chạy `python evaluate.py` để đánh giá trọng số được chọn theo độ chính xác xác thực.

Trong [lịch sử huấn luyện gốc](training_history_v2.csv), cột epoch bắt đầu từ 0. Mô hình đạt độ chính xác xác thực tốt nhất 93,33% lần đầu ở epoch thứ 30 và dừng sau 42 epoch. Kết quả huấn luyện lại có thể thay đổi theo môi trường.

![Độ chính xác theo epoch](results/03_accuracy_by_epoch.webp)
![Hàm mất mát theo epoch](results/04_loss_by_epoch.webp)
