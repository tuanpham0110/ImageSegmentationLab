# Test case và kết quả kiểm thử

## Kiểm thử tự động

Chạy bộ kiểm thử Python và quy tắc mã nguồn trên Python 3.11:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check app.py src scripts tests
```

Lần xác minh gần nhất: **618 test PASS**, Ruff đạt. Tệp kết quả JUnit nếu cần có thể tạo trong `outputs/`; thư mục
này chỉ chứa artifact sinh ra khi chạy và không được commit.

## Ca kiểm thử chính

| ID | Dữ liệu/đầu vào | Kỳ vọng | Kết quả |
|---|---|---|---|
| ALG-01 | Ma trận tính tay `[[0,0,2],[8,10,10]]` | K-means và Otsu trả tâm, SSE, ngưỡng và mask tính được bằng tay | PASS |
| ALG-02 | Ảnh xám đồng nhất | K-means giảm K theo số màu phân biệt; Otsu báo không hợp lệ, không chia giả | PASS |
| ALG-03 | Đối tượng tối trên nền sáng và ngược lại | Chọn đúng cực tính; mask khớp ground truth | PASS |
| ALG-04 | Ảnh RGB nhiều màu và ảnh xám nhiều mức | K-means phân cụm đúng không gian đặc trưng đã chọn | PASS |
| ALG-05 | Ảnh tương phản thấp có nhiễu | Thuật toán chạy ổn định; chất lượng được đánh giá với ground truth | PASS |
| ALG-06 | K không hợp lệ, cụm rỗng, seed lặp lại | Từ chối tham số sai, xử lý cụm rỗng, seed giống nhau cho kết quả tái lập | PASS |
| DATA-01 | PNG/JPEG/BMP, alpha, EXIF và ảnh giới hạn kích thước | Đọc/chuyển đổi có kiểm soát, giữ đúng kích thước và pixel | PASS |
| DATA-02 | CSV hợp lệ, rỗng, sai cột hoặc ô không phải số | Đọc ma trận mức xám hoặc báo lỗi có vị trí | PASS |
| DATA-03 | Ảnh lỗi hoặc sai định dạng | Báo lỗi cho người dùng, không để ứng dụng crash | PASS |
| SYS-01 | Chạy từng thuật toán, đổi ảnh/tham số, so sánh và tải kết quả | Kết quả và tệp xuất thuộc đúng đầu vào, đúng cấu hình hiện tại | PASS |
| SYS-02 | Tải PNG/CSV/JSON/ZIP | Tệp đọc lại được và nội dung nhất quán với kết quả đang hiển thị | PASS |
| RULE-01 | Quét mã nguồn và dependency | Không sử dụng OpenCV hoặc thư viện thay thế K-means/Otsu | PASS |

## Nghiệm thu trên trình duyệt

Chạy Streamlit theo [README](../README.md), sau đó thực thi `node tests/browser_acceptance.cjs` theo hướng dẫn tại
[ACCEPTANCE.md](ACCEPTANCE.md). Bộ nghiệm thu kiểm tra các luồng tải ảnh/CSV, chạy K-means và Otsu, Multi-Otsu,
ground truth, tải xuống, điều hướng và xuất ảnh kích thước gốc. Kết quả nghiệm thu hiện có trong
[stage8_acceptance.json](results/stage8_acceptance.json).

**Kết quả gần nhất:** browser acceptance A–H PASS; công cụ xác minh đã mở lại và kiểm tra 47 tệp PNG, CSV, JSON và ZIP.
Các tệp tải xuống, ảnh chụp và log kiểm thử được sinh trong `outputs/`, không lưu như tài liệu lịch sử trong Git.

## Kiểm tra thủ công còn lại

| ID | Mục đích | Trạng thái |
|---|---|---|
| MAN-01 | Kiểm tra khả năng đọc trên máy chiếu sẽ dùng khi bảo vệ | Chưa kiểm tra trên thiết bị thực tế |
| MAN-02 | Thử hộp thoại lưu của trình duyệt trên tài khoản/máy demo | Chưa kiểm tra trên máy demo |
