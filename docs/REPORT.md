**HỌC VIỆN CÔNG NGHỆ BƯU CHÍNH VIỄN THÔNG**  
**KHOA CÔNG NGHỆ THÔNG TIN I**  
**BỘ MÔN XỬ LÝ ẢNH**

# BÁO CÁO BÀI TẬP LỚN

**Đề tài: Hệ thống phân đoạn ảnh bằng K-means và Thresholding (Otsu)**

**Sinh viên thực hiện:**

| | |
|---|---|
| Họ và tên | Phạm Đức Tuấn |
| Mã sinh viên | B23DCCN892 |
| Lớp | D23CQCN10-B |

**Giảng viên hướng dẫn:** TS. Nguyễn Xuân Đức

*Hà Nội – 2026*

---

## Lời nói đầu

Xử lý ảnh là một lĩnh vực nền tảng của khoa học máy tính, có mặt trong nhiều ứng dụng như y tế, giám sát, nhận dạng và thị giác máy. Trong một hệ thống xử lý ảnh, phân đoạn — tách đối tượng khỏi nền — là bước quyết định chất lượng của các khâu trích chọn đặc trưng và nhận dạng phía sau. Hai hướng tiếp cận kinh điển, dễ hiểu nhưng vẫn được sử dụng rộng rãi, là phân ngưỡng tự động dựa trên histogram, tiêu biểu là phương pháp Otsu, và phân cụm điểm ảnh, tiêu biểu là thuật toán K-means.

Với Đề tài 3 của học phần Xử lý ảnh (INT13146), em đã tự cài đặt hai thuật toán trên bằng Python và NumPy, không sử dụng OpenCV hay các hàm phân đoạn có sẵn của thư viện, đồng thời xây dựng ứng dụng Image Segmentation Studio trên nền Streamlit. Ứng dụng cho phép tải ảnh hoặc ma trận CSV, chạy K-means và Otsu (kèm mở rộng Multi-Otsu 3 lớp), tách nền, so sánh hai phương pháp trên cùng một đầu vào và đánh giá định lượng bằng IoU, Dice khi có ảnh tham chiếu. Tính đúng đắn của hệ thống được kiểm chứng bằng bộ kiểm thử tự động và các thực nghiệm trên cả ảnh tổng hợp lẫn ảnh chụp thật.

Nội dung báo cáo gồm sáu chương:

- **Chương 1** giới thiệu đề tài, mục tiêu, phạm vi và các kết quả chính.
- **Chương 2** trình bày cơ sở lý thuyết: biểu diễn ảnh số, bài toán phân đoạn, thuật toán K-means, phương pháp Otsu, tiền xử lý, hậu xử lý và các độ đo đánh giá.
- **Chương 3** phân tích yêu cầu và thiết kế hệ thống: kiến trúc, luồng dữ liệu và các lựa chọn cài đặt.
- **Chương 4** mô tả quá trình cài đặt, các module chính và giao diện thực tế của ứng dụng.
- **Chương 5** trình bày thực nghiệm, kiểm thử và đánh giá, so sánh K-means với Otsu về chất lượng và hiệu năng.
- **Chương 6** tổng kết kết quả đạt được, nêu hạn chế và hướng phát triển.

Em xin chân thành cảm ơn TS. Nguyễn Xuân Đức đã tận tình giảng dạy và hướng dẫn em trong suốt quá trình học tập và thực hiện bài tập lớn. Do thời gian và kiến thức còn hạn chế, báo cáo khó tránh khỏi những thiếu sót; em rất mong nhận được nhận xét và góp ý của thầy để hoàn thiện hơn. Em xin chân thành cảm ơn!

<p align="right"><i>Hà Nội, năm 2026</i><br><b>Sinh viên thực hiện</b><br><br><b>Phạm Đức Tuấn</b></p>

---

## Mục lục

- [Lời nói đầu](#lời-nói-đầu)
1. [Chương 1. Giới thiệu đề tài](#chương-1-giới-thiệu-đề-tài)
2. [Chương 2. Cơ sở lý thuyết](#chương-2-cơ-sở-lý-thuyết)
3. [Chương 3. Phân tích và thiết kế hệ thống](#chương-3-phân-tích-và-thiết-kế-hệ-thống)
4. [Chương 4. Cài đặt và triển khai ứng dụng](#chương-4-cài-đặt-và-triển-khai-ứng-dụng)
5. [Chương 5. Thực nghiệm, kiểm thử và đánh giá](#chương-5-thực-nghiệm-kiểm-thử-và-đánh-giá)
6. [Chương 6. Kết luận và hướng phát triển](#chương-6-kết-luận-và-hướng-phát-triển)
7. [Tài liệu tham khảo](#tài-liệu-tham-khảo)
8. [Phụ lục](#phụ-lục)

**Bảng ký hiệu dùng xuyên suốt báo cáo**

| Ký hiệu | Ý nghĩa |
|---|---|
| $I(x, y)$ | Mức xám tại điểm ảnh $(x, y)$, $I \in \{0, \dots, L-1\}$, $L = 256$ |
| $N = H \times W$ | Số điểm ảnh; $H$, $W$ là chiều cao, chiều rộng |
| $h(i)$, $p_i = h(i)/N$ | Histogram và xác suất của mức xám $i$ |
| $\mathbf{x}_n \in \mathbb{R}^D$ | Vector đặc trưng của pixel thứ $n$ ($D = 1$: xám; $D = 3$: RGB hoặc $L^*a^*b^*$) |
| $\mathbf{v}_u$, $w_u$ | Giá trị pixel phân biệt thứ $u$ và số pixel mang giá trị đó, $u = 1..U$ |
| $K$, $C_k$, $\mathbf{z}_k$ | Số cụm, cụm thứ $k$, tâm cụm thứ $k$ |
| $T$ | Số vòng lặp Lloyd thực tế |
| $\omega_k$, $\mu_k$, $\mu_T$ | Trọng số, trung bình lớp $k$ và trung bình toàn ảnh (Otsu) |
| $\sigma_B^2$, $\sigma_W^2$, $\sigma_T^2$ | Phương sai giữa lớp, trong lớp, toàn phần |
| $\eta = \sigma_B^2(t^*)/\sigma_T^2$ | Độ tách (separability) của ngưỡng Otsu, $\eta \in [0, 1]$ |
| TP, FP, FN, TN | Số pixel đúng/sai so với mask tham chiếu (ground truth, GT) |

---

## Chương 1. Giới thiệu đề tài

### 1.1 Lý do chọn đề tài

Phân đoạn ảnh là bước chia ảnh thành các vùng có ý nghĩa, điển hình là tách **đối tượng** khỏi **nền**. Giáo trình
Xử lý ảnh của Học viện nhận định đây là bước “quan trọng nhất nhưng cũng khó khăn nhất” trong một hệ thống xử lý ảnh,
vì kết quả của nó quyết định chất lượng các bước trích chọn đặc trưng và nhận dạng phía sau (Chương 5, trang 64).

Hai hướng tiếp cận cơ bản, dễ giải thích và vẫn được dùng rộng rãi là:

- **Phân ngưỡng (thresholding)** — tiêu biểu là phương pháp Otsu: chọn ngưỡng tự động từ histogram mức xám.
- **Phân cụm (clustering)** — tiêu biểu là K-means: gom các pixel có đặc trưng (độ sáng, màu) gần nhau.

Hai phương pháp đại diện cho hai triết lý khác nhau: Otsu là bài toán tối ưu **toàn cục, một chiều** trên histogram,
còn K-means là bài toán tối ưu **cục bộ, nhiều chiều** trên không gian đặc trưng. Cài đặt và đặt chúng cạnh nhau trên
cùng dữ liệu cho phép thấy rõ ưu, nhược điểm của từng cách, đúng yêu cầu của Đề tài 3.

### 1.2 Mục tiêu

1. **Tự cài đặt** K-means và Otsu (kèm mở rộng Multi-Otsu 3 lớp) bằng Python/NumPy, **không dùng OpenCV**, không gọi
   hàm thuật toán có sẵn như `sklearn.cluster.KMeans`, `skimage.filters.threshold_otsu` hay SciPy. Ràng buộc này được
   kiểm tra tự động (mục 5.2, 5.3).
2. Xây dựng ứng dụng cho phép **tải ảnh/CSV, xem kết quả trực quan và lưu kết quả** (yêu cầu nghiệm thu của học phần).
3. Tách nền – đối tượng bằng cả hai phương pháp và **so sánh trên cùng một đầu vào**, có tính IoU/Dice khi có GT.
4. Tự xây dựng bộ test case, kiểm thử tự động, đánh giá định lượng trên ảnh tổng hợp và ảnh chụp thật.

### 1.3 Phạm vi

| Hạng mục | Phạm vi trong sản phẩm |
|---|---|
| Đầu vào ảnh | PNG, JPG/JPEG, BMP; ảnh xám, RGB, có kênh alpha, có thẻ EXIF hướng chụp, PNG 16 bit; tối đa 30 MiB/tệp và 40 triệu pixel |
| Đầu vào ma trận | CSV mức xám 0..255, UTF-8 (có/không BOM), tối đa $2048^2 = 4\,194\,304$ ô |
| K-means | Thuật toán Lloyd có trọng số; khởi tạo K-means++ hoặc ngẫu nhiên; đặc trưng mức xám, RGB hoặc CIE $L^*a^*b^*$; giao diện cho $K = 1..16$ |
| Otsu | Otsu toàn cục 2 lớp (tự động hoặc ngưỡng thủ công để đối chiếu) và Multi-Otsu 3 lớp $(t_1, t_2)$ |
| Tiền / hậu xử lý | Chuyển xám (trung bình hoặc BT.601), thu nhỏ theo cạnh dài, lọc trung vị $k \times k$; co, giãn, mở, đóng trên mask |
| Đánh giá | IoU, Dice, độ chính xác pixel; số TP/FP/FN/TN; trimap Oxford bỏ qua vùng biên không chắc chắn |
| Ngoài phạm vi | Phân đoạn ngữ nghĩa, học có giám sát, Otsu cục bộ theo khối, xử lý video |

### 1.4 Kết quả đạt được (tóm tắt)

- Ứng dụng Streamlit **7 trang**, chạy cục bộ, dùng được khi không có Internet sau khi cài thư viện.
- **11 ảnh/ma trận mẫu** tổng hợp có sẵn trong `data/`, 8 mẫu có mask tham chiếu.
- **653 test tự động PASS** (pytest, chạy lại ngày 04/12/2026 trên mã hiện tại), Ruff đạt; nghiệm thu trình duyệt
  A–H PASS (21/11/2026).
- Thực nghiệm trên 12 ca tổng hợp và 24 ảnh chụp thật Oxford VGG iSeg; khảo sát ảnh hưởng của $K$, seed, lọc trung vị,
  hình thái học; đo thời gian và bộ nhớ tới ảnh 3840×2160.
- Tài liệu đi kèm: [slide](SLIDES.pptx), [kịch bản demo](DEMO_SCRIPT.md), [câu hỏi phản biện](QUESTIONS_AND_ANSWERS.md),
  [chi tiết thuật toán](ALGORITHMS.md).

---

## Chương 2. Cơ sở lý thuyết

### 2.1 Biểu diễn ảnh số

Ảnh số là ma trận hai chiều các điểm ảnh $I(n, p)$ (giáo trình mục 2.6). Có ba loại chính (mục 2.6.1):

- **Ảnh nhị phân:** mỗi pixel nhận 2 giá trị (0/1 hoặc 0/255). Mask đối tượng trong hệ thống là ảnh nhị phân 0/255.
- **Ảnh xám:** mỗi pixel là một số nguyên 8 bit, $I \in \{0, \dots, 255\}$.
- **Ảnh màu RGB:** mỗi pixel là bộ ba $(R, G, B)$, mỗi kênh 8 bit, tổng cộng $2^{24}$ màu.

**Histogram** $h(g)$ là số pixel có mức xám $g$ (mục 3.1.1); chuẩn hóa $p_g = h(g)/N$ cho phân bố xác suất mức xám.

**Chuyển ảnh màu sang xám.** Hệ thống hỗ trợ hai công thức (`src/processing/preprocessing.py`, hàm `to_grayscale`):

$$Y_{\text{avg}} = \operatorname{rint}\!\left(\frac{R + G + B}{3}\right) \quad \text{(giáo trình mục 4.2.1)}$$

$$Y_{601} = \operatorname{rint}\!\left(\frac{299R + 587G + 114B}{1000}\right) \quad \text{(độ chói ITU-R BT.601, mặc định)}$$

Công thức BT.601 được tính bằng tổng nguyên trước khi chia để các giá trị dạng $n + 0{,}5$ được biểu diễn chính xác.
Trọng số lớn của kênh G phản ánh độ nhạy sáng cao nhất của mắt người với màu lục. Hệ quả quan trọng: **hai màu khác nhau
có thể cho cùng mức xám** — khi đó mọi phương pháp chỉ dùng ảnh xám (Otsu) không thể phân biệt chúng (mục 5.5.4).

**Không gian màu CIE $L^*a^*b^*$** (`src/utils/color_space.py`). Khoảng cách Euclid trong RGB không tương ứng với
khác biệt màu mà mắt cảm nhận. Không gian Lab (CIE 1976, điểm trắng D65) được xây dựng để khoảng cách Euclid
xấp xỉ độ lệch màu cảm nhận $\Delta E^*_{ab}$. Các bước:

1. Tuyến tính hóa gamma sRGB, với $c \in [0, 1]$:
   $c_{\text{lin}} = c/12{,}92$ nếu $c \le 0{,}04045$, ngược lại $c_{\text{lin}} = \left(\frac{c + 0{,}055}{1{,}055}\right)^{2{,}4}$.
2. Đổi sang $XYZ$ bằng ma trận sRGB/D65, chuẩn hóa theo điểm trắng $(X_n, Y_n, Z_n) = (0{,}95047;\ 1;\ 1{,}08883)$.
3. Tính
$$L^* = 116 f\!\left(\tfrac{Y}{Y_n}\right) - 16,$$
$$a^* = 500\left[f\!\left(\tfrac{X}{X_n}\right) - f\!\left(\tfrac{Y}{Y_n}\right)\right],\qquad b^* = 200\left[f\!\left(\tfrac{Y}{Y_n}\right) - f\!\left(\tfrac{Z}{Z_n}\right)\right]$$
   với $f(t) = t^{1/3}$ nếu $t > (6/29)^3$, ngược lại $f(t) = \dfrac{t}{3(6/29)^2} + \dfrac{4}{29}$.

### 2.2 Bài toán phân đoạn ảnh

Phân đoạn chia miền ảnh $X$ thành các vùng $R_1, \dots, R_M$ thỏa (công thức 5.1–5.4 của giáo trình):

$$\bigcup_{i=1}^{M} R_i = X,\qquad R_i \cap R_j = \varnothing\ (i \ne j),\qquad P(R_i) = \text{TRUE},$$
$$P(R_i \cup R_j) = \text{FALSE}\ \text{với } R_i, R_j \text{ kề nhau},$$

trong đó $P$ là vị từ đồng nhất. Giáo trình phân ba nhóm kỹ thuật: cục bộ, toàn thể (dựa trên histogram) và tách/hợp
vùng (trang 65); các hướng gồm phân vùng theo ngưỡng biên độ (5.2), theo miền đồng nhất (5.3), theo đường biên (5.4)
và theo kết cấu (5.5). Đề tài thuộc hai nhóm:

| Nhóm | Nguyên lý | Đại diện trong đề tài |
|---|---|---|
| Dựa trên ngưỡng | $B(x,y) = 255$ nếu $I(x,y) > t$, ngược lại $0$ (mục 3.1.3); $t$ chọn từ histogram (mục 5.2) | Otsu 2 lớp, Multi-Otsu 3 lớp |
| Dựa trên phân cụm | Mỗi pixel là một vector đặc trưng; gom các vector gần nhau thành cụm (nhận dạng không giám sát, mục 6.1, 6.2.4) | K-means |

Cả hai nhóm đều **chỉ dùng giá trị của từng pixel**, không dùng quan hệ lân cận. Hệ quả là chúng nhạy với nhiễu điểm,
và cần thêm tiền xử lý (lọc trung vị) hoặc hậu xử lý (hình thái học) để đưa thông tin không gian vào (mục 2.6).

### 2.3 Thuật toán K-means

#### 2.3.1 Hàm mục tiêu

Cho $N$ vector $\mathbf{x}_1, \dots, \mathbf{x}_N \in \mathbb{R}^D$ và số cụm $K$, K-means tìm phân hoạch $\{C_k\}$ và tâm
$\{\mathbf{z}_k\}$ cực tiểu tổng bình phương sai số (SSE, còn gọi là *inertia*) — công thức 6.9 của giáo trình:

$$J\big(\{C_k\}, \{\mathbf{z}_k\}\big) = \sum_{k=1}^{K} \sum_{\mathbf{x} \in C_k} \lVert \mathbf{x} - \mathbf{z}_k \rVert_2^2 .$$

Với phép gán cố định, $\partial J / \partial \mathbf{z}_k = 0$ cho $\mathbf{z}_k = \frac{1}{|C_k|} \sum_{\mathbf{x} \in C_k} \mathbf{x}$
(công thức 6.10) — tâm là **trung bình** của cụm, nên thuật toán có tên “K trung bình”.

**Dạng có trọng số dùng trong cài đặt.** Ảnh thường có nhiều pixel trùng giá trị. Gọi $\mathbf{v}_u$ là giá trị phân biệt
thứ $u$ và $w_u$ là số pixel mang giá trị đó. Khi đó

$$J = \sum_{u=1}^{U} w_u \,\lVert \mathbf{v}_u - \mathbf{z}_{c(u)} \rVert_2^2, \qquad \mathbf{z}_k = \frac{\sum_{u:\,c(u)=k} w_u \mathbf{v}_u}{\sum_{u:\,c(u)=k} w_u}.$$

Hai biểu thức trên **bằng đúng** hàm mục tiêu và tâm tính trên toàn bộ $N$ pixel, nhưng chỉ cần xử lý $U \le N$ điểm
(ảnh xám có $U \le 256$). Đây là quyết định thiết kế quan trọng nhất về hiệu năng (mục 3.4).

#### 2.3.2 Thuật toán Lloyd

```
Đầu vào: U giá trị phân biệt v_u, trọng số w_u, K, max_iter, tol, seed, init
1. K_eff ← min(K, U)                                 // cảnh báo nếu K bị giảm
2. Khởi tạo K_eff tâm z_k (K-means++ hoặc K giá trị phân biệt ngẫu nhiên)
3. Gán nhãn: c(u) ← argmin_k ||v_u − z_k||²       // hòa → chỉ số nhỏ hơn
4. Lặp n = 1..max_iter:
   a) z_k ← trung bình có trọng số của cụm k
   b) Cụm rỗng → đặt tâm tại điểm xa tâm hiện tại nhất (chưa trùng tâm nào)
   c) δ ← max_k ||z_k(mới) − z_k(cũ)||₂ ; gán nhãn lại; ghi SSE
   d) Nếu δ ≤ tol, không có cụm rỗng và tâm đúng là trung bình của phép gán cuối → dừng (hội tụ)
5. Sắp các cụm theo độ sáng tâm (cụm 0 tối nhất); khôi phục nhãn cho từng pixel
```

**Tính hội tụ.** Bước gán (3) và bước cập nhật (4a) đều không làm tăng $J$; số phân hoạch là hữu hạn nên thuật toán
dừng sau hữu hạn bước. Tuy nhiên nghiệm chỉ là **cực tiểu địa phương**, phụ thuộc khởi tạo (kiểm chứng ở mục 5.8).

**Điều kiện dừng** được cài đặt chặt hơn “tâm không đổi”: độ dịch tâm lớn nhất

$$\delta^{(n)} = \max_{k} \big\lVert \mathbf{z}_k^{(n)} - \mathbf{z}_k^{(n-1)} \big\rVert_2 \le \varepsilon \quad(\varepsilon = \texttt{tol},\ \text{mặc định } 10^{-4}),$$

đồng thời không có cụm rỗng và tâm trả về phải là trung bình của chính phép gán nhãn cuối. Nếu hết `max_iter` mà chưa
thỏa, kết quả được trả về kèm cảnh báo “chưa hội tụ”, không chạy lén thêm vòng.

#### 2.3.3 Khởi tạo: ngẫu nhiên và K-means++

- **Ngẫu nhiên** (`init="random"`): chọn $K$ giá trị **phân biệt** làm tâm (tránh hai tâm trùng nhau).
- **K-means++** (Arthur & Vassilvitskii, 2007 — kiến thức bổ sung ngoài giáo trình): tâm đầu chọn với xác suất tỉ lệ
  trọng số; mỗi tâm tiếp theo chọn với xác suất

$$P(\mathbf{v}_u) = \frac{w_u\, D(\mathbf{v}_u)^2}{\sum_{u'} w_{u'}\, D(\mathbf{v}_{u'})^2},$$

  với $D(\mathbf{v})$ là khoảng cách từ $\mathbf{v}$ tới tâm gần nhất đã chọn. Điểm trùng tâm đã chọn có xác suất 0 nên các
  tâm luôn phân biệt. K-means++ có bảo đảm kỳ vọng $\mathbb{E}[J] \le 8(\ln K + 2)\, J_{\text{opt}}$ theo bài báo gốc.

#### 2.3.4 Độ phức tạp

Gọi $N$ số pixel, $U$ số giá trị phân biệt, $D$ số chiều, $K$ số cụm, $T$ số vòng, $B = 65\,536$ kích thước khối:

| Bước | Thời gian | Bộ nhớ phụ |
|---|---|---|
| Gom pixel trùng | Ảnh xám $O(N + 256)$ (đếm histogram); RGB/Lab $O(N \log N)$ (sắp xếp mã màu 24 bit) | $O(N + UD)$ |
| K-means++ | $O(UKD)$ | $O(U + BD)$ |
| Lloyd | Gán nhãn $O((T+1)\,UKD)$, cập nhật tâm $O(TUD)$; mỗi lần xử lý cụm rỗng thêm $O(U \log U)$ | $O(U + BD + KD + T)$ |
| Khôi phục nhãn | $O(N)$ | $O(N)$ (bắt buộc cho đầu ra) |

So với cài đặt ngây thơ $O(TNKD)$ trên toàn bộ pixel và ma trận khoảng cách $N \times K \times D$, cách làm này giảm cả
thời gian (vì $U \ll N$ với ảnh thực tế) lẫn bộ nhớ tạm.

### 2.4 Phương pháp Otsu

#### 2.4.1 Otsu hai lớp

Theo N. Otsu (1979) — kiến thức bổ sung. Với ngưỡng $t$, chia pixel thành $C_0 = \{I \le t\}$ và $C_1 = \{I > t\}$:

$$\omega_0(t) = \sum_{i=0}^{t} p_i,\qquad \omega_1(t) = 1 - \omega_0(t),$$
$$\mu(t) = \sum_{i=0}^{t} i\,p_i,\qquad \mu_T = \mu(L-1),$$

$$\mu_0(t) = \frac{\mu(t)}{\omega_0(t)},\qquad \mu_1(t) = \frac{\mu_T - \mu(t)}{\omega_1(t)}.$$

Phương sai giữa hai lớp:

$$\sigma_B^2(t) = \omega_0\,\omega_1\,(\mu_0 - \mu_1)^2 = \frac{\big[\mu_T\,\omega_0(t) - \mu(t)\big]^2}{\omega_0(t)\,\big[1 - \omega_0(t)\big]},$$

và ngưỡng tối ưu

$$t^* = \arg\max_{t \in \mathcal{T}} \sigma_B^2(t), \qquad \mathcal{T} = \{t : \omega_0(t) > 0,\ \omega_1(t) > 0\}.$$

Vì $\sigma_T^2 = \sigma_W^2(t) + \sigma_B^2(t)$ không phụ thuộc $t$, **cực đại $\sigma_B^2$ tương đương cực tiểu phương sai trong lớp**
$\sigma_W^2$. Độ tách $\eta = \sigma_B^2(t^*)/\sigma_T^2 \in [0, 1]$ đo mức histogram có hai mode tách biệt ($\eta = 1$: hai mức
xám thuần). Ảnh nhị phân: $B(x, y) = 255$ nếu $I(x, y) > t^*$, ngược lại $0$.

**Ngưỡng đồng hạng.** Khi giữa hai mode có các mức xám trống, nhiều ngưỡng liên tiếp cho cùng $\sigma_B^2$ (ví dụ ảnh chỉ có
mức 0 và 255 cho 255 ngưỡng cùng cực đại). Hệ thống chọn **phần tử thuộc tập cực đại gần $\lfloor \bar{t} \rfloor$ nhất**
(trung bình các ngưỡng đồng hạng), cách đều thì chọn ngưỡng nhỏ hơn. Với một đoạn liên tục, kết quả chính là
$\lfloor \bar{t} \rfloor$ — điểm giữa khoảng trống, an toàn nhất trước nhiễu. Khi tập cực đại gồm nhiều đoạn rời nhau,
trung bình có thể không thuộc tập cực đại nên không được dùng trực tiếp (ví dụ $h(0)=h(255)=1$, $h(127)=h(128)=127$
cho $t^* = 126$; kiểm thử trong `tests/test_otsu.py`).

**Ảnh một mức xám.** $\mathcal{T} = \varnothing$: không tồn tại cách chia hai lớp khác rỗng. Hệ thống trả `valid = False`,
cảnh báo, và để mask tự động rỗng thay vì “bịa” một kết quả.

#### 2.4.2 Liên hệ với giáo trình

Mục 3.1.6 *Kỹ thuật tìm tách ngưỡng tự động* (trang 31–32) dùng $t(g)$ = số pixel $\le g$, $m(g)$ = trung bình mức xám
của các pixel $\le g$ và hàm

$$f(g) = \frac{t(g)}{mn - t(g)}\,\big[m(g) - m(G-1)\big]^2,\qquad \theta = \arg\max_g f(g).$$

Thay $\frac{t(g)}{mn - t(g)} = \frac{\omega_0}{\omega_1}$, $m(g) = \mu_0$, $m(G-1) = \mu_T$ và dùng $\mu_T = \omega_0\mu_0 + \omega_1\mu_1 \Rightarrow \mu_0 - \mu_T = \omega_1(\mu_0 - \mu_1)$:

$$f(g) = \frac{\omega_0}{\omega_1}\,\omega_1^2(\mu_0 - \mu_1)^2 = \omega_0\,\omega_1\,(\mu_0 - \mu_1)^2 = \sigma_B^2(g).$$

Vậy **kỹ thuật ở mục 3.1.6 chính là tiêu chí Otsu**, dù giáo trình không gọi tên. Kiểm chứng trên ma trận ví dụ 5×6 của
giáo trình: chương trình cho $\sigma_B^2(0..4) = 1{,}3611;\ 1{,}6806;\ 1{,}5625;\ 1{,}1142;\ 0{,}5067$, nên $t^* = 1$ trùng
$\theta = 1$ (giáo trình ghi $f(1) \approx 1{,}66$ do làm tròn $m(g)$ trước khi tính). Các kỹ thuật ở mục 5.2 — đẳng liệu (5.2.1),
đối xứng nền (5.2.2), tam giác (5.2.3) — là các phương pháp chọn ngưỡng **khác** Otsu.

#### 2.4.3 Multi-Otsu ba lớp

Mở rộng theo Liao, Chen & Chung (2001): hai ngưỡng $t_1 < t_2$ chia histogram thành $C_0 = [0, t_1]$, $C_1 = (t_1, t_2]$,
$C_2 = (t_2, 255]$. Với $c_k$ là số pixel và $M_k$ là tổng mức xám của lớp $k$:

$$\sigma_B^2(t_1, t_2) = \sum_{k=0}^{2} \omega_k(\mu_k - \mu_T)^2 = \frac{1}{N}\sum_{k=0}^{2}\frac{M_k^2}{c_k} - \mu_T^2 .$$

Do $\mu_T$ cố định, chỉ cần cực đại $\sum_k M_k^2 / c_k$. Mỗi cặp $(t_1, t_2)$ tính được trong $O(1)$ từ tổng tích lũy, nên vét
cạn $256^2 = 65\,536$ cặp có chi phí $O(L^2)$, **không phụ thuộc kích thước ảnh**. Đồng hạng: chọn $t_1$ gần
$\lfloor \overline{t_1} \rfloor$ nhất, rồi $t_2$ tương tự. Ảnh có ít hơn 3 mức xám: `valid = False`, $t_1 = t_2$ = ngưỡng Otsu 2 lớp.

**Độ phức tạp Otsu.** Histogram và ảnh nhị phân $O(N)$; tìm ngưỡng $O(L)$ với 2 lớp và $O(L^2)$ với 3 lớp; bộ nhớ phụ
$O(B + L)$ (2 lớp) và $O(L^2)$ (3 lớp) ngoài $O(N)$ cho ảnh kết quả.

#### 2.4.4 Quan hệ giữa K-means ($K = 2$, ảnh xám) và Otsu

Với một phân hoạch hai lớp cố định, $J/N = \sigma_W^2$. Trong không gian một chiều, phân hoạch tối ưu của K-means luôn
gồm các **đoạn liên tiếp** trên trục mức xám, tức là một phân ngưỡng. Do đó **nghiệm toàn cục** của K-means $K = 2$ trên
ảnh xám trùng với ngưỡng Otsu. Khác biệt ở chỗ Otsu **duyệt hết** các ngưỡng nên luôn đạt tối ưu toàn cục, còn Lloyd có
thể dừng ở cực tiểu cục bộ phụ thuộc khởi tạo. Thực nghiệm (Bảng 5.5) cho thấy trên 7/7 ảnh xám có GT, K-means
$K = 2$ đạt đúng IoU của Otsu.

### 2.5 Tiền xử lý và hậu xử lý

#### 2.5.1 Lọc trung vị (tiền xử lý)

Lọc trung vị là bộ lọc phi tuyến (giáo trình Chương 4): thay mỗi pixel bằng trung vị của cửa sổ $k \times k$ quanh nó,

$$I'(x, y) = \operatorname{median}\{ I(x + i, y + j) : |i|, |j| \le \lfloor k/2 \rfloor \}.$$

Pixel muối tiêu là giá trị cực trị nên hầu như không bao giờ là trung vị, vì vậy bị loại bỏ, trong khi biên thẳng được
giữ tốt hơn lọc trung bình. Hệ thống hỗ trợ $k \in \{3, 5, 7\}$, áp dụng **trước cả hai thuật toán**.

#### 2.5.2 Hình thái học nhị phân (hậu xử lý)

Với mask $A$ và phần tử cấu trúc vuông $S$ kích thước $k \times k$ (giáo trình Chương 7):

$$A \oplus S = \{z : (S)_z \cap A \ne \varnothing\}\ \text{(giãn)},\qquad A \ominus S = \{z : (S)_z \subseteq A\}\ \text{(co)},$$

$$A \circ S = (A \ominus S) \oplus S\ \text{(mở: xóa đốm nhỏ hơn } S\text{)},$$
$$A \bullet S = (A \oplus S) \ominus S\ \text{(đóng: lấp lỗ nhỏ hơn } S\text{)}.$$

Trên mask nhị phân, giãn là phép lấy **max** và co là phép lấy **min** trong cửa sổ. Phần tử cấu trúc vuông là *tách được*:
max/min trên $k \times k$ bằng max/min theo hàng rồi theo cột, giảm chi phí từ $O(Nk^2)$ xuống $O(Nk)$. Hệ thống hỗ trợ
mở, đóng, mở-rồi-đóng, đóng-rồi-mở, co, giãn với $k \in \{3, 5, 7, 9\}$.

### 2.6 Các độ đo đánh giá

So sánh mask dự đoán $A$ với mask tham chiếu $G$ (`src/utils/metrics.py`, hàm `compare_masks`):

$$\text{IoU} = \frac{|A \cap G|}{|A \cup G|} = \frac{TP}{TP + FP + FN},\qquad \text{Dice} = \frac{2|A \cap G|}{|A| + |G|} = \frac{2\,TP}{2\,TP + FP + FN},\qquad \text{PA} = \frac{TP + TN}{N}.$$

Quy ước: nếu cả hai mask rỗng thì IoU = Dice = 1. Dice luôn $\ge$ IoU và liên hệ $\text{Dice} = 2\,\text{IoU}/(1 + \text{IoU})$.
Độ chính xác pixel (PA) dễ bị “phình” khi nền chiếm đa số, nên báo cáo dùng IoU/Dice làm độ đo chính.
Với trimap Oxford VGG iSeg (0 = nền, 128 = biên không chắc chắn, 255 = đối tượng), hàm `compare_trimap` **bỏ các pixel
nhãn 128** trước khi tính. Mã nguồn trả về đủ TP/FP/FN/TN nhưng **không cài đặt Precision/Recall** riêng; báo cáo chỉ
dùng số FP/FN để phân tích kiểu lỗi.

**SSE** chỉ đo độ chặt của cụm, không phải độ chính xác phân đoạn; nó luôn giảm khi $K$ tăng nên chỉ dùng để chọn $K$
(phương pháp khuỷu), không dùng để so sánh với Otsu.

---

## Chương 3. Phân tích và thiết kế hệ thống

### 3.1 Yêu cầu chức năng

| Mã | Yêu cầu |
|---|---|
| F1 | Tải ảnh PNG/JPG/JPEG/BMP hoặc CSV; chọn ảnh mẫu; hiển thị ảnh gốc và thông tin (tên, định dạng, kích thước, số kênh, dung lượng) |
| F2 | Tiền xử lý: giới hạn cạnh dài, cách chuyển xám, lọc trung vị |
| F3 | K-means tự cài đặt với $K$, đặc trưng (xám/RGB/Lab), khởi tạo, số vòng tối đa, ngưỡng hội tụ, seed; hiển thị ảnh tâm cụm, bản đồ nhãn, thống kê, đường SSE |
| F4 | Chọn cụm đối tượng (có gợi ý tự động, có đảo vùng) ⇒ mask, ảnh tách nền, overlay |
| F5 | Otsu 2 lớp (tự động/thủ công) và Multi-Otsu 3 lớp; histogram có đường ngưỡng, đồ thị $\sigma_B^2(t)$; chọn lớp đối tượng |
| F6 | Hậu xử lý hình thái học trên mask, hiển thị mask trước/sau |
| F7 | So sánh hai thuật toán trên cùng đầu vào; IoU/Dice/PA khi có GT (mẫu có sẵn hoặc mask tải lên) |
| F8 | Tải xuống PNG/CSV/JSON/ZIP của đúng lần chạy đang hiển thị; tùy chọn PNG kích thước gốc |

### 3.2 Yêu cầu phi chức năng

- **Ràng buộc học phần:** không dùng OpenCV, scikit-learn, scikit-image, SciPy cho thuật toán.
- **Chạy cục bộ, ngoại tuyến** trên Windows/Linux với CPython 3.11.
- **An toàn với dữ liệu lớn/sai:** chặn tệp > 30 MiB, ảnh > 40 triệu pixel, CSV > 4 194 304 ô trước khi giải mã;
  thu nhỏ theo cạnh dài (mặc định 800 px); mọi lỗi đầu vào báo bằng tiếng Việt kèm vị trí, không làm sập ứng dụng.
- **Tái lập:** cùng đầu vào, tham số và seed cho cùng kết quả từng byte.
- **Kiểm thử được:** thuật toán tách khỏi giao diện, chỉ phụ thuộc NumPy.

### 3.3 Kiến trúc tổng thể

Hệ thống gồm bốn tầng, phụ thuộc một chiều từ trên xuống (tầng dưới không biết tầng trên):

| Tầng | Module | Vai trò |
|---|---|---|
| Giao diện | `app.py`, `src/ui/` (10 module) | Điều hướng 7 trang, widget, hiển thị, quản lý trạng thái phiên; **không chứa thuật toán** |
| Luồng xử lý | `src/processing/pipeline.py` | Ghép tiền xử lý → thuật toán → hậu xử lý → tệp xuất; dùng chung cho giao diện, script thực nghiệm và kiểm thử |
| Xử lý ảnh | `src/processing/preprocessing.py`, `filters.py`, `postprocessing.py` | Chuyển xám, đổi kích thước; lọc trung vị, hình thái học; mask, tách nền, tô màu nhãn, gợi ý đối tượng |
| Thuật toán | `src/algorithms/kmeans.py`, `otsu.py` | Chỉ phụ thuộc NumPy (và `color_space`); trả về dataclass kết quả |
| Tiện ích | `src/utils/image_io.py`, `color_space.py`, `masks.py`, `metrics.py`, `visualization.py` | Đọc/ghi và kiểm tra dữ liệu; sRGB↔Lab; quy ước mask; IoU/Dice; biểu đồ |

Vì giao diện, `scripts/run_experiments.py` và `tests/` cùng gọi `pipeline.py`, ảnh hiển thị, tệp tải xuống và số liệu
trong báo cáo được tạo từ **cùng một đường xử lý**.

**Hình 3.1: Sơ đồ luồng xử lý tổng thể**

```
 ┌──────────────┐   ┌─────────────────────────┐   ┌───────────────────────────────┐
 │ Ảnh / CSV    │──►│ image_io: kiểm tra,     │──►│ preprocessing / filters:      │
 │ (tải lên     │   │ giải mã, EXIF, alpha,   │   │ thu nhỏ (BOX) → lọc trung vị  │
 │  hoặc mẫu)   │   │ 16 bit, CSV → uint8     │   │ → chuyển xám (avg / BT.601)   │
 └──────────────┘   └─────────────────────────┘   └───────────────┬───────────────┘
                                                                  │ PreparedInput
                 ┌────────────────────────────────────────────────┼──────────────────────┐
                 ▼                                                ▼                      ▼
   ┌───────────────────────────┐              ┌───────────────────────────┐  ┌──────────────────────┐
   │ K-means (gray / RGB / Lab)│              │ Otsu 2 lớp                │  │ Multi-Otsu 3 lớp     │
   │ gom pixel trùng → Lloyd   │              │ histogram → t* → I > t*   │  │ histogram → (t1, t2) │
   │ có trọng số → nhãn K cụm  │              │ (hoặc ngưỡng thủ công T)  │  │ → nhãn 0/1/2         │
   └─────────────┬─────────────┘              └─────────────┬─────────────┘  └──────────┬───────────┘
                 │ chọn cụm đối tượng                       │ chọn lớp sáng/tối          │ chọn lớp
                 │ (gợi ý viền/trung tâm)                   │ (gợi ý viền/trung tâm)     │
                 └─────────────────────────┬────────────────┴────────────────────────────┘
                                           ▼
                          ┌───────────────────────────────────┐
                          │ Mask nhị phân → hình thái học     │
                          │ (mở/đóng/co/giãn, tùy chọn)       │
                          └───────────────┬───────────────────┘
                                          ▼
         ┌──────────────────────────────────────────────────────────────────┐
         │ Ảnh tách nền RGBA, overlay, thống kê; IoU/Dice/PA nếu có GT       │
         │ → Tải xuống PNG / CSV / JSON / ZIP (+ PNG kích thước gốc)         │
         └──────────────────────────────────────────────────────────────────┘
```

### 3.4 Thiết kế luồng dữ liệu

#### 3.4.1 Đọc ảnh (`src/utils/image_io.py`, hàm `load_image_bytes`)

Mọi ảnh đi qua chuỗi kiểm tra theo thứ tự “rẻ trước, đắt sau”, để chặn dữ liệu xấu **trước khi** cấp phát bộ nhớ lớn:

1. Kiểm tra phần mở rộng (`.png/.jpg/.jpeg/.bmp`), tệp rỗng, kích thước ≤ 30 MiB (`MAX_FILE_BYTES`).
2. Mở bằng Pillow và kiểm tra **định dạng thực** của nội dung (PNG, JPEG, BMP; MPO được coi là JPEG) — không tin phần mở rộng.
3. Đọc kích thước từ header, chặn ảnh > 40 triệu pixel (`MAX_DECODE_PIXELS`) trước khi giải mã.
4. Với PNG: `verify()` kiểm tra CRC và chunk `IEND` để phát hiện tệp hỏng mà Pillow vẫn giải mã được.
5. Áp dụng **thẻ EXIF Orientation** (`ImageOps.exif_transpose`) để ảnh chụp điện thoại không bị xoay sai.
6. **Kênh alpha** (`RGBA`, `LA`, `PA`, khóa `tRNS`): ghép lên nền trắng, có ghi chú cho người dùng.
7. Ảnh **16 bit** xám được giãn tuyến tính về $[0, 255]$; PNG màu 16 bit giữ byte cao; PNG màu 16 bit có `tRNS` bị từ chối có giải thích.
8. Ảnh RGB có $R = G = B$ tại mọi pixel được rút về ảnh xám một kênh.

Mọi lỗi được chuyển thành `InputError` có thông điệp tiếng Việt; giao diện hiển thị lỗi và xóa kết quả cũ.

#### 3.4.2 Đọc ma trận CSV (`parse_csv_matrix`, `load_csv_bytes`)

| Ràng buộc | Cách kiểm tra |
|---|---|
| Văn bản UTF-8 (có/không BOM), không có dòng tiêu đề | Giải mã `utf-8-sig`; lỗi ⇒ “Tệp CSV không phải văn bản UTF-8 hợp lệ” |
| Một kiểu dấu phân cách cho cả tệp: `,` `;` tab hoặc khoảng trắng | Tự nhận theo dòng dữ liệu đầu tiên |
| Mọi hàng cùng số cột | Báo “Dòng *r* có *a* cột, khác với *b* cột của dòng *r₀*” |
| Mỗi ô là số nguyên trong $[0, 255]$ | Đường nhanh: một regex cho cả hàng; đường chậm: `Decimal` từng ô, báo đúng **dòng, cột** của ô sai (ô trống, không phải số, ngoài khoảng, không nguyên) |
| Tối đa $2048^2$ ô | Kiểm tra trong lúc đọc, dừng sớm |
| Dòng trống | Bỏ qua, nhưng số dòng trong thông báo lỗi vẫn là số dòng thực trong tệp |

#### 3.4.3 Trạng thái phiên và chống “kết quả lệch đầu vào”

Thanh bên tạo `InputContext` chứa ảnh đã chuẩn bị và một **chữ ký**
`SHA-1(nội dung tệp) | cạnh dài | cách chuyển xám | cửa sổ trung vị | tên tệp` (`src/ui/state.py`). Kết quả mỗi lần chạy
được lưu trong `st.session_state` kèm chữ ký. Khi vẽ trang, nếu chữ ký không khớp đầu vào hiện tại, kết quả cũ bị ẩn —
người dùng **không thể tải nhầm** kết quả của ảnh trước. Tham số thuật toán chỉ có hiệu lực khi bấm nút chạy; nếu đã
đổi tham số mà chưa chạy lại, giao diện cảnh báo và ẩn nút tải của lần cũ. Ảnh đã chuẩn bị được cache tối đa 4 mục,
TTL 300 giây; ảnh gốc giải mã chỉ giữ cho đầu vào hiện tại của phiên.

### 3.5 Thiết kế cài đặt thuần NumPy

**K-means (`src/algorithms/kmeans.py`):**

| Kỹ thuật | Cài đặt | Lợi ích |
|---|---|---|
| Gom pixel trùng | `unique_pixels`: ảnh xám đếm bằng `np.bincount` 256 mức; RGB đóng gói $R \cdot 2^{16} + G \cdot 2^8 + B$ vào `int32` rồi `np.unique(..., return_inverse=True, return_counts=True)` | Lloyd chạy trên $U$ điểm có trọng số thay vì $N$ pixel |
| Khoảng cách theo khối | `_assign_labels`: với mỗi tâm, tính $\lVert \mathbf{x} - \mathbf{z}_k \rVert^2$ bằng `np.subtract` + `np.einsum` trên khối $B = 65\,536$ điểm, cập nhật nhãn bằng `np.copyto(where=...)` | Không tạo tensor $N \times K \times D$; trừ trước khi bình phương tránh triệt tiêu số |
| Tái sử dụng vùng đệm | Mảng nhãn (`intp`) và khoảng cách cực tiểu được ghi đè qua các vòng | Giảm cấp phát lặp lại |
| Cập nhật tâm | `np.bincount(labels, weights=w·x_d)` cho từng chiều; khi tích có cả âm lẫn dương (đặc trưng Lab) dùng tổng bù `math.fsum` | Trung bình có trọng số $O(UD)$, chính xác số học |
| Kiểm soát số học | Decorator `_checked_arithmetic` biến tràn/NaN thành `ValueError` có thông điệp | Không trả kết quả NaN âm thầm |
| Thứ tự cụm ổn định | `_relabel_by_brightness`: sắp tâm theo độ chói BT.601 (RGB), theo $L^*$ (Lab) | Cụm 0 luôn tối nhất, nhãn dễ đọc và tái lập |

**Otsu (`src/algorithms/otsu.py`):**

| Kỹ thuật | Cài đặt | Lợi ích |
|---|---|---|
| Histogram theo khối | `np.bincount(minlength=256)`; ảnh > 65 536 pixel dùng `np.nditer` chuyển kiểu từng khối | Không tạo bản sao `intp` của cả ảnh |
| Mômen nguyên | `np.cumsum` trên số đếm và $i \cdot h(i)$ kiểu `int64`, trừ trước khi chia | Không mất lớp thiểu số do triệt tiêu số thực |
| So sánh cực đại chính xác | Ứng viên gần cực đại được so bằng `fractions.Fraction`: $\sigma_B^2 = \frac{(N M_0 - M c_0)^2}{N^2 c_0 c_1}$ | Phát hiện đúng ngưỡng đồng hạng dù lệch 1 ulp |
| Ảnh nhị phân | `np.greater(arr, t, out=...)` rồi nhân 255 tại chỗ | Một lượt $O(N)$, một mảng đầu ra |
| Multi-Otsu | Ma trận $256 \times 256$ từ tổng tích lũy (broadcast `t1[:, None]`, `t2[None, :]`) | Vét cạn $O(L^2)$ hoàn toàn vector hóa |

**Lọc (`src/processing/filters.py`):** lọc trung vị dùng `sliding_window_view` + `np.partition` (lấy phần tử thứ
$\lfloor k^2/2 \rfloor$, $O(k^2)$ thay vì sắp xếp), xử lý theo khối 128 hàng để giới hạn bộ nhớ tạm; hình thái học dùng
max/min tách hàng–cột; biên ảnh dùng *padding* lặp pixel mép để đối tượng chạm mép không bị co lẹm.

Hiệu quả của các lựa chọn này được đo ở mục 5.9 (giảm 48–51% thời gian K-means RGB, 41% đỉnh bộ nhớ ở 4K, kết quả
trùng SHA-256 với bản trước tối ưu).

### 3.6 Thiết kế giao diện và tính năng xuất kết quả

Thanh bên chứa phần **Ảnh đầu vào** dùng chung (ảnh mẫu hoặc tải tệp; mục *Tiền xử lý ảnh*: cạnh dài tối đa
128–2048 px, mặc định 800; cách chuyển xám; lọc trung vị). Bảy trang chia hai nhóm:

| Nhóm | Trang | Chức năng chính |
|---|---|---|
| Thực hành | Tổng quan | Giới thiệu, thẻ dẫn tới các phương pháp |
| | K-means | Tham số ($K = 1..16$, mặc định 3; RGB/Lab/xám; K-means++/ngẫu nhiên; vòng tối đa 1–1000, mặc định 100; tol mặc định $10^{-4}$; seed mặc định 0). 4 tab: *Kết quả phân cụm*, *Tách nền (chọn đối tượng)*, *Thống kê*, *Tải xuống* |
| | Phân ngưỡng Otsu | Chọn *Otsu · 2 lớp* hoặc *Multi-Otsu · 3 lớp*; chế độ tự động/thủ công ($T$ mặc định 128); đối tượng: đề xuất theo viền / sáng / tối; hình thái học; tab *Kết quả*, *Histogram & phương sai*, *Tải xuống* |
| | So sánh thuật toán | Chạy hai phương pháp trên cùng đầu vào; tab *Kết quả phân đoạn*, *Đối chiếu mask* (màu hóa vùng bất đồng), *Đánh giá* (IoU/Dice/PA/FP/FN, GT mẫu hoặc tải lên), *Tải xuống* |
| Tra cứu & tài liệu | Thư viện ảnh mẫu | 11 mẫu kèm mục đích và kết quả mong đợi; nút *Dùng ảnh này* |
| | Kiến thức nền tảng | 3 tab *K-means*, *Otsu*, *So sánh & độ phức tạp*; minh họa từng bước với seed tùy chọn; đối chiếu ví dụ giáo trình |
| | Hướng dẫn | Thao tác, định dạng dữ liệu, cách lưu kết quả |

**Tệp xuất** (tạo trong bộ nhớ, tên cố định theo loại):

| Nguồn | Tệp | Nội dung |
|---|---|---|
| K-means (7 tệp) | `kmeans_segmented.png`, `kmeans_label_map.png`, `kmeans_mask.png`, `kmeans_cutout.png` | Ảnh màu tâm cụm; bản đồ nhãn màu giả; mask 0/255 một kênh; ảnh tách nền **RGBA** (nền alpha = 0) |
| | `kmeans_labels.csv`, `kmeans_clusters.csv`, `kmeans_stats.json` | Ma trận nhãn đọc lại được; bảng tâm/số pixel/tỷ lệ; toàn bộ tham số, SSE theo vòng, cảnh báo |
| Otsu (7 tệp) | `otsu_binary.png`, `otsu_mask.png`, `otsu_cutout.png`, `otsu_gray.png` | Ảnh nhị phân $I > t$; mask đối tượng; RGBA; ảnh xám dùng để phân ngưỡng |
| | `otsu_binary_matrix.csv`, `otsu_histogram.csv`, `otsu_stats.json` | Mask 0/1; histogram + $\sigma_B^2(t)$ cho 256 mức; tham số, $\omega$, $\mu$, $\eta$ |
| Multi-Otsu (5 tệp) | `multiotsu_label_map.png`, `multiotsu_mask.png`, `multiotsu_cutout.png`, `multiotsu_labels.csv`, `multiotsu_stats.json` | Tương tự cho 3 lớp |
| So sánh | `comparison_results.zip` (14 tệp của hai phương pháp) + 4 PNG tải trực tiếp | Gói kết quả đúng hai lần chạy hiện tại |
| Tùy chọn | `*_original.png` (*Thêm PNG kích thước gốc*) | Ánh xạ mask/nhãn về độ phân giải nguồn bằng láng giềng gần nhất; cutout lấy lại màu pixel nguồn |

CSV và ZIP dùng **kích thước xử lý**; ảnh tách nền và overlay luôn lấy màu từ ảnh **chưa lọc trung vị** nên pixel đối
tượng giữ đúng màu gốc.

---

## Chương 4. Cài đặt và triển khai ứng dụng

### 4.1 Môi trường và công nghệ

| Thành phần | Phiên bản (khóa trong `requirements.txt`) | Vai trò |
|---|---|---|
| CPython | 3.11 (64-bit) | Ngôn ngữ |
| NumPy | 2.4.6 | Toàn bộ tính toán của hai thuật toán |
| Pillow | 13.0.0 | Giải mã/mã hóa ảnh, đổi kích thước (BOX, NEAREST) |
| Streamlit | 1.66.1 | Giao diện web cục bộ |
| Matplotlib | 3.11.2 | Histogram, $\sigma_B^2(t)$, SSE, biểu đồ cụm |
| pandas | 3.1.0 | Bảng thống kê |
| pytest, Ruff (dev) | theo `requirements-dev.txt` | Kiểm thử và kiểm tra mã |

**Không dùng** OpenCV, scikit-learn, scikit-image, SciPy. Cấu hình `.streamlit/config.toml` đặt `maxUploadSize = 30`
(MiB), giao diện sáng, tắt thu thập thống kê sử dụng.

**Cài đặt và chạy** (Windows PowerShell; Linux thay `.\.venv\Scripts\python.exe` bằng `./.venv/bin/python`):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

**Chạy ngoại tuyến:** gói `PTIT-DeTai3-Wheels-Windows-x64-Python311.zip` chứa sẵn các wheel; cài bằng
`pip install --no-index --find-links ..\wheelhouse-win-amd64-py311 -r requirements.txt` (chi tiết trong `README.md`).
Ảnh mẫu, mask tham chiếu và CSV demo nằm trong `data/`, nên ứng dụng hoạt động đầy đủ khi ngắt mạng.

### 4.2 Các module chính

| Tệp | Hàm / lớp quan trọng | Cơ chế cốt lõi |
|---|---|---|
| `src/algorithms/kmeans.py` | `kmeans`, `segment_image_kmeans`, `unique_pixels`, `assign_labels`, `_init_kmeans_pp`, `KMeansResult`, `ImageKMeansResult` | Lloyd có trọng số trên giá trị phân biệt; K-means++; xử lý cụm rỗng; lịch sử SSE/độ dịch tâm/tâm |
| `src/algorithms/otsu.py` | `compute_histogram`, `otsu_from_histogram`, `apply_threshold`, `segment_image_otsu`, `multi_otsu_from_histogram`, `segment_image_multi_otsu` | Mômen tích lũy nguyên, so sánh cực đại bằng `Fraction`, quy tắc đồng hạng, vét cạn $O(L^2)$ |
| `src/processing/preprocessing.py` | `to_grayscale`, `limit_size`, `resize_to` | Chuyển xám nguyên; thu nhỏ giữ tỉ lệ (BOX cho ảnh, NEAREST cho mask) |
| `src/processing/filters.py` | `median_filter`, `erode`, `dilate`, `opening`, `closing`, `apply_morphology` | `np.partition` theo khối; max/min tách được |
| `src/processing/postprocessing.py` | `mask_from_labels`, `cutout_rgba`, `overlay_mask`, `suggest_foreground_clusters` | Tạo mask, ảnh tách nền; heuristic chọn đối tượng |
| `src/processing/pipeline.py` | `prepare_input`, `run_kmeans`, `run_otsu`, `run_multi_otsu`, `MaskPostprocess`, `*_export_files`, `fit_ground_truth` | Ghép toàn bộ luồng, dùng chung cho UI/thực nghiệm/test |
| `src/utils/image_io.py` | `load_image_bytes`, `parse_csv_matrix`, `load_mask_bytes`, `load_trimap_bytes`, `to_png_bytes`, `matrix_to_csv_bytes` | Kiểm tra và giải mã đầu vào; ghi tệp xuất |
| `src/utils/color_space.py` | `rgb_to_lab`, `lab_to_rgb` | sRGB ↔ CIE $L^*a^*b^*$ (D65) |
| `src/utils/metrics.py` | `compare_masks`, `compare_trimap`, `MaskScores` | IoU, Dice, PA, TP/FP/FN/TN |
| `src/ui/state.py`, `sidebar.py` | `build_context`, `InputContext`, `render_input_sidebar` | Chữ ký đầu vào, cache, tiền xử lý dùng chung |

**Gợi ý cụm/lớp đối tượng** (`suggest_foreground_clusters`). K-means và Otsu không biết vùng nào là “đối tượng”. Hệ
thống dùng một heuristic, *chỉ là gợi ý*, người dùng luôn chọn lại được: một cụm được coi là **nền** nếu tỷ lệ pixel
của nó trên viền ảnh lớn hơn tỷ lệ trong vùng trung tâm (nửa giữa theo mỗi chiều, 25% diện tích):
$\text{border\_share}_k > \text{center\_share}_k$. Nếu không cụm nào thỏa, cụm chiếm viền nhiều nhất là nền. Quy tắc tương
đối này xử lý được ảnh cận cảnh (đối tượng tràn ra viền nhưng phủ kín trung tâm) và nền nhiều màu (trời trên, cỏ
dưới), nhưng sẽ sai khi đối tượng lệch hẳn ra mép hoặc ảnh có khung viền tối (mục 5.6). Otsu và Multi-Otsu dùng cùng
quy tắc (`suggest_dark_foreground`, `default_multi_otsu_foreground`).

**Bảng màu nhãn.** 8 màu phân loại cố định cho 8 cụm đầu; từ cụm thứ 9 màu được sinh theo bước góc pha tỉ lệ vàng
trong HSV xen kẽ 3 mức sáng/bão hòa, nên $K$ tới 16 vẫn không lặp màu.

### 4.3 Giao diện thực tế

Các ảnh dưới đây được chụp ngày 04/12/2026 từ phiên bản hiện tại của ứng dụng (Streamlit chạy cục bộ, cửa sổ rộng
1 500 px). Tất cả đều dùng ảnh mẫu `multi_shapes_color.png` (320×240, RGB, có GT) với tham số mặc định, trừ khi chú
thích nêu khác.

![Trang Tổng quan](screenshots/01_tong_quan.png)

**Hình 4.1:** Trang Tổng quan. Thanh bên trái gồm hai nhóm điều hướng (*Thực hành*: Tổng quan, K-means, Phân ngưỡng
Otsu, So sánh thuật toán; *Tra cứu & tài liệu*: Thư viện ảnh mẫu, Kiến thức nền tảng, Hướng dẫn) và khối *Ảnh đầu vào*
dùng chung cho mọi trang, có mục *Tiền xử lý ảnh*. Khu vực chính giới thiệu ba chức năng và dẫn nhanh tới từng trang.

![Kết quả K-means](screenshots/02_kmeans_ket_qua.png)

**Hình 4.2:** Kết quả K-means với $K = 5$, đặc trưng RGB, khởi tạo K-means++, seed 0. Ảnh gốc đặt cạnh ảnh mỗi pixel
mang màu tâm cụm. Hàng chỉ số cho thấy thuật toán hội tụ sau 1 vòng với SSE = 0, thời gian 9 ms: ảnh tổng hợp chỉ có
đúng 5 màu phân biệt, K-means++ chọn được 5 tâm trùng 5 màu đó ngay từ đầu, nên bước cập nhật không thay đổi gì.

![Tách nền K-means](screenshots/03_kmeans_tach_nen.png)

**Hình 4.3:** Tab *Tách nền (chọn đối tượng)*. Bốn cụm 0–3 được gợi ý sẵn làm đối tượng (cụm 4 là nền, chiếm phần lớn
viền ảnh). Ba ô hiển thị mask nhị phân, ảnh tách nền trắng và lớp phủ trên ảnh gốc. Đối tượng chiếm 32,90 % pixel; so với
GT đạt IoU = Dice = độ chính xác pixel = 1,0000. Đổi lựa chọn cụm hoặc hậu xử lý hình thái học chỉ tính lại mask, không
chạy lại K-means.

![Thống kê K-means](screenshots/04_kmeans_thong_ke.png)

**Hình 4.4:** Tab *Thống kê*: bảng tâm cụm (R, G, B), số pixel và tỷ lệ của từng cụm, kèm biểu đồ thanh tỷ lệ pixel. Tâm
cụm trùng đúng các màu tô trong ảnh, ví dụ cụm 0 = (40, 90, 210) là hình chữ nhật xanh và cụm 4 = (235, 235, 230) là
nền chiếm 67,1 %. Tổng bốn cụm đối tượng 12,111 + 8,454 + 5,639 + 6,699 = 32,903 % khớp với tỷ lệ đối tượng ở Hình 4.3.

![Histogram Otsu](screenshots/05_otsu_histogram.png)

**Hình 4.5:** Otsu 2 lớp trên `multi_shapes_color.png`: histogram 256 mức có đường ngưỡng $t^* = 148$, đồ thị
$\sigma_B^2(t)$ có **đoạn bằng** từ 111 đến 186 (76 ngưỡng đồng hạng), bảng $\omega_0 = 0{,}262$, $\mu_0 = 95{,}348$,
$\omega_1 = 0{,}738$, $\mu_1 = 229{,}733$, $\eta = 0{,}958$. Đoạn bằng xuất hiện vì giữa hai cụm mức xám không có pixel
nào; quy tắc chọn $\lfloor \bar{t} \rfloor$ đặt ngưỡng ở giữa khoảng trống.

![Multi-Otsu 3 lớp](screenshots/10_multi_otsu.png)

**Hình 4.6:** Chế độ *Multi-Otsu · 3 lớp* trên cùng ảnh: hai ngưỡng $t_1 = 148$, $t_2 = 210$, độ tách $\eta = 0{,}995$,
thời gian 8,19 ms. Lớp 0 và lớp 1 được gợi ý làm đối tượng (32,9 % pixel), lớp 2 là nền sáng. So với Otsu 2 lớp
($\eta = 0{,}958$), ngưỡng thứ hai tách được hình tròn vàng (mức xám gần nền) thành lớp riêng, nên đối tượng thu được
trùng tỷ lệ với K-means ở Hình 4.3.

![So sánh thuật toán](screenshots/06_so_sanh.png)

**Hình 4.7:** Trang So sánh, tab *Đối chiếu mask*: K-means ($K = 3$, RGB) và Otsu ($t^* = 148$) chạy trên cùng ảnh. Ô
“Khác biệt hai mask” tô đúng vùng bất đồng là hình tròn vàng: mức xám của nó nằm trên ngưỡng nên Otsu 2 lớp gộp vào
nền, còn K-means dùng màu nên vẫn tách được.

![Đánh giá định lượng](screenshots/11_so_sanh_danh_gia.png)

**Hình 4.8:** Tab *Đánh giá* của trang So sánh: với GT của ảnh mẫu, K-means đạt IoU = Dice = PA = 1 (FP = FN = 0, 10,22
ms) còn Otsu đạt IoU = 0,7964, Dice = 0,8867, PA = 0,933 (FP = 0, FN = 5 145 pixel, 1,38 ms). Phần *Phân tích ảnh hiện
tại* sinh tự động: 76 ngưỡng đồng hạng, Otsu chọn $t = 148$ theo quy tắc gần phần nguyên của trung bình; hai mask bất
đồng tại 5 145/76 800 pixel (6,70 %).

![Kiến thức Otsu](screenshots/07_kien_thuc_otsu.png)

**Hình 4.9:** Trang *Kiến thức nền tảng*, tab Otsu: công thức, liên hệ với hàm $f(g)$ của giáo trình mục 3.1.6, quy
ước cài đặt (phá hòa, ảnh một mức xám), giả mã và bảng đối chiếu ví dụ 5×6 của giáo trình (trang 32).

![Thư viện ảnh mẫu](screenshots/08_thu_vien.png)

**Hình 4.10:** Thư viện ảnh mẫu: mỗi thẻ có ảnh xem trước, nhãn “Có mask tham chiếu”, mô tả mục đích kiểm thử, mục
*Tham số và kết quả dự kiến* và nút *Dùng ảnh này*.

![Tải xuống](screenshots/09_tai_xuong.png)

**Hình 4.11:** Tab *Tải xuống* của K-means: ảnh phân đoạn, bản đồ nhãn màu, mask nhị phân, ảnh tách nền RGBA (PNG), ma
trận nhãn và bảng thống kê cụm (CSV), thông số và kết quả (JSON), kèm tên và dung lượng từng tệp. Khi ảnh đầu vào đã
bị thu nhỏ, tab có thêm tùy chọn *Thêm PNG kích thước gốc*.

### 4.4 Quy trình sử dụng điển hình

1. Thanh bên: chọn *Ảnh mẫu* hoặc *Tải tệp lên*; điều chỉnh *Tiền xử lý ảnh* nếu cần.
2. Trang **K-means**: đặt tham số → *Chạy K-means* → tab *Tách nền* chọn cụm, đảo vùng hoặc áp hình thái học.
3. Trang **Phân ngưỡng Otsu**: chọn 2 lớp/3 lớp, chế độ, lớp đối tượng → *Chạy Otsu* → xem *Histogram & phương sai*.
4. Trang **So sánh thuật toán**: đánh giá IoU/Dice với GT mẫu hoặc mask tải lên; tải ZIP.

Kịch bản trình diễn chi tiết: [DEMO_SCRIPT.md](DEMO_SCRIPT.md).

---

## Chương 5. Thực nghiệm, kiểm thử và đánh giá

### 5.1 Môi trường và phương pháp đo

| Mục | Giá trị |
|---|---|
| Máy | Windows 10 Pro 10.0.19045, CPU Intel64 Family 6 Model 165 (8 luồng logic) |
| Phần mềm | Python 3.11.7, NumPy 2.4.6, Streamlit 1.66.1 |
| Phạm vi đo thời gian | Từ ảnh đã tiền xử lý tới kết quả trực tiếp của thuật toán (nhãn/ảnh tâm hoặc ảnh nhị phân); **không gồm** đọc tệp, resize/chuyển xám, chọn đối tượng, tách nền, biểu đồ, xuất tệp |
| Thống kê | Trung vị nhiều lần đo (số lần ghi ở từng bảng); các phép đo hiệu năng giới hạn thư viện số học ở 1 luồng |
| Tham số K-means mặc định khi đo | K-means++, seed 0, tol $10^{-4}$, tối đa 100 vòng (trừ khi ghi khác) |

Thời gian chỉ có giá trị so sánh tương đối trên cùng máy và cùng phạm vi đo; không phải bảo đảm cho mọi ảnh/máy.

### 5.2 Kiểm thử tự động

Bộ pytest được chạy lại ngày **04/12/2026** trên mã hiện tại (commit `ee1a3a4`): **653 passed, 0 failed** trong 51,2 s;
`ruff check app.py src scripts tests` đạt. (Bản nghiệm thu 21/11/2026 ghi 616 test; số test tăng do các test hồi quy bổ
sung sau đó.)

**Bảng 5.1: Phân bố test theo tệp**

| Tệp | Số test | Nội dung chính |
|---|---:|---|
| `tests/test_image_io.py` | 164 | PNG/JPEG/BMP, alpha, EXIF, 16 bit, tệp hỏng, giới hạn kích thước, CSV hợp lệ/sai, mask và trimap |
| `tests/test_integration.py` | 131 | Giao diện qua Streamlit `AppTest`: chạy từng trang, đổi tham số, chữ ký đầu vào, tải xuống |
| `tests/test_kmeans.py` | 112 | Ví dụ tính tay, đối chiếu cài đặt duyệt trực tiếp, K-means++, cụm rỗng, giảm K, tái lập seed, tham số sai |
| `tests/test_improvements.py` | 68 | Lab, Multi-Otsu, lọc trung vị và hình thái học so với cài đặt vét cạn |
| `tests/test_otsu.py` | 48 | Ví dụ giáo trình 3.1.6, ngưỡng đồng hạng, ảnh một mức xám, Multi-Otsu so với vét cạn |
| `tests/test_review_regressions.py` | 35 | Hồi quy các lỗi phát hiện qua review |
| `tests/test_workflows.py` | 28 | Luồng đầu–cuối: tải, chạy, xuất, đọc lại |
| `tests/test_preprocessing.py` | 25 | Chuyển xám, thu nhỏ, kiểm tra giá trị |
| `tests/test_code_review.py` | 20 | Quy tắc mã nguồn, gồm `test_no_opencv_or_library_algorithms_imported` |
| `tests/test_metrics.py` | 11 | IoU/Dice/PA, quy ước mask rỗng, trimap |
| `tests/test_postprocessing.py` | 9 | Mask, cutout, gợi ý đối tượng |
| `tests/test_package_submission.py` | 2 | Cấu trúc gói nộp |
| **Tổng** | **653** | |

**Bảng 5.2: Các ca kiểm thử chính** (theo [TEST_CASES.md](TEST_CASES.md))

| ID | Dữ liệu | Kỳ vọng | Kết quả |
|---|---|---|---|
| ALG-01 | Ma trận tính tay `[[0,0,2],[8,10,10]]` | Tâm, SSE, ngưỡng, mask khớp tính tay | PASS |
| ALG-02 | Ảnh xám đồng nhất | K-means giảm K; Otsu báo không hợp lệ, không chia giả | PASS |
| ALG-03 | Đối tượng tối/nền sáng và ngược lại | Chọn đúng cực tính, mask khớp GT | PASS |
| ALG-04 | RGB nhiều màu, xám nhiều mức | Phân cụm đúng không gian đặc trưng đã chọn | PASS |
| ALG-05 | Tương phản thấp có nhiễu | Chạy ổn định, chất lượng đo bằng GT | PASS |
| ALG-06 | K sai, cụm rỗng, seed lặp lại | Từ chối tham số sai, xử lý cụm rỗng, tái lập | PASS |
| DATA-01 | PNG/JPEG/BMP, alpha, EXIF, ảnh lớn | Đọc có kiểm soát, đúng kích thước và pixel | PASS |
| DATA-02 | CSV hợp lệ, rỗng, sai cột, ô không phải số | Đọc đúng hoặc báo lỗi có vị trí | PASS |
| DATA-03 | Ảnh hỏng/sai định dạng | Báo lỗi, không crash | PASS |
| SYS-01 | Chạy, đổi ảnh/tham số, so sánh, tải | Kết quả và tệp thuộc đúng đầu vào và cấu hình | PASS |
| SYS-02 | Tải PNG/CSV/JSON/ZIP | Đọc lại được, khớp kết quả hiển thị | PASS |
| RULE-01 | Quét mã nguồn và phụ thuộc | Không dùng OpenCV hoặc thư viện thay thế K-means/Otsu | PASS |

### 5.3 Nghiệm thu tích hợp trên trình duyệt

Thực hiện ngày 21/11/2026 bằng Playwright trên Chrome 157, khung nhìn 1440×1000, thao tác qua giao diện đang chạy và
lưu tệp do trình duyệt tải xuống; một trình kiểm tra Python mở lại **47 tệp** PNG/CSV/JSON/ZIP để đối chiếu pixel, nhãn,
ngưỡng và metadata ([ACCEPTANCE.md](ACCEPTANCE.md), [stage8_acceptance.json](results/stage8_acceptance.json)).

**Bảng 5.3: Kết quả nghiệm thu**

| ID | Luồng | Trạng thái | Bằng chứng chính |
|---|---|---|---|
| A | Tải `multi_shapes_color.png`, K-means K=5, lưu | PASS | SSE = 0 trên ảnh 5 màu; 7 tệp hợp lệ; chạy lại cho PNG/CSV trùng từng byte |
| B | `circle_black_on_white.png`, Otsu đối tượng tối | PASS | $t^* = 127$; mask trùng GT từng pixel; histogram đủ 256 dòng |
| C | CSV 5×6, cả hai thuật toán, xuất và nhập lại | PASS | Otsu $t^* = 1$; CSV 0/1 nhập lại được |
| D | CSV sai ô, PNG hỏng, CSV rỗng rồi phục hồi | PASS | Báo lỗi “dòng 2, cột 2”; kết quả cũ bị ẩn; phục hồi bình thường |
| E | Multi-Otsu, hậu xử lý, histogram, tải xuống | PASS | Mở 5×5, mask trước/sau; 5 tệp đọc lại được |
| F | So sánh, GT, đổi cực tính, ZIP | PASS | IoU = 1 cho cả hai; ZIP 14 tệp, CRC hợp lệ |
| G | Điều hướng, thư viện, lý thuyết | PASS | Đủ 7 trang, 11 nút *Dùng ảnh này* |
| H | JPEG thật, tiền xử lý, Lab, đảo vùng, hình thái học, PNG kích thước gốc | PASS | Alpha RGBA khớp mask; SHA-256 ảnh nguồn không đổi |
| I | Ràng buộc dữ liệu, lỗi ghi tệp mô phỏng | PASS | Pytest |
| J | Không dùng OpenCV | PASS | 39 tệp Python, 53 gói phụ thuộc được truy vết; không có `cv2` |
| K | Máy chiếu và quyền ghi trên máy trình chiếu | NOT TESTED | Cần kiểm tra trên thiết bị thật |

### 5.4 Bộ dữ liệu

**Ảnh mẫu tổng hợp (11 mẫu, `data/samples.json`)** sinh bằng `scripts/generate_samples.py` với seed cố định:

| ID | Mô tả | GT | Mục đích |
|---|---|:---:|---|
| `circle_black_on_white` | Hình tròn đen trên nền trắng, 256×256 | ✓ | Hai mức thuần, đối tượng tối |
| `bright_rect_on_dark` | Chữ nhật sáng trên nền tối, 256×192 | ✓ | Đối tượng sáng |
| `multi_shapes_color` | 4 hình màu, 320×240 | ✓ | Màu có mức xám gần nền |
| `gray_levels_objects` | 3 khối xám 90/150/215 trên nền 35, 300×200 | ✓ | Nhiều hơn hai mức |
| `noisy_circle` | Hình tròn, nhiễu Gauss σ = 45 + muối tiêu, 256×256 | ✓ | Nhiễu điểm |
| `low_contrast` | Tương phản thấp 150/130, 256×256 | ✓ | Histogram chồng lấn |
| `uniform_gray` | Một mức xám 128, 128×128 | — | Ngoại lệ |
| `rgb_regions` | Cảnh trời/núi/cỏ/hồ/mặt trời, 360×240 | — | Nhiều vùng màu, chọn K |
| `tiny_10x10` | Ảnh 10×10 | ✓ | Minh họa từng bước |
| `csv_rectangle_32x32` | Ma trận CSV 32×32 | ✓ | Đầu vào CSV |
| `textbook_otsu_5x6` | Ma trận ví dụ giáo trình mục 3.1.6 (5 hàng × 6 cột) | — | Đối chiếu giáo trình |

Nghiên cứu chất lượng ngày 19/11/2026 (`scripts/run_quality_study.py`) bổ sung ca tổng hợp `equal_luma_color` (hai màu
RGB có **cùng mức xám**, có GT) và ca `noisy_circle` sau lọc trung vị 3×3.

**Ảnh chụp thật:** 30 ảnh từ bộ **Oxford VGG iSeg** (trimap 0/128/255), chọn và chia tập bằng SHA-256 của tên tệp
**trước khi** đọc ảnh/mask: 6 ảnh *dev*, 24 ảnh *test* giữ riêng. Không dùng GT để chỉnh $K$ hay chọn đối tượng.

### 5.5 Kết quả trên ảnh mẫu tổng hợp

**Bảng 5.4: K-means (K theo gợi ý của mẫu) và Otsu trên 11 mẫu** — đo ngày 04/12/2026 trên mã hiện tại, trung vị 5 lần
([experiment_results.md](results/experiment_results.md)). “đảo” = đối tượng là lớp tối ($\le t^*$).

| Mẫu | Kích thước | K | Vòng | K-means (ms) | $t^*$ | Otsu (ms) | IoU K-means | IoU Otsu | Dice K-means | Dice Otsu |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| Hình tròn đen / nền trắng | 256×256 | 2 xám | 1 | 1,5 | 127 đảo | 0,62 | 1,0000 | 1,0000 | 1,0000 | 1,0000 |
| Chữ nhật sáng / nền tối | 256×192 | 2 xám | 1 | 0,8 | 124 | 0,48 | 1,0000 | 1,0000 | 1,0000 | 1,0000 |
| Nhiều hình màu (RGB) | 320×240 | 5 RGB | 1 | 6,7 | 148 đảo | 1,04 | 1,0000 | **0,7964** | 1,0000 | **0,8867** |
| Ảnh xám nhiều mức | 300×200 | 4 xám | 1 | 1,1 | 119 | 0,47 | 1,0000 | **0,6667** | 1,0000 | **0,8000** |
| Hình tròn nhiễu | 256×256 | 2 xám | 3 | 1,3 | 126 đảo | 0,41 | 0,8397 | 0,8397 | 0,9129 | 0,9129 |
| Tương phản thấp | 256×256 | 2 xám | 6 | 1,7 | 139 | 0,50 | 0,9532 | 0,9532 | 0,9761 | 0,9761 |
| Ảnh một màu | 128×128 | 1 xám (yêu cầu 2) | 1 | 0,6 | 128 (không hợp lệ) | 0,16 | — | — | — | — |
| Cảnh RGB nhiều vùng | 360×240 | 6 RGB | 8 | 30,5 | 139 đảo | 0,79 | — | — | — | — |
| Ảnh 10×10 | 10×10 | 2 xám | 2 | 0,4 | 125 | 0,19 | 1,0000 | 1,0000 | 1,0000 | 1,0000 |
| CSV 32×32 | 32×32 | 2 xám | 2 | 0,4 | 119 | 0,26 | 1,0000 | 1,0000 | 1,0000 | 1,0000 |
| Ví dụ giáo trình 3.1.6 | 6×5 | 2 xám | 2 | 0,6 | 1 đảo | 0,15 | — | — | — | — |

“—”: không có GT nên không tính. So với lần đo 05/11/2026, mọi giá trị **K, số vòng, $t^*$, IoU, Dice** trùng khớp hoàn
toàn; chỉ thời gian thay đổi trong phạm vi dao động đo.

**Phân tích Bảng 5.4:**

1. **Ảnh hai mức tách biệt** (tròn, chữ nhật, 10×10, CSV): cả hai đạt IoU = 1. Otsu nhanh hơn K-means khoảng 1,5–2,5 lần
   ngay cả khi K-means chỉ cần 1 vòng, do Otsu chỉ quét histogram còn K-means có thêm bước gom pixel và khởi tạo.
2. **Nhiều đối tượng khác màu/khác mức xám**: K-means với $K$ phù hợp đạt IoU = 1, Otsu chỉ 0,7964 và 0,6667 vì giới hạn
   2 lớp. Đây là ưu điểm rõ nhất của K-means (Hình 5.1, 5.2).
3. **Nhiễu**: cả hai cùng IoU 0,8397 — do đều không dùng thông tin lân cận (Hình 5.3, xử lý ở mục 5.7).
4. **Tương phản thấp**: $\eta = 0{,}778$, thấp nhất trong các mẫu có GT; hai mode histogram chồng lấn do nhiễu nên mọi
   ngưỡng toàn cục đều phân sai một phần pixel (IoU 0,9532).
5. **Ảnh một màu**: K-means tự giảm $K$ từ 2 xuống 1, Otsu trả `valid = False`; cả hai cảnh báo thay vì bịa kết quả.
6. **Ví dụ giáo trình**: $t^* = 1$ trùng $\theta = 1$ của giáo trình.
7. **Gợi ý đối tượng theo viền/trung tâm** chọn đúng cụm/lớp trên cả 8 mẫu có GT; IoU < 1 ở ảnh nhiễu và tương phản
   thấp là do pixel bị phân sai, không phải do chọn nhầm lớp.

![Nhiều hình màu khác nhau](figures/multi_shapes_color.png)

**Hình 5.1:** `multi_shapes_color` — từ trái: ảnh gốc, ảnh tâm cụm K-means ($K = 5$, RGB), mask K-means, ảnh nhị phân
Otsu ($t^* = 148$), mask Otsu. Hình tròn vàng có độ chói BT.601 ≈ 187, cùng phía ngưỡng với nền (≈ 234) nên Otsu gộp vào
nền (5 145 pixel FN). K-means dùng 3 kênh màu nên tách được.

![Ảnh xám nhiều mức](figures/gray_levels_objects.png)

**Hình 5.2:** `gray_levels_objects` — nền 35 và ba khối 90/150/215. Otsu đặt $t^* = 119$ nên khối 90 bị gộp với nền
(IoU 0,6667); K-means $K = 4$ cho mỗi mức một cụm (IoU 1). Multi-Otsu giải quyết ca này (mục 5.7.2).

![Hình tròn có nhiễu](figures/noisy_circle.png)

**Hình 5.3:** `noisy_circle` — các đốm muối tiêu xuất hiện nguyên vẹn trong mask của **cả hai** phương pháp, minh họa giới
hạn chung của phân đoạn theo từng pixel.

![Tương phản thấp](figures/low_contrast.png)

**Hình 5.4:** `low_contrast` — đối tượng 150 trên nền 130 cộng nhiễu: biên mask răng cưa vì phân bố hai lớp chồng lấn.

![Cảnh RGB nhiều vùng](figures/rgb_regions.png)

**Hình 5.5:** `rgb_regions` với $K = 6$ (RGB) — trời có gradient nên bị K-means tách thành hai cụm; cụm “trời dưới” nằm
nhiều ở trung tâm hơn ở viền nên heuristic coi là đối tượng, gây mask lốm đốm phía trên. Ví dụ này cho thấy **K-means
phân cụm đúng theo màu nhưng “đối tượng” là khái niệm ngữ nghĩa** mà heuristic không nắm được.

![Ví dụ giáo trình](figures/textbook_otsu_5x6.png)

**Hình 5.6:** Ma trận ví dụ giáo trình mục 3.1.6: $t^* = 1$; K-means $K = 2$ cho cùng phân hoạch với Otsu.

![Ảnh một màu](figures/uniform_gray.png)

**Hình 5.7:** Ảnh một mức xám: không có ngưỡng hợp lệ, mask tự động rỗng.

#### 5.5.1 Ảnh hưởng của $K$

**Bảng 5.5: Chất lượng trung bình theo $K$ trên 9 ca tổng hợp có GT** (nghiên cứu 19/11/2026, K-means++ seed 0, trung vị
3 lần đo; nguồn `outputs/quality-study-20261119/runs.csv`)

| Phương pháp | IoU trung bình | Dice trung bình | Trung vị thời gian (12 ca, ms) |
|---|---:|---:|---:|
| K-means $K = 2$ | 0,9173 | 0,9528 | 1,174 |
| K-means $K = 3$ | **0,9793** | **0,9888** | 1,117 |
| K-means $K = 5$ | 0,9763 | 0,9873 | 1,143 |
| Otsu | 0,8062 | 0,8417 | 0,394 |

![Chất lượng theo K](figures/study_quality_by_k.png)

**Hình 5.8:** IoU/Dice theo phương pháp và $K$; mỗi chấm là một ảnh, hình thoi là trung bình. Hàng trên: 9 ca tổng hợp;
hàng dưới: 24 ảnh chụp thật (mục 5.6).

**Phân tích.** Trên ảnh tổng hợp, tăng $K$ từ 2 lên 3 cải thiện rõ (0,9173 → 0,9793) vì các ảnh nhiều vùng cần hơn 2 cụm;
$K = 5$ gần như không thêm gì (0,9763), thậm chí giảm nhẹ ở `low_contrast` (IoU 0,9446 với $K = 5$ so với 0,9734 với
$K = 3$) vì cụm thừa chia nhỏ phần nhiễu của đối tượng. Điểm đáng chú ý là chấm IoU = 0 của Otsu: ca `equal_luma_color`
có hai màu cùng mức xám nên Otsu không có ngưỡng hợp lệ, trong khi K-means RGB đạt IoU = 1 với mọi $K$.

Trên 7 ảnh xám có GT, K-means $K = 2$ cho IoU **trùng** Otsu (tròn, chữ nhật, xám nhiều mức, nhiễu, tương phản thấp,
10×10, CSV), xác nhận thực nghiệm lập luận ở mục 2.4.4.

**Bảng 5.6: SSE theo $K$ trên `rgb_regions`** (RGB, K-means++, seed 0; đo 04/12/2026, trung vị 3 lần)

| $K$ | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SSE ($\times 10^6$) | 235,78 | 133,73 | 103,02 | **11,01** | 6,51 | 3,80 | 2,88 |
| Số vòng | 3 | 4 | 2 | 2 | 8 | 8 | 19 |
| Thời gian (ms) | 12,6 | 16,5 | 14,1 | 14,5 | 30,0 | 33,2 | 71,0 |

SSE giảm mạnh nhất từ $K = 4$ sang $K = 5$ (giảm 89%), sau đó giảm chậm: “khuỷu” rõ ở $K = 5$, đúng bằng số vùng màu
chính (trời, núi, cỏ, hồ, mặt trời). Đồng thời số vòng và thời gian tăng nhanh khi $K$ vượt số vùng thực (19 vòng ở
$K = 8$), vì các tâm thừa phải “tranh nhau” chia một vùng đồng nhất.

#### 5.5.2 Liên hệ hiển thị nhiều mẫu

Các hình minh họa còn lại cho mọi mẫu nằm trong `docs/figures/` (`bright_rect_on_dark.png`, `circle_black_on_white.png`,
`tiny_10x10.png`, `csv_rectangle_32x32.png`) và đều cho mask trùng GT.

### 5.6 Kết quả trên ảnh chụp thật (Oxford VGG iSeg)

**Bảng 5.7: Trung bình trên 24 ảnh test** (nghiên cứu 19/11/2026; RGB, K-means++ seed 0, cạnh dài ≤ 800 px, đối tượng
chọn tự động; bỏ pixel trimap 128)

| Phương pháp | IoU trung bình | Dice trung bình | Trung vị thời gian (ms) |
|---|---:|---:|---:|
| K-means $K = 2$ | **0,2464** | 0,3453 | 59,6 |
| K-means $K = 3$ | 0,2457 | **0,3511** | 102,6 |
| K-means $K = 5$ | 0,2397 | 0,3406 | 275,2 |
| Otsu | 0,2357 | 0,3332 | **1,24** |

Kết quả $K = 5$ và Otsu trùng với bảng đánh giá độc lập trong [cr_real_images.md](results/cr_real_images.md)
(IoU 0,2397 / 0,2357; Dice 0,3406 / 0,3332). Trên 6 ảnh *dev*, K-means $K = 5$ đạt IoU 0,1959 và Otsu 0,2175.

**Phân tích.** Trên ảnh thật, chênh lệch giữa các phương pháp (≤ 0,011 IoU) **nhỏ hơn nhiều** độ phân tán giữa các ảnh
(IoU từ 0,0017 tới 0,8358). Nguyên nhân chính không nằm ở thuật toán phân cụm hay phân ngưỡng mà ở hai giả thiết bị vi
phạm: (i) đối tượng không đồng nhất về màu/độ sáng và nền có vùng cùng màu với đối tượng; (ii) heuristic viền/trung tâm
chọn sai lớp. Trong khi đó, thời gian K-means tăng gần tuyến tính theo $K$ và chậm hơn Otsu 48–222 lần.

![Ví dụ ảnh thật thành công](figures/study_photo_153077.png)

**Hình 5.9:** Ảnh `153077` (481×321): người mặc đồ bơi trên nền tối. Histogram có một mode tối lớn nên Otsu ($t^* = 95$)
tách được thân người (IoU 0,5557) nhưng lẫn quần jeans phía sau. K-means $K = 5$ tách màu da khỏi màu xanh của quần, loại bớt
phần lớn vùng quần jeans và đạt IoU 0,7002 — ví dụ tốt nhất cho lợi ích của đặc trưng màu.

![Ví dụ ảnh thật thất bại](figures/study_photo_boat_2007_000837.png)

**Hình 5.10:** Ảnh `boat_2007_000837`: chiếc thuyền chỉ chiếm 1,4% ảnh, ảnh có **khung viền tối**. Vì viền tối, heuristic
coi lớp tối là nền và chọn lớp sáng (trời, mặt nước) làm đối tượng: IoU chỉ 0,0019 (Otsu) và 0,0017–0,0040 (K-means).
Thuyền rơi vào lớp tối cùng khung viền và dải đất, nên lỗi chủ yếu nằm ở bước chọn đối tượng chứ không ở bản thân
phép phân ngưỡng/phân cụm.

**Độ bền theo độ sáng.** Biến thể giảm sáng có kiểm soát (gain 0,5) trên 24 ảnh test cho IoU trung bình K-means 0,2413
và Otsu 0,2360 — gần như không đổi so với gain 1 (0,2397 / 0,2357), vì phép nhân tuyến tính bảo toàn thứ tự mức xám
(Otsu) và tỉ lệ khoảng cách màu (K-means). Thời gian K-means giảm (trung vị 340,9 → 136,8 ms) vì ảnh tối có ít màu phân
biệt $U$ hơn.

### 5.7 Ảnh hưởng của tiền xử lý, hậu xử lý và Multi-Otsu

Đo ngày 04/12/2026 trên mã hiện tại bằng `scripts/check_pre_post_processing.py`
([pre_post_processing.md](results/pre_post_processing.md)).

#### 5.7.1 Lọc trung vị và hình thái học trên ảnh nhiễu

**Bảng 5.8: Otsu trên `noisy_circle`** (đối tượng chọn tự động)

| Tiền xử lý | Hậu xử lý | $t^*$ | IoU | Dice | FP | FN |
|---|---|---:|---:|---:|---:|---:|
| không | không | 126 | 0,8397 | 0,9129 | 1 748 | 375 |
| không | mở 3×3 | 126 | 0,9519 | 0,9754 | 6 | 547 |
| không | mở 5×5 | 126 | 0,8808 | 0,9366 | 3 | 1 368 |
| không | đóng 3×3 | 126 | 0,8336 | 0,9092 | 2 291 | 4 |
| không | đóng 5×5 | 126 | 0,6962 | 0,8209 | 5 013 | 3 |
| không | mở rồi đóng 3×3 | 126 | 0,9901 | 0,9950 | 6 | 108 |
| không | mở rồi đóng 5×5 | 126 | 0,9517 | 0,9753 | 3 | 552 |
| **trung vị 3×3** | không | 120 | **0,9976** | **0,9988** | 14 | 14 |
| trung vị 5×5 | không | 128 | 0,9957 | 0,9979 | 21 | 28 |

![Hình tròn nhiễu sau lọc trung vị](figures/study_noisy_circle_median3.png)

**Hình 5.11:** `noisy_circle` sau lọc trung vị 3×3: histogram trở thành hai mode gọn, các đốm muối tiêu biến mất khỏi
mask của cả hai phương pháp (IoU 0,9976, chỉ 14 FP và 14 FN).

**Phân tích.**

- **Lọc trung vị trước phân đoạn** hiệu quả nhất (IoU 0,8397 → 0,9976): nó tác động lên ảnh *trước khi* histogram
  được tạo, nên chính ngưỡng $t^*$ cũng tốt hơn (126 → 120).
- **Mở** xóa các đốm nền lọt vào đối tượng (FP 1 748 → 6) nhưng làm mòn biên (FN tăng); **đóng** làm ngược lại và trên
  ảnh này *giảm* IoU vì nó lấp thêm vùng nền. Thứ tự **mở rồi đóng 3×3** cân bằng hai loại lỗi (IoU 0,9901).
- Phần tử cấu trúc **lớn hơn không tốt hơn**: 5×5 làm mất chi tiết biên nhiều hơn số nhiễu nó xóa thêm. Cần chọn kích
  thước nhỏ hơn đối tượng cần giữ.

#### 5.7.2 Multi-Otsu trên ảnh nhiều mức xám

**Bảng 5.9: `gray_levels_objects`**

| Phương pháp | Ngưỡng / $K$ | Lớp đối tượng | IoU | Dice |
|---|---|---|---:|---:|
| Otsu 2 lớp | $t^* = 119$ | sáng | 0,6667 | 0,8000 |
| **Multi-Otsu 3 lớp** | $(t_1, t_2) = (62, 182)$, $\eta = 0{,}9471$ | {1, 2} | **1,0000** | **1,0000** |
| K-means xám | $K = 2$ | {1} | 0,6667 | 0,8000 |
| K-means xám | $K = 3$ | {1, 2} | 1,0000 | 1,0000 |

Multi-Otsu đặt $t_1 = 62$ giữa nền 35 và khối 90, nên khối tối nhất không còn bị gộp vào nền. Kết quả trùng K-means
$K = 3$ — lại một minh chứng cho tương đương giữa K-means trên ảnh xám và Otsu (nhiều ngưỡng) khi K-means đạt tối ưu
toàn cục.

### 5.8 Độ ổn định theo seed và cách khởi tạo

**Bảng 5.10: SSE theo seed trên `rgb_regions`** ($K = 6$, khởi tạo **ngẫu nhiên**; đo 04/12/2026, trùng lần đo 05/11)

| Seed | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| SSE | 6 507 252 | **70 408 242** | 6 507 222 | 6 507 252 | 10 995 052 |
| Số vòng | 10 | 20 | 8 | 7 | 37 |

Seed 1 kẹt ở cực tiểu địa phương có SSE gấp **10,8 lần** nghiệm tốt nhất; seed 4 kém 1,7 lần và cần 37 vòng.

![Ảnh hưởng của seed](figures/study_seed_stability.png)

**Hình 5.12:** Khảo sát seed 0–4 trên 6 ảnh (`banana1`, `boat_2007_000837`, `low_contrast`, `multi_shapes_color`,
`noisy_circle`, `rgb_regions`) với cả hai cách khởi tạo. Trái: IoU thấp nhất giữa mask của seed bất kỳ và seed 0
(1 = mask không đổi). Phải: độ dao động IoU so với GT (lớn nhất − nhỏ nhất).

**Phân tích (số liệu từ `runs.csv`, pha `seed`):**

- Với $K = 2$, mask gần như không phụ thuộc seed trên 5/6 ảnh; ngoại lệ là `multi_shapes_color` (IoU giữa các seed thấp
  tới 0,4283, IoU với GT dao động 0,6319–0,7964), vì có hai cách chia 5 màu thành 2 nhóm với SSE gần nhau.
- Với $K$ **lớn hơn số vùng thực**, độ bất định tăng: `rgb_regions` $K = 5$ khởi tạo ngẫu nhiên có SSE dao động
  $1{,}1 \times 10^7$ – $1{,}25 \times 10^8$ (mask thấp nhất chỉ trùng 0,3810), trong khi **K-means++** thu hẹp còn
  $1{,}1 \times 10^7$ – $3{,}72 \times 10^7$. Trên `low_contrast` $K = 5$, IoU với GT dao động 0,8652–0,9734.
- K-means++ không loại bỏ hoàn toàn phụ thuộc khởi tạo nhưng giảm rủi ro rơi vào nghiệm rất kém; vì vậy hệ thống chọn
  K-means++ làm mặc định và **lưu seed** trong JSON để tái lập.
- Otsu **không có** khái niệm seed: cùng ảnh luôn cho cùng $t^*$.

### 5.9 Hiệu năng và bộ nhớ

#### 5.9.1 Thời gian trên cùng bộ ảnh

![Thời gian thực thi](figures/study_runtime_by_method.png)

**Hình 5.13:** Thời gian lõi thuật toán (trục log) trên 12 ca tổng hợp và 24 ảnh thật. Trên ảnh thật, trung vị Otsu
1,24 ms so với K-means 59,6 / 102,6 / 275,2 ms ($K = 2/3/5$). Khoảng cách hai bậc độ lớn đến từ việc Otsu chỉ làm việc trên
histogram 256 phần tử sau một lượt $O(N)$, còn K-means lặp $T$ vòng trên $U$ màu phân biệt (ảnh thật có $U$ lớn).

#### 5.9.2 Tối ưu hiệu năng ngày 19/11/2026

Ảnh ngẫu nhiên `uint8` (seed dữ liệu 42), K-means $K = 4$, K-means++, seed 0, **cố định 8 vòng**; trung vị 3 lần, mỗi lần
một tiến trình mới, 1 luồng BLAS; bộ nhớ là đỉnh working set của cả tiến trình
(`outputs/performance-20261119/comparison.csv`). Phần trăm = (trước − sau)/trước.

**Bảng 5.11: Trước và sau tối ưu**

| Phương pháp | Kích thước | Trước (ms) | Sau (ms) | Giảm thời gian | Đỉnh bộ nhớ trước → sau (MiB) | Giảm bộ nhớ | Kết quả trùng |
|---|---|---:|---:|---:|---:|---:|:---:|
| K-means RGB | 256×256 | 121,5 | 60,8 | 50,0% | 41,4 → 37,3 | 10,0% | ✓ |
| K-means RGB | 512×512 | 399,1 | 238,3 | 40,3% | 66,4 → 51,3 | 22,6% | ✓ |
| K-means RGB | 1024×1024 | 1 997,2 | 1 028,6 | 48,5% | 166,8 → 107,5 | 35,6% | ✓ |
| K-means RGB | 1920×1080 | 3 381,0 | 1 646,8 | 51,3% | 291,9 → 178,7 | 38,8% | ✓ |
| K-means RGB | 3840×2160 | 13 097,6 | 6 393,1 | 51,2% | 918,6 → 541,8 | 41,0% | ✓ |
| K-means xám | 1024×1024 | 13,9 | 12,3 | 12,0% | 40,6 → 37,9 | 6,6% | ✓ |
| K-means xám | 1920×1080 | 26,6 | 22,1 | 16,8% | 49,4 → 44,9 | 9,1% | ✓ |
| K-means xám | 3840×2160 | 100,4 | 91,7 | 8,6% | 102,8 → 86,3 | 16,0% | ✓ |
| Otsu | 1024×1024 | 5,0 | 3,9 | 22,1% | 39,1 → 32,2 | 17,6% | ✓ |
| Otsu | 1920×1080 | 10,3 | 7,2 | 30,2% | 47,8 → 34,4 | 28,0% | ✓ |
| Otsu | 3840×2160 | 40,5 | 27,6 | 31,9% | 101,2 → 46,1 | 54,5% | ✓ |

Các kích thước nhỏ của K-means xám và Otsu (256², 512²) dao động trong khoảng −5% đến +15%, chưa đủ để kết luận.
“Kết quả trùng” nghĩa là SHA-256 của đầu ra trước và sau tối ưu bằng nhau.

**Phân tích.**

- **K-means RGB giảm khoảng một nửa thời gian** ở mọi kích thước ≥ 1 MP và **41% đỉnh bộ nhớ** ở 4K. Nguyên nhân: tái sử
  dụng mảng nhãn và khoảng cách qua các vòng Lloyd, giữ nhãn nội bộ ở `intp` để `np.bincount` dùng trực tiếp, đóng gói
  chỉ số ngược RGB bằng `int32` và giải mã kênh bằng dịch bit thay cho chia/lấy dư.
- **Otsu giảm 54,5% bộ nhớ ở 4K** nhờ tính histogram theo khối (không tạo bản sao `intp` của cả ảnh) và ghi ảnh nhị phân
  tại chỗ.
- Ảnh ngẫu nhiên là trường hợp **xấu nhất** cho K-means ($U$ gần $N$, mọi màu khác nhau). Ảnh xám chỉ có $U \le 256$
  nên K-means xám 4K vẫn chỉ ~92 ms — chậm hơn Otsu (27,6 ms) khoảng 3 lần chứ không phải hàng trăm lần như với RGB.
- *Lưu ý tính hiện hành:* sau lần đo này, commit `ee1a3a4` (01/12/2026) bổ sung kiểm tra số học trong `kmeans.py` và
  `otsu.py`. Nhánh tính mới (tổng bù `math.fsum`) chỉ kích hoạt khi tích $w \cdot x$ có cả giá trị âm và dương (đặc trưng
  Lab), nên không áp dụng cho các ca xám/RGB trong bảng; tuy vậy bảng chưa được đo lại trên bản mã hiện tại.

#### 5.9.3 Thời gian theo kích thước ảnh và bộ nhớ trong ứng dụng

**Bảng 5.12: Ảnh RGB ngẫu nhiên, K-means $K = 4$, tối đa 20 vòng** (đo 04/12/2026, trung vị 3 lần)

| Cạnh | Số pixel | K-means (ms) | Vòng | Hội tụ | Otsu (ms) |
|---:|---:|---:|---:|:---:|---:|
| 128 | 16 384 | 39,6 | 20 | Chưa | 0,21 |
| 256 | 65 536 | 204,0 | 20 | Chưa | 0,44 |
| 512 | 262 144 | 694,0 | 20 | Chưa | 1,34 |
| 1024 | 1 048 576 | 2 440,8 | 20 | Chưa | 7,35 |

Thời gian cả hai tăng xấp xỉ tuyến tính theo số pixel (Otsu ×35 khi số pixel ×64; K-means ×62). Trên ảnh ngẫu nhiên
K-means không hội tụ trong 20 vòng — đây là lý do giao diện mặc định giới hạn cạnh dài 800 px.

**Bảng 5.13: Đỉnh bộ nhớ tiến trình** (nghiên cứu 19/11/2026, `outputs/quality-study-20261119/memory/`)

| Ca | Kích thước | Phương pháp | Thời gian (ms) | Bộ nhớ tăng thêm (MiB) |
|---|---|---|---:|---:|
| `cat_2008_001885` (ảnh thật) | 500×375 | K-means $K = 5$ | 178,9 | 1,2 |
| | | Otsu | 1,4 | 0,0 |
| Ảnh RGB tổng hợp kiểm tra tải (`stress_rgb_800`) | 800×800 | K-means $K = 5$, tối đa 20 vòng | 2 219,6 | 54,7 |
| | | Otsu | 3,6 | 0,0 |

Ở kích thước mặc định của giao diện (800 px), K-means trường hợp xấu cần thêm khoảng 55 MiB, hoàn toàn chấp nhận được trên
máy phổ thông; Otsu gần như không cấp phát thêm ngoài ảnh kết quả.

**Trên giao diện:** Chrome headless tải PNG 1024×1024, K-means RGB $K = 4$, tối đa 8 vòng: ứng dụng báo 958 ms, từ lúc bấm
tới khi kết quả hiện là 1 563 ms, không có lỗi `stException` ([PERFORMANCE.md](PERFORMANCE.md)).

### 5.10 So sánh tổng hợp K-means và Otsu

**Bảng 5.14: So sánh đa tiêu chí**

| Tiêu chí | K-means | Otsu (2 lớp / 3 lớp) |
|---|---|---|
| Nguyên lý | Cực tiểu SSE trong không gian đặc trưng, lặp Lloyd | Cực đại $\sigma_B^2$ trên histogram, duyệt toàn bộ ngưỡng |
| Loại tối ưu | Cục bộ, phụ thuộc khởi tạo | Toàn cục, tất định |
| Siêu tham số | $K$, đặc trưng, khởi tạo, seed, tol, max_iter | Không (2 lớp); số lớp cố định 3 (Multi-Otsu) |
| Dữ liệu dùng | Xám, RGB hoặc Lab ($D = 1$ hoặc 3) | Chỉ histogram mức xám |
| Ảnh màu | Tận dụng được thông tin màu (IoU 1 so với 0 ở `equal_luma_color`) | Mất thông tin khi chuyển xám |
| Số vùng | Tùy ý | 2 hoặc 3 |
| Độ phức tạp | $O(N \log N + T U K D)$ | $O(N + L)$; $O(N + L^2)$ với 3 lớp |
| Tốc độ đo được (ảnh thật ≤ 800 px) | 59,6–275,2 ms | 1,24 ms |
| Chất lượng ảnh tổng hợp (9 ca GT) | IoU 0,9173 ($K = 2$) – 0,9793 ($K = 3$) | IoU 0,8062 |
| Chất lượng ảnh thật (24 ca) | IoU 0,2397–0,2464 | IoU 0,2357 |
| Nhiễu điểm | Nhạy (không dùng lân cận) | Nhạy (không dùng lân cận) |
| Điểm mạnh | Nhiều vùng, màu, linh hoạt | Nhanh, không tham số, tái lập tuyệt đối, có cơ sở thống kê rõ |
| Điểm yếu | Phải chọn $K$; phụ thuộc seed; chậm với ảnh nhiều màu; không biết cụm nào là đối tượng | Chỉ 2–3 lớp; cần histogram có mode tách biệt; kém với tương phản thấp, đối tượng nhỏ, chiếu sáng không đều |
| Nên dùng khi | Đối tượng khác nền về **màu**; ảnh nhiều vùng; cần lượng tử hóa màu | Ảnh xám/tài liệu/vật thể tương phản rõ; cần tốc độ, thời gian thực; tiền xử lý nhanh |

**Nhận xét chung.** Trên ảnh có cấu trúc rõ, K-means vượt trội khi số vùng hoặc thông tin màu vượt quá khả năng của một
ngưỡng xám; ngược lại, Otsu đạt cùng chất lượng với chi phí thấp hơn hai bậc độ lớn. Trên ảnh chụp thật, cả hai đều bị
giới hạn bởi bản chất *không giám sát, không ngữ nghĩa*: chúng chia ảnh theo màu/độ sáng, còn “đối tượng” là khái niệm
ngữ nghĩa — thể hiện qua IoU trung bình chỉ khoảng 0,24 và chênh lệch giữa hai phương pháp nhỏ hơn nhiều so với chênh
lệch giữa các ảnh.

---

## Chương 6. Kết luận và hướng phát triển

### 6.1 Kết quả đạt được

- Tự cài đặt hoàn chỉnh bằng NumPy: **K-means** (Lloyd có trọng số trên giá trị phân biệt, K-means++, xử lý cụm rỗng,
  ba không gian đặc trưng xám/RGB/Lab) và **Otsu** (2 lớp có quy tắc đồng hạng và so sánh chính xác bằng số hữu tỉ;
  Multi-Otsu 3 lớp vét cạn $O(L^2)$); kèm lọc trung vị và hình thái học tự cài đặt.
- Chứng minh và kiểm chứng số liệu rằng hàm $f(g)$ ở giáo trình mục 3.1.6 chính là tiêu chí Otsu ($t^* = \theta = 1$).
- Ứng dụng 7 trang: tải ảnh/CSV có kiểm tra chặt, xem trực quan, tách nền, so sánh, đánh giá bằng GT và xuất
  PNG/CSV/JSON/ZIP, kể cả ảnh kích thước gốc.
- **653 test tự động PASS**, nghiệm thu trình duyệt A–H PASS, kiểm tra tự động không dùng OpenCV.
- Đánh giá định lượng trên 12 ca tổng hợp và 24 ảnh thật; tối ưu giúp K-means RGB nhanh gấp khoảng 2 lần và giảm 41%
  bộ nhớ ở 4K mà kết quả không đổi.

### 6.2 Hạn chế

- **Chưa dùng thông tin không gian** trong bản thân thuật toán: nhạy nhiễu điểm nếu không bật lọc trung vị/hình thái học.
- **Chọn đối tượng bằng heuristic** viền/trung tâm: sai khi ảnh có khung viền, đối tượng nhỏ hoặc lệch mép
  (Hình 5.10) — là nguyên nhân chính của IoU thấp trên ảnh thật.
- **Otsu toàn cục** không xử lý được chiếu sáng không đều; chỉ hỗ trợ 2 hoặc 3 lớp.
- **K-means** cần người dùng chọn $K$, kết quả phụ thuộc seed khi $K$ lớn hơn số vùng thực; chậm với ảnh nhiều màu
  (2,44 s cho ảnh RGB ngẫu nhiên 1024², 20 vòng).
- Xử lý **đồng bộ** trong phiên Streamlit: ảnh lớn khiến giao diện chờ; chưa đo nhiều phiên đồng thời và cạnh 2048 px.
- Đánh giá trên ảnh thật dừng ở 24 ảnh test của một bộ dữ liệu; ca K (máy chiếu, quyền ghi) chưa kiểm tra.

### 6.3 Hướng phát triển

1. **Thêm thông tin không gian:** đưa tọa độ $(x, y)$ có trọng số vào vector đặc trưng K-means; hoặc làm mịn nhãn bằng
   trường ngẫu nhiên Markov.
2. **Otsu cục bộ / thích nghi** theo khối cho ảnh chiếu sáng không đều (gợi ý trang 68 của giáo trình); Multi-Otsu tổng
   quát $M$ lớp bằng quy hoạch động.
3. **Chọn $K$ tự động** bằng phương pháp khuỷu hoặc chỉ số silhouette; chạy nhiều seed và giữ nghiệm có SSE nhỏ nhất.
4. **Cải thiện chọn đối tượng:** cho phép người dùng chấm điểm/khoanh vùng gợi ý; dùng thành phần liên thông lớn nhất ở
   trung tâm.
5. **Hiệu năng:** Mini-batch K-means hoặc lấy mẫu màu cho ảnh lớn; chạy nền không chặn giao diện.
6. **So sánh thêm** với các phương pháp chọn ngưỡng của giáo trình (đẳng liệu 5.2.1, tam giác 5.2.3).

---

## Tài liệu tham khảo

**Tài liệu của học phần:**

1. Đỗ Năng Toàn, *Bài giảng môn học Xử lý ảnh*, Học viện Công nghệ Bưu chính Viễn thông, Hà Nội, 06/2010 — các mục 2.6,
   3.1.1, 3.1.3, 3.1.6, 4.2.1, Chương 5 (5.1–5.3), 6.2.4.2, Chương 7.
2. Nguyễn Xuân Đức, *Slide học phần Xử lý ảnh INT13146* — đề bài tập lớn, Đề tài 3.

**Tài liệu bổ sung:**

3. N. Otsu, “A Threshold Selection Method from Gray-Level Histograms,” *IEEE Transactions on Systems, Man, and
   Cybernetics*, vol. 9, no. 1, pp. 62–66, 1979.
4. J. MacQueen, “Some Methods for Classification and Analysis of Multivariate Observations,” *Proc. 5th Berkeley
   Symposium on Mathematical Statistics and Probability*, vol. 1, pp. 281–297, 1967.
5. S. P. Lloyd, “Least Squares Quantization in PCM,” *IEEE Transactions on Information Theory*, vol. 28, no. 2,
   pp. 129–137, 1982.
6. D. Arthur, S. Vassilvitskii, “k-means++: The Advantages of Careful Seeding,” *Proc. 18th Annual ACM-SIAM Symposium on
   Discrete Algorithms (SODA)*, pp. 1027–1035, 2007.
7. P.-S. Liao, T.-S. Chen, P.-C. Chung, “A Fast Algorithm for Multilevel Thresholding,” *Journal of Information Science
   and Engineering*, vol. 17, no. 5, pp. 713–727, 2001.
8. R. C. Gonzalez, R. E. Woods, *Digital Image Processing*, 4th ed., Pearson, 2018 — các chương về phân ngưỡng, phân cụm,
   lọc không gian và hình thái học.
9. ITU-R Recommendation BT.601 — trọng số độ chói 0,299; 0,587; 0,114.
10. CIE 15:2004, *Colorimetry*; IEC 61966-2-1:1999 (sRGB) — công thức chuyển đổi sRGB ↔ CIE $L^*a^*b^*$.
11. V. Gulshan, C. Rother, A. Criminisi, A. Blake, A. Zisserman, “Geodesic Star Convexity for Interactive Image
    Segmentation,” *Proc. IEEE CVPR*, 2010 — bộ dữ liệu Oxford VGG iSeg, https://www.robots.ox.ac.uk/~vgg/data/iseg/.

---

## Phụ lục

### Phụ lục A. Danh mục mã nguồn chính

| Đường dẫn | Nội dung |
|---|---|
| [`app.py`](../app.py) | Điểm khởi chạy Streamlit, khai báo 7 trang |
| [`src/algorithms/kmeans.py`](../src/algorithms/kmeans.py) | K-means tự cài đặt |
| [`src/algorithms/otsu.py`](../src/algorithms/otsu.py) | Otsu 2 lớp và Multi-Otsu 3 lớp |
| [`src/processing/preprocessing.py`](../src/processing/preprocessing.py) | Chuyển xám, thu nhỏ |
| [`src/processing/filters.py`](../src/processing/filters.py) | Lọc trung vị, hình thái học |
| [`src/processing/postprocessing.py`](../src/processing/postprocessing.py) | Mask, tách nền, gợi ý đối tượng |
| [`src/processing/pipeline.py`](../src/processing/pipeline.py) | Luồng xử lý và tệp xuất |
| [`src/utils/image_io.py`](../src/utils/image_io.py) | Đọc/ghi ảnh, CSV, mask, trimap |
| [`src/utils/color_space.py`](../src/utils/color_space.py) | sRGB ↔ CIE Lab |
| [`src/utils/metrics.py`](../src/utils/metrics.py) | IoU, Dice, PA |
| [`src/utils/masks.py`](../src/utils/masks.py), [`src/utils/visualization.py`](../src/utils/visualization.py) | Quy ước mask; biểu đồ |
| [`src/ui/`](../src/ui/) | `sidebar.py`, `state.py`, `components.py` và 7 module trang `page_*.py` |
| [`scripts/`](../scripts/) | Sinh mẫu, chạy thực nghiệm, nghiên cứu chất lượng, đo hiệu năng, đóng gói |
| [`tests/`](../tests/) | 12 tệp pytest và bộ nghiệm thu trình duyệt `browser_acceptance.cjs` |

### Phụ lục B. Tái lập số liệu

```powershell
# 653 test
.\.venv\Scripts\python.exe -m pytest -q
# Bảng 5.4, 5.6, 5.10, 5.12
.\.venv\Scripts\python.exe scripts\run_experiments.py
# Bảng 5.8, 5.9
.\.venv\Scripts\python.exe scripts\check_pre_post_processing.py
# Bảng 5.5, 5.7, Hình 5.8–5.13 (cần ảnh Oxford iSeg)
.\.venv\Scripts\python.exe scripts\run_quality_study.py
```

### Phụ lục C. Nguồn số liệu

| Nội dung | Tệp nguồn | Thời điểm đo |
|---|---|---|
| Số test, Ruff | Chạy `pytest -q`, `ruff check` | 27/11/2026 |
| Bảng 5.3 (nghiệm thu) | [results/stage8_acceptance.json](results/stage8_acceptance.json), [ACCEPTANCE.md](ACCEPTANCE.md) | 21/11/2026 |
| Bảng 5.4, 5.6, 5.10, 5.12 | [results/experiment_results.md](results/experiment_results.md) | 27/11/2026 |
| Bảng 5.5, 5.7, 5.13; Hình 5.8–5.13 | `outputs/quality-study-20261119/` (`runs.csv`, `study.json`, `charts/`, `images/`, `memory/`); bản sao hình trong `docs/figures/study_*.png` | 19/11/2026 |
| Gain 0,5, tập dev | [results/cr_real_images.md](results/cr_real_images.md) | |
| Bảng 5.8, 5.9 | [results/pre_post_processing.md](results/pre_post_processing.md) | 27/11/2026 |
| Bảng 5.11 | `outputs/performance-20261119/comparison.csv` | 19/11/2026 |
| Đo trên giao diện | [PERFORMANCE.md](PERFORMANCE.md), [results/stage7_performance.json](results/stage7_performance.json) | Giai đoạn 7 |
| Hình 4.1–4.11 (ảnh giao diện) | `docs/screenshots/01–11_*.png`, chụp bằng Playwright + Chrome headless | 27/11/2026 |

