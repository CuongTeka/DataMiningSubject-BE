# Data Mining Subject

For research purpose, will change visibility to private for archiving once completed.

# Cách sử dụng

Clone/pull DataMiningSubject-BE  
Chạy lệnh `npm install`  
Bỏ file .env vào directory

Nếu sử dụng cloud database, chỉ cần nhét file .env vào là xong  
Nếu sử dụng local database, vẫn phải cần file .env

- sử dụng Mongodb compass tạo database, đặt tên database là Bookstore
- tạo collection và import dữ liệu ở `data\processed` (dữ liệu này chưa chạy thuật toán)
- để chạy thuật toán và import vào dữ liệu, thay đổi connection string `MONGO_URI` bằng string local (compass có nút copy connection string)
- chạy script 01_evaluate_params để tìm tham số cần thiết, đồng thời sinh ra kết quả để nhét vào báo cáo
- chạy script 02_run_algorithms để sử dụng tham số chạy thuật toán sau đó import lại vào database

Chạy lệnh `npm run dev`  
Localhost chạy ở port 3000

# Yêu cầu phần mềm

- Không bắt buộc: [Mongodb server & compass](https://www.mongodb.com/try/download/community)
- Nodejs >= 22.19.0

# File quan trọng

<table>
<tr><th>Folder</th><th>File</th><th>Mô tả</th></tr>
<tr><td>raw</td><td></td><td>Dữ liệu thô lấy từ Kaggle</td></tr>
<tr><td>processed</td><td></td><td>Dữ liệu đã qua xử lý preprocess</td></tr>
<tr><td>output</td><td></td><td>ouput từ script 01</td></tr>
<tr><td></td><td>preprocess_schema_compat.py</td><td>preprocess dữ liệu và chuyển về json</td></tr>
<tr><td></td><td>01_evaluate_params.py</td><td>script chạy qua toàn bộ dữ liệu để tìm tham số tối ưu cho thuật toán</td></tr>
<tr><td></td><td>02_run_algorithms.py</td><td>sử dụng dữ liệu output/params.json từ script 01 để chạy thuật toán K-means, Apriori sau đó lưu kết quả vào database</td></tr>
</table>
