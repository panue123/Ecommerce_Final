# E-Commerce Microservices + AI Recommender

Hệ thống thương mại điện tử theo kiến trúc **Microservices + DDD**, tích hợp **AI Service** với mô hình deep learning (RNN / LSTM / BiLSTM), Neo4j Knowledge Graph, RAG và Chatbot.

---

## Kiến trúc tổng quan

```
api-gateway          :8000   — Proxy + JWT verify + Frontend UI
├── auth-service     :8012   — Đăng ký / đăng nhập / JWT
├── user-service     :8001   — Quản lý user, role (customer/staff/manager)
├── product-service  :8013   — Catalog sản phẩm, danh mục, tồn kho
├── cart-service     :8003   — Giỏ hàng
├── order-service    :8004   — Đơn hàng + Saga pattern
├── pay-service      :8005   — Thanh toán
├── ship-service     :8006   — Vận chuyển & tracking
├── comment-rate-service :8008 — Đánh giá & bình luận
├── notification-service :8014 — Thông báo async (email qua RabbitMQ)
└── recommender-ai-service :8011 — AI: RNN/LSTM/BiLSTM + Neo4j + RAG + Chatbot

Infrastructure:
  db-mysql      :3307   — auth, user, order, pay, ship, notification
  db-postgres   :5432   — product, cart, comment, recommender
  rabbitmq      :5672   — async events (order saga, notification)
  neo4j         :7474   — knowledge graph (collaborative filtering)
  mailhog       :8025   — SMTP local (dev email testing)
```

---

## Database mapping

| Service | DB Engine | Database name |
|---|---|---|
| auth-service | MySQL | `bookstore_auth` |
| user-service | MySQL | `bookstore_user` |
| order-service | MySQL | `bookstore_order` |
| pay-service | MySQL | `bookstore_pay` |
| ship-service | MySQL | `bookstore_ship` |
| notification-service | MySQL | `bookstore_notification` |
| product-service | PostgreSQL | `bookstore_product` |
| cart-service | PostgreSQL | `bookstore_cart` |
| comment-rate-service | PostgreSQL | `bookstore_comment` |
| recommender-ai-service | PostgreSQL | `bookstore_recommender` |
| recommender-ai-service | Neo4j | graph (collaborative filtering) |

---

## Hybrid Recommendation Score

```
final_score = 0.40 * lstm_score + 0.25 * graph_score + 0.25 * content_score + 0.10 * rating_score
```

- **LSTM (0.40):** PyTorch sequence model — chuỗi sự kiện view/search/cart/purchase/rate
- **Graph (0.25):** Neo4j collaborative filtering — "khách hàng tương tự cũng mua"
- **Content (0.25):** Category/author affinity từ interaction history
- **Rating (0.10):** Popularity dựa trên rating cộng đồng

---

## Cách chạy hệ thống

### Yêu cầu
- Docker Desktop đang chạy
- Docker Compose v2+

### 1. Cấu hình môi trường

```bash
# File .env đã có sẵn với config mặc định cho local dev
# Mailhog được dùng làm SMTP local, không cần cấu hình thêm
# Xem .env.example để biết các biến cần override khi deploy production
```

### 2. Build và khởi động toàn bộ hệ thống

```bash
docker-compose up --build -d
```

Chờ khoảng 2-3 phút để tất cả services healthy. Kiểm tra:

```bash
docker-compose ps
```

### 3. Khởi tạo database và migration (lần đầu)

Chạy script PowerShell (Windows):

```powershell
.\init-databases.ps1
```

Script này sẽ:
- Đợi MySQL và PostgreSQL sẵn sàng
- Tạo các database nếu chưa có
- Chạy `migrate` cho tất cả services
- Tạo tài khoản mặc định (manager01, staffadmin, alice, bob)

### 4. Seed dữ liệu demo (tùy chọn)

```powershell
.\seed-demo.ps1
```

Seed sách, tài khoản, giỏ hàng, đơn hàng và review mẫu.

### 5. Khôi phục tài khoản nội bộ (nếu cần)

```powershell
.\restore-internal-accounts.ps1
```

---

## Truy cập

| Địa chỉ | Mô tả |
|---|---|
| http://localhost:8000 | Frontend (API Gateway) |
| http://localhost:8011/health | AI Service health check |
| http://localhost:8013/api/products/ | Product API |
| http://localhost:8001/api/users/ | User API |
| http://localhost:8014/api/notifications/ | Notification API |
| http://localhost:7474 | Neo4j Browser (neo4j / neo4j_password) |
| http://localhost:15672 | RabbitMQ UI (guest / guest) |
| http://localhost:8025 | Mailhog — xem email gửi đi |

---

## Tài khoản mặc định

| Username | Password | Role |
|---|---|---|
| manager01 | manager123 | manager |
| staffadmin | admin123 | staff |
| staff01 | staff123 | staff |
| alice | alice123 | customer |
| bob | bob12345 | customer |

---

## AI Service — Train model

Model được tự động train khi container khởi động nếu chưa có artifact. Để train thủ công:

```bash
# Chạy full pipeline (generate data → train 3 models → chọn best)
docker exec $(docker ps -qf name=recommender-ai-service) python scripts/train_multi_runs.py
```

Pipeline gồm 5 bước:
1. Generate dataset 5000 users
2. Quick experiment (1 run/model, seed=42)
3. Full training (5 runs/model, seeds: 42/123/777/2024/9999), tối đa **30 epoch**, early stopping patience=5
4. Chọn best model → lưu `artifacts_final/model_best.pt`
5. Vẽ confusion matrix

---

## AI Service — Reindex Knowledge Base

```bash
# Reindex KB + FAISS
curl -X POST http://localhost:8011/api/v1/kb/reindex

# Kiểm tra trạng thái
curl http://localhost:8011/api/v1/kb/status
```

---

## API chính

### Product Service (:8013)
```
GET  /api/products/              — danh sách sản phẩm (phân trang)
GET  /api/products/{id}/         — chi tiết sản phẩm
GET  /api/products/filter/       — lọc (min_price, max_price, category_slug, in_stock)
GET  /api/products/search/?q=    — tìm kiếm
GET  /api/categories/            — danh mục (dạng cây)
```

### AI / Recommender Service (:8011)
```
GET  /api/v1/recommend/{customer_id}          — gợi ý cá nhân hóa (hybrid)
GET  /api/v1/recommend/similar/{product_id}   — sản phẩm tương tự
GET  /api/v1/recommend/popular                — sản phẩm phổ biến
GET  /api/v1/recommend/collaborative/{id}     — collaborative filtering (Neo4j)
GET  /api/v1/analyze-customer/{customer_id}   — phân tích hành vi (LSTM/MLP/rule-based)
POST /api/v1/track                            — ghi nhận tương tác
POST /api/v1/chat                             — chatbot (RAG + intent detection)
POST /api/v1/kb/reindex                       — rebuild KB + FAISS index
GET  /api/v1/kb/status                        — trạng thái KB
GET  /health                                  — health check
```

### API Gateway (:8000) — proxy routes
```
/api/auth/*          → auth-service
/api/users/*         → user-service
/api/products/*      → product-service
/api/categories/*    → product-service
/api/carts/*         → cart-service        (JWT required)
/api/orders/*        → order-service       (JWT required)
/api/payments/*      → pay-service         (JWT required)
/api/notifications/* → notification-service
/api/v1/*            → recommender-ai-service
/api/ai/*            → recommender-ai-service
```

---

## Ví dụ gọi API

```bash
# Gợi ý sản phẩm cho customer_id=1
curl http://localhost:8011/api/v1/recommend/1

# Sản phẩm tương tự product_id=5
curl http://localhost:8011/api/v1/recommend/similar/5

# Sản phẩm phổ biến
curl http://localhost:8011/api/v1/recommend/popular

# Chat / tư vấn
curl -X POST http://localhost:8011/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Gợi ý sách lập trình hay", "customer_id": 1}'

# Ghi nhận tương tác
curl -X POST http://localhost:8011/api/v1/track \
  -H "Content-Type: application/json" \
  -d '{"customer_id": 1, "product_id": 3, "interaction_type": "view"}'
```
