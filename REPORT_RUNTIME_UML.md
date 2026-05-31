# Báo Cáo UML Và Runtime Flow Theo Source Code Thực Tế

Tài liệu này tổng hợp toàn bộ phần đã phân tích từ source code hiện tại của hệ thống microservices e-commerce, bao gồm service inventory, domain model inventory, sequence diagram, activity diagram, runtime mapping và technical debt.

Quy ước:

- Chỉ mô tả class/service/API thật đang có trong source.
- Quan hệ cross-service bằng integer reference hoặc HTTP call được ghi là external reference, không phải FK thật.
- Model/serializer/code reference chưa có implementation runtime sẽ được đánh dấu là proposed extension.
- Recommender AI Service được tách rõ: model đã implement, serializer-only reference, orchestration layer, ML pipeline.

---

## 1. Service Inventory Tóm Tắt

| Service | Framework | Module chính | Database |
|---|---|---|---|
| api_gateway | Django + DRF | app | SQLite nội bộ |
| auth-service | Django + DRF | app | MySQL |
| user-service | Django + DRF | app | MySQL |
| product-service | Django + DRF | modules.catalog | PostgreSQL |
| cart-service | Django + DRF | app | PostgreSQL |
| order-service | Django + DRF | app | MySQL |
| pay-service | Django + DRF | app | MySQL |
| ship-service | Django + DRF | app | MySQL |
| comment-rate-service | Django + DRF | app | PostgreSQL |
| notification-service | Django + DRF | app | MySQL |
| recommender-ai-service | Django + DRF + PyTorch + FAISS + Neo4j | app | PostgreSQL + artifact files |

---

## 2. Domain Model Inventory Tóm Tắt

### auth-service

- [auth-service/app/models.py](auth-service/app/models.py)
- Class: `UserRole`, `AuthUser`, `RevokedToken`
- Aggregate root: `AuthUser`
- External ref: `AuthUser.service_user_id` -> user-service

### user-service

- [user-service/app/models.py](user-service/app/models.py)
- Class: `UserRole`, `Address`, `Job`, `UserAccount`
- Aggregate root: `UserAccount`
- External ref: `UserAccount.cart_id` -> cart-service

### product-service

- [product-service/modules/catalog/infrastructure/models/product_model.py](product-service/modules/catalog/infrastructure/models/product_model.py)
- [product-service/modules/catalog/infrastructure/models/category_model.py](product-service/modules/catalog/infrastructure/models/category_model.py)
- [product-service/modules/catalog/infrastructure/models/brand_model.py](product-service/modules/catalog/infrastructure/models/brand_model.py)
- [product-service/modules/catalog/infrastructure/models/product_type_model.py](product-service/modules/catalog/infrastructure/models/product_type_model.py)
- [product-service/modules/catalog/infrastructure/models/variant_model.py](product-service/modules/catalog/infrastructure/models/variant_model.py)
- Class: `ProductModel`, `CategoryModel`, `BrandModel`, `ProductTypeModel`, `VariantModel`
- Aggregate root: `ProductModel`

### cart-service

- [cart-service/app/models.py](cart-service/app/models.py)
- Class: `Cart`, `CartItem`
- Aggregate root: `Cart`
- External refs: `customer_id`, `book_id`

### order-service

- [order-service/app/models.py](order-service/app/models.py)
- Class: `OrderStatus`, `Order`, `OrderItem`
- Aggregate root: `Order`
- External refs: `customer_id`, `book_id`

### pay-service

- [pay-service/app/models.py](pay-service/app/models.py)
- Class: `PaymentStatus`, `Payment`
- Aggregate root: `Payment`
- External ref: `order_id`

### ship-service

- [ship-service/app/models.py](ship-service/app/models.py)
- Class: `ShipmentStatus`, `Shipment`
- Aggregate root: `Shipment`
- External ref: `order_id`

### comment-rate-service

- [comment-rate-service/app/models.py](comment-rate-service/app/models.py)
- Class: `Comment`
- Aggregate root: `Comment`
- External refs: `customer_id`, `book_id`

### notification-service

- [notification-service/app/models.py](notification-service/app/models.py)
- Class: `NotificationStatus`, `NotificationChannel`, `Notification`
- Aggregate root: `Notification`
- External ref: `user_id`

### recommender-ai-service

- [recommender-ai-service/app/models/__init__.py](recommender-ai-service/app/models/__init__.py)
- Implemented class: `CustomerProductInteraction` and alias `CustomerBookInteraction`
- Serializer-only / proposed extension: `CustomerBehaviorProfile`, `Recommendation`, `KBEntry`, `ChatSession`, `ChatMessage`
- Orchestration: `ChatOrchestrator`
- ML: `BestModelPredictor`, `LSTMBehaviorModel`, `BehaviorMLP`
- Graph/RAG: `Neo4jAdapter`, `KBIngestionService`, `RAGRetrievalService`

---

## 3. Sequence Diagram Tóm Tắt

### User Login Flow

**PlantUML**

```plantuml
@startuml
actor Customer
participant "api_gateway" as GW
participant "auth-service" as AUTH
database "auth DB" as AuthDB
participant "user-service" as USER
participant "jwt_utils" as JWT

Customer -> GW: POST /api/auth/login
GW -> AUTH: forward request
AUTH -> AuthDB: SELECT AuthUser by username
alt invalid / inactive / bad password
  AUTH --> GW: error
  GW --> Customer: 401/403
else valid
  opt service_user_id present
    AUTH -> USER: GET /api/users/{service_user_id}/
    USER --> AUTH: profile/cart_id
  end
  AUTH -> JWT: generate_tokens(user)
  JWT --> AUTH: access + refresh
  AUTH --> GW: success
  GW --> Customer: response JSON
end
@enduml
```

**Mermaid**

```mermaid
sequenceDiagram
actor Customer
participant GW as api_gateway
participant AUTH as auth-service
database AuthDB as auth DB
participant USER as user-service
participant JWT as jwt_utils

Customer->>GW: POST /api/auth/login
GW->>AUTH: forward
AUTH->>AuthDB: query AuthUser
alt invalid/inactive/bad password
  AUTH-->>GW: error
  GW-->>Customer: 401/403
else valid
  opt service_user_id present
    AUTH->>USER: GET /api/users/{id}/
    USER-->>AUTH: profile/cart_id
  end
  AUTH->>JWT: generate_tokens
  JWT-->>AUTH: tokens
  AUTH-->>GW: success
  GW-->>Customer: JSON
end
```

**Runtime mapping**

- [auth-service/app/views.py](auth-service/app/views.py)
- [auth-service/app/models.py](auth-service/app/models.py)
- [auth-service/app/jwt_utils.py](auth-service/app/jwt_utils.py)

**Architectural note**

- Sync dependency từ auth-service sang user-service là coupling thật trong runtime.

---

### Product Search Flow

**PlantUML**

```plantuml
@startuml
actor Customer
participant "api_gateway" as GW
participant "ProductViewSet" as PV
database "product DB" as ProdDB
participant "ProductSerializer" as PS

Customer -> GW: GET /api/products/search?q=...
GW -> PV: forward
PV -> ProdDB: ORM search/filter
ProdDB --> PV: rows
PV -> PS: serialize
PS --> PV: JSON
PV --> GW: response
GW --> Customer: JSON
@enduml
```

**Mermaid**

```mermaid
sequenceDiagram
actor Customer
participant GW as api_gateway
participant PV as ProductViewSet
database ProdDB as product DB
participant PS as ProductSerializer

Customer->>GW: GET /api/products/search
GW->>PV: forward
PV->>ProdDB: ORM search
ProdDB-->>PV: rows
PV->>PS: serialize
PS-->>PV: JSON
PV-->>GW: response
GW-->>Customer: JSON
```

**Runtime mapping**

- [product-service/modules/catalog/presentation/api/views/product_view.py](product-service/modules/catalog/presentation/api/views/product_view.py)
- [product-service/modules/catalog/presentation/api/serializers/product_serializer.py](product-service/modules/catalog/presentation/api/serializers/product_serializer.py)

**Architectural note**

- Flow nội bộ hoàn toàn trong product-service.

---

### Add To Cart Flow

**PlantUML**

```plantuml
@startuml
actor Customer
participant "api_gateway" as GW
participant "CartViewSet" as CV
database "cart DB" as CartDB
participant "product-service" as PROD
database "product DB" as ProdDB
participant "CartSerializer" as CS

Customer -> GW: POST /api/carts/{id}/add_item
GW -> CV: forward
CV -> CartDB: load cart
CV -> PROD: GET /api/products/{product_id}/
PROD -> ProdDB: read product
ProdDB --> PROD: price/stock
alt stock enough
  CV -> CartDB: create/update CartItem
  CV -> CS: serialize cart
  CS --> CV: JSON
  CV --> GW: success
  GW --> Customer: cart JSON
else fail
  CV --> GW: error
  GW --> Customer: error JSON
end
@enduml
```

**Mermaid**

```mermaid
sequenceDiagram
actor Customer
participant GW as api_gateway
participant CV as CartViewSet
database CartDB as cart DB
participant PROD as product-service
database ProdDB as product DB
participant CS as CartSerializer

Customer->>GW: POST /api/carts/{id}/add_item
GW->>CV: forward
CV->>CartDB: load cart
CV->>PROD: GET product detail
PROD->>ProdDB: read product
ProdDB-->>PROD: price/stock
alt stock enough
  CV->>CartDB: save CartItem
  CV->>CS: serialize
  CS-->>CV: JSON
  CV-->>GW: success
  GW-->>Customer: cart JSON
else fail
  CV-->>GW: error
  GW-->>Customer: error JSON
end
```

**Runtime mapping**

- [cart-service/app/views.py](cart-service/app/views.py)
- [cart-service/app/models.py](cart-service/app/models.py)

**Architectural note**

- `book_id` là naming legacy nhưng runtime dùng product-service.

---

### Checkout Flow

**PlantUML**

```plantuml
@startuml
actor Customer
participant "api_gateway" as GW
participant "OrderViewSet" as OV
database "order DB" as OrderDB
participant "cart-service" as CART
participant "RabbitMQ" as MQ
participant "OrderSaga" as Saga
participant "pay-service" as PAY
database "payment DB" as PayDB
participant "ship-service" as SHIP
database "shipment DB" as ShipDB
participant "product-service" as PROD
participant "notification-service" as NOTIF

Customer -> GW: POST /api/orders/checkout
GW -> OV: forward
OV -> CART: GET cart
CART --> OV: items
OV -> OrderDB: create Order + OrderItems
OV -> MQ: publish_order_created
OV -> Saga: execute()

Saga -> PAY: POST /api/payments/process/
PAY -> PayDB: create Payment(PENDING)
alt payment success
  PAY -> PayDB: update SUCCESS
  Saga -> SHIP: POST /api/shipments/create_shipment/
  SHIP -> ShipDB: create Shipment(PROCESSING)
  Saga -> OrderDB: update Order(PAID)
  loop clear cart
    Saga -> CART: update_item_quantity qty=0
  end
  loop update stock
    Saga -> PROD: GET/PATCH product stock
  end
  Saga -> MQ: publish_order_paid
  Saga -> NOTIF: POST /api/notifications/
  Saga --> OV: success
  OV --> GW: 201
  GW --> Customer: response
else payment fail
  PAY -> PayDB: update FAILED
  Saga -> OrderDB: update Order(CANCELED)
  Saga -> MQ: publish_order_canceled
  Saga -> NOTIF: POST /api/notifications/
  Saga --> OV: failure
  OV --> GW: error
  GW --> Customer: error
end

opt compensation after partial success
  Saga -> PAY: POST /api/payments/{payment_id}/refund/
  Saga -> SHIP: PATCH /api/shipments/{shipment_id}/ status=cancelled
  Saga -> OrderDB: update Order(CANCELED)
end
@enduml
```

**Mermaid**

```mermaid
sequenceDiagram
actor Customer
participant GW as api_gateway
participant OV as OrderViewSet
database OrderDB as order DB
participant CART as cart-service
participant MQ as RabbitMQ
participant Saga as OrderSaga
participant PAY as pay-service
database PayDB as payment DB
participant SHIP as ship-service
database ShipDB as shipment DB
participant PROD as product-service
participant NOTIF as notification-service

Customer->>GW: POST /api/orders/checkout
GW->>OV: forward
OV->>CART: GET cart
CART-->>OV: items
OV->>OrderDB: create Order + Items
OV->>MQ: publish_order_created
OV->>Saga: execute()
Saga->>PAY: process
PAY->>PayDB: create payment
alt success
  PAY->>PayDB: update SUCCESS
  Saga->>SHIP: create shipment
  Saga->>OrderDB: update PAID
  Saga->>CART: clear items
  Saga->>PROD: update stock
  Saga->>MQ: publish_order_paid
  Saga->>NOTIF: notify
  Saga-->>OV: success
  OV-->>GW: 201
  GW-->>Customer: response
else fail
  PAY->>PayDB: update FAILED
  Saga->>OrderDB: update CANCELED
  Saga->>MQ: publish_order_canceled
  Saga->>NOTIF: notify
  Saga-->>OV: failure
  OV-->>GW: error
  GW-->>Customer: error
end
```

**Runtime mapping**

- [order-service/app/views.py](order-service/app/views.py)
- [order-service/app/saga.py](order-service/app/saga.py)
- [order-service/app/events.py](order-service/app/events.py)

**Architectural note**

- Đây là distributed monolith risk cao nhất vì điều phối nhiều service bằng sync HTTP.

---

### Payment Flow

**PlantUML**

```plantuml
@startuml
actor "OrderSaga" as Caller
participant "PaymentViewSet" as PV
database "payment DB" as PayDB
participant "notification-service" as NOTIF

Caller -> PV: POST /api/payments/process/
PV -> PayDB: create Payment(PENDING)
alt amount > 0
  PV -> PayDB: update SUCCESS
  PV -> NOTIF: POST /api/notifications/
  PV --> Caller: 200
else invalid / exception
  PV -> PayDB: update FAILED
  PV -> NOTIF: POST /api/notifications/
  PV --> Caller: 4xx/5xx
end

opt refund
  Caller -> PV: POST /api/payments/{id}/refund/
  PV -> PayDB: update REFUNDED
  PV -> NOTIF: POST /api/notifications/
  PV --> Caller: 200
end
@enduml
```

**Mermaid**

```mermaid
sequenceDiagram
actor Caller as OrderSaga
participant PV as PaymentViewSet
database PayDB as payment DB
participant NOTIF as notification-service

Caller->>PV: process payment
PV->>PayDB: create Payment(PENDING)
alt amount > 0
  PV->>PayDB: update SUCCESS
  PV->>NOTIF: notify success
  PV-->>Caller: 200
else invalid / exception
  PV->>PayDB: update FAILED
  PV->>NOTIF: notify failure
  PV-->>Caller: 4xx/5xx
end
opt refund
  Caller->>PV: refund
  PV->>PayDB: update REFUNDED
  PV->>NOTIF: notify refund
  PV-->>Caller: 200
end
```

**Runtime mapping**

- [pay-service/app/views.py](pay-service/app/views.py)

**Architectural note**

- order_id là external ref, không phải FK thật.

---

### Shipping Flow

**PlantUML**

```plantuml
@startuml
actor "OrderSaga / Staff" as Caller
participant "ShipmentViewSet" as SV
database "shipment DB" as ShipDB
participant "order-service" as ORDER

Caller -> SV: POST /api/shipments/create_shipment/
SV -> ShipDB: create Shipment(PROCESSING)
SV --> Caller: 201

opt ship order
  Caller -> SV: POST /api/shipments/ship_order/
  SV -> ShipDB: update SHIPPED
  SV --> Caller: 200
end

opt deliver order
  Caller -> SV: POST /api/shipments/deliver_order/
  SV -> ShipDB: update DELIVERED
  SV -> ORDER: PATCH order status shipped
  SV --> Caller: 200
end
@enduml
```

**Mermaid**

```mermaid
sequenceDiagram
actor Caller as OrderSaga/Staff
participant SV as ShipmentViewSet
database ShipDB as shipment DB
participant ORDER as order-service

Caller->>SV: create shipment
SV->>ShipDB: create PROCESSING shipment
SV-->>Caller: 201
opt ship order
  Caller->>SV: ship order
  SV->>ShipDB: update SHIPPED
  SV-->>Caller: 200
end
opt deliver order
  Caller->>SV: deliver order
  SV->>ShipDB: update DELIVERED
  SV->>ORDER: patch order status shipped
  SV-->>Caller: 200
end
```

**Runtime mapping**

- [ship-service/app/views.py](ship-service/app/views.py)

**Architectural note**

- Có sync dependency sang order-service trong deliver flow.

---

### Comment/Rating Flow

**PlantUML**

```plantuml
@startuml
actor Customer
participant "api_gateway" as GW
participant "CommentViewSet" as CV
participant "order-service" as ORDER
database "comment DB" as CommentDB

Customer -> GW: POST /api/comments/
GW -> CV: forward
CV -> ORDER: verify_purchase
alt purchased
  ORDER --> CV: true
  CV -> CommentDB: save Comment
  CV --> GW: 201
  GW --> Customer: comment JSON
else not purchased
  ORDER --> CV: false
  CV --> GW: 403
  GW --> Customer: error
end
@enduml
```

**Mermaid**

```mermaid
sequenceDiagram
actor Customer
participant GW as api_gateway
participant CV as CommentViewSet
participant ORDER as order-service
database CommentDB as comment DB

Customer->>GW: POST /api/comments/
GW->>CV: forward
CV->>ORDER: verify_purchase
alt purchased
  ORDER-->>CV: true
  CV->>CommentDB: save Comment
  CV-->>GW: 201
  GW-->>Customer: JSON
else not purchased
  ORDER-->>CV: false
  CV-->>GW: 403
  GW-->>Customer: error
end
```

**Runtime mapping**

- [comment-rate-service/app/views.py](comment-rate-service/app/views.py)

**Architectural note**

- Purchase verification tạo sync coupling với order-service trước khi write review.

---

### Recommendation Flow

**PlantUML**

```plantuml
@startuml
actor Customer
participant "api_gateway" as GW
participant "views.chat" as V
participant "ChatOrchestrator" as ORCH
participant "IntentDetector" as INTENT
participant "EntityExtractor" as ENT
participant "BehaviorAnalysisService" as BA
participant "RecommendationService" as REC
participant "RAGRetrievalService" as RAG
participant "Neo4jAdapter" as NEO4J
participant "BestModelPredictor" as BMP
participant "ResponseComposer" as COMP

Customer -> GW: POST /api/v1/chat
GW -> V: forward
V -> ORCH: process()
ORCH -> INTENT: detect()
INTENT --> ORCH: intent
ORCH -> ENT: extract()
ENT --> ORCH: entities

alt product_advice
  ORCH -> BA: analyze()
  BA --> ORCH: behavior profile
  ORCH -> REC: get_personalized()
  REC -> NEO4J: graph scores
  NEO4J --> REC: scores
  REC --> ORCH: recommendations
  ORCH -> RAG: retrieve_with_graph_hints()
  RAG --> ORCH: entries
  ORCH -> BMP: predict_next_action()
  BMP --> ORCH: prediction
else other intents
  ORCH -> RAG: retrieve_with_graph_hints()
  RAG --> ORCH: sources
end

ORCH -> COMP: compose()
COMP --> ORCH: answer
ORCH --> V: response
V --> GW: JSON
GW --> Customer: answer
@enduml
```

**Mermaid**

```mermaid
sequenceDiagram
actor Customer
participant GW as api_gateway
participant V as views.chat
participant ORCH as ChatOrchestrator
participant INTENT as IntentDetector
participant ENT as EntityExtractor
participant BA as BehaviorAnalysisService
participant REC as RecommendationService
participant RAG as RAGRetrievalService
participant NEO4J as Neo4jAdapter
participant BMP as BestModelPredictor
participant COMP as ResponseComposer

Customer->>GW: POST /api/v1/chat
GW->>V: forward
V->>ORCH: process
ORCH->>INTENT: detect
INTENT-->>ORCH: intent
ORCH->>ENT: extract
ENT-->>ORCH: entities
alt product_advice
  ORCH->>BA: analyze
  BA-->>ORCH: behavior profile
  ORCH->>REC: personalized recs
  REC->>NEO4J: graph scores
  NEO4J-->>REC: scores
  REC-->>ORCH: recommendations
  ORCH->>RAG: retrieve
  RAG-->>ORCH: entries
  ORCH->>BMP: predict next action
  BMP-->>ORCH: prediction
else other intents
  ORCH->>RAG: retrieve
  RAG-->>ORCH: sources
end
ORCH->>COMP: compose
COMP-->>ORCH: answer
ORCH-->>V: response
V-->>GW: JSON
GW-->>Customer: answer
```

**Runtime mapping**

- [recommender-ai-service/app/views.py](recommender-ai-service/app/views.py)
- [recommender-ai-service/app/orchestrator.py](recommender-ai-service/app/orchestrator.py)
- [recommender-ai-service/app/services/recommendation.py](recommender-ai-service/app/services/recommendation.py)
- [recommender-ai-service/app/services/behavior_analysis.py](recommender-ai-service/app/services/behavior_analysis.py)
- [recommender-ai-service/app/services/rag_retrieval.py](recommender-ai-service/app/services/rag_retrieval.py)
- [recommender-ai-service/app/ml/preprocess.py](recommender-ai-service/app/ml/preprocess.py)

**Architectural note**

- Đây là orchestration flow thật, chạy sync trong cùng service runtime nhưng gọi dữ liệu từ nhiều service khác.

---

### Chatbot RAG Flow

**PlantUML**

```plantuml
@startuml
actor Customer
participant "api_gateway" as GW
participant "views.chat" as V
participant "ChatOrchestrator" as ORCH
participant "IntentDetector" as INTENT
participant "EntityExtractor" as ENT
participant "RAGRetrievalService" as RAG
participant "KBIngestionService" as KB
participant "ResponseComposer" as COMP

Customer -> GW: POST /api/v1/chat
GW -> V: forward
V -> ORCH: process()
ORCH -> INTENT: detect()
INTENT --> ORCH: faq/policy/support/general_search
ORCH -> ENT: extract()
ENT --> ORCH: entities
ORCH -> RAG: retrieve_with_graph_hints()
RAG -> KB: get_all_entries/load_index
RAG --> ORCH: sources
ORCH -> COMP: compose()
COMP --> ORCH: answer
ORCH --> V: response
V --> GW: JSON
GW --> Customer: answer
@enduml
```

**Mermaid**

```mermaid
sequenceDiagram
actor Customer
participant GW as api_gateway
participant V as views.chat
participant ORCH as ChatOrchestrator
participant INTENT as IntentDetector
participant ENT as EntityExtractor
participant RAG as RAGRetrievalService
participant KB as KBIngestionService
participant COMP as ResponseComposer

Customer->>GW: POST /api/v1/chat
GW->>V: forward
V->>ORCH: process
ORCH->>INTENT: detect
INTENT-->>ORCH: intent
ORCH->>ENT: extract
ENT-->>ORCH: entities
ORCH->>RAG: retrieve
RAG->>KB: load KB/index
RAG-->>ORCH: sources
ORCH->>COMP: compose
COMP-->>ORCH: answer
ORCH-->>V: response
V-->>GW: JSON
GW-->>Customer: answer
```

**Runtime mapping**

- [recommender-ai-service/app/services/rag_retrieval.py](recommender-ai-service/app/services/rag_retrieval.py)
- [recommender-ai-service/app/services/kb_ingestion.py](recommender-ai-service/app/services/kb_ingestion.py)

**Architectural note**

- RAG pipeline nội bộ, không phụ thuộc LLM ngoài.

---

### Best Model Selection Pipeline

**PlantUML**

```plantuml
@startuml
actor "Entrypoint / DevOps" as DEV
participant "evaluate_models.py" as EVAL
participant "train_rnn.py" as RNN
participant "train_lstm.py" as LSTM
participant "train_bilstm.py" as BILSTM
participant "select_best_model.py" as SEL
artifact "all_model_results.json" as ALLRES
artifact "model_best.pt" as BESTPT
artifact "model_best_meta.json" as BESTMETA
participant "BestModelPredictor" as BMP

group Training phase
  DEV -> EVAL: run_all()
  EVAL -> RNN: run()
  EVAL -> LSTM: run()
  EVAL -> BILSTM: run()
  EVAL -> ALLRES: save metrics
  EVAL -> SEL: run(all_runs)
  SEL -> ALLRES: read metrics
  SEL -> BESTPT: copy winner model
  SEL -> BESTMETA: write winner meta
end

group Runtime inference
  BMP -> BESTMETA: load meta
  BMP -> BESTPT: load weights
  BMP -> BMP: build classifier + encode sequence
  BMP --> ORCH: predicted_action + confidence
end
@enduml
```

**Mermaid**

```mermaid
sequenceDiagram
actor DEV as Entrypoint/DevOps
participant EVAL as evaluate_models.py
participant RNN as train_rnn.py
participant LSTM as train_lstm.py
participant BILSTM as train_bilstm.py
participant SEL as select_best_model.py
artifact ALLRES as all_model_results.json
artifact BESTPT as model_best.pt
artifact BESTMETA as model_best_meta.json
participant BMP as BestModelPredictor

DEV->>EVAL: run_all()
EVAL->>RNN: run()
EVAL->>LSTM: run()
EVAL->>BILSTM: run()
EVAL->>ALLRES: save metrics
EVAL->>SEL: run(all_runs)
SEL->>ALLRES: read metrics
SEL->>BESTPT: copy winner model
SEL->>BESTMETA: write winner meta
BMP->>BESTMETA: load meta
BMP->>BESTPT: load weights
BMP-->>BMP: encode sequence + infer
```

**Runtime mapping**

- [recommender-ai-service/app/ml/evaluate_models.py](recommender-ai-service/app/ml/evaluate_models.py)
- [recommender-ai-service/app/ml/select_best_model.py](recommender-ai-service/app/ml/select_best_model.py)
- [recommender-ai-service/app/ml/preprocess.py](recommender-ai-service/app/ml/preprocess.py)

**Architectural note**

- best_model là artifact pipeline thật, không phải entity database.

---

### AI Inference Pipeline

**PlantUML**

```plantuml
@startuml
actor Customer
participant "api_gateway" as GW
participant "views.chat" as V
participant "ChatOrchestrator" as ORCH
participant "BestModelPredictor" as BMP
artifact "model_best_meta.json" as BESTMETA
artifact "model_best.pt" as BESTPT
participant "ResponseComposer" as COMP

Customer -> GW: POST /api/v1/chat
GW -> V: forward
V -> ORCH: process()
opt customer_id available and predictor enabled
  ORCH -> BMP: predict_next_action(sequence)
  BMP -> BESTMETA: load meta
  BMP -> BESTPT: load weights
  BMP -> BMP: encode sequence and infer
  BMP --> ORCH: predicted_action/confidence
end
ORCH -> COMP: compose(..., model_best_prediction)
COMP --> ORCH: answer
ORCH --> V: response
V --> GW: JSON
GW --> Customer: answer
@enduml
```

**Mermaid**

```mermaid
sequenceDiagram
actor Customer
participant GW as api_gateway
participant V as views.chat
participant ORCH as ChatOrchestrator
participant BMP as BestModelPredictor
artifact BESTMETA as model_best_meta.json
artifact BESTPT as model_best.pt
participant COMP as ResponseComposer

Customer->>GW: POST /api/v1/chat
GW->>V: forward
V->>ORCH: process
opt predictor enabled
  ORCH->>BMP: predict_next_action
  BMP->>BESTMETA: load meta
  BMP->>BESTPT: load weights
  BMP-->>ORCH: prediction
end
ORCH->>COMP: compose
COMP-->>ORCH: answer
ORCH-->>V: response
V-->>GW: JSON
GW-->>Customer: answer
```

**Runtime mapping**

- [recommender-ai-service/app/ml/preprocess.py](recommender-ai-service/app/ml/preprocess.py)
- [recommender-ai-service/app/orchestrator.py](recommender-ai-service/app/orchestrator.py)
- [recommender-ai-service/app/services/response_composer.py](recommender-ai-service/app/services/response_composer.py)

**Architectural note**

- Đây là inference runtime dùng best_model artifact đã chọn ở training pipeline.

---

## 4. Activity Diagram

### 4.1 User Login

**PlantUML**

```plantuml
@startuml
start
:Receive POST /api/auth/login;
:Validate username/password fields;
if (Fields missing?) then (yes)
  :Return 400;
  stop
else (no)
  :Query AuthUser by username;
  if (User exists and active?) then (yes)
    if (Password valid?) then (yes)
      :Update last_login;
      if (service_user_id exists?) then (yes)
        :HTTP GET user-service profile;
        if (user-service OK?) then (yes)
          :Extract cart_id;
        else (no)
          :Ignore profile enrichment;
        endif
      endif
      :Generate access/refresh tokens;
      :Return 200 with tokens;
      stop
    else (no)
      :Return 401 invalid credentials;
      stop
    endif
  else (no)
    :Return 403/401;
    stop
  endif
endif
@enduml
```

**Mermaid**

```mermaid
flowchart TD
  A([Start]) --> B[Receive POST /api/auth/login]
  B --> C[Validate username/password]
  C -->|missing| D[Return 400]
  D --> Z([End])
  C -->|ok| E[Query AuthUser]
  E --> F{User active?}
  F -->|no| G[Return 403/401]
  G --> Z
  F -->|yes| H{Password valid?}
  H -->|no| I[Return 401]
  I --> Z
  H -->|yes| J[Update last_login]
  J --> K{service_user_id exists?}
  K -->|yes| L[HTTP GET user-service]
  L --> M{user-service OK?}
  M -->|yes| N[Extract cart_id]
  M -->|no| O[Skip enrichment]
  K -->|no| P[Generate tokens]
  N --> P
  O --> P
  P --> Q[Return 200 tokens]
  Q --> Z
```

**Giải thích business flow**

- Login kiểm tra dữ liệu, xác thực password hash, rồi mới enrich profile từ user-service nếu cần.

**Runtime mapping**

- [auth-service/app/views.py](auth-service/app/views.py)

**Technical debt**

- Sync dependency tới user-service làm login phụ thuộc thêm một service trong runtime.

---

### 4.2 Checkout Process

**PlantUML**

```plantuml
@startuml
start
:Receive checkout request;
if (customer_id/cart_id missing?) then (yes)
  :Return error;
  stop
endif
:HTTP GET cart-service cart detail;
if (cart unavailable?) then (yes)
  :Return 503/404;
  stop
endif
:Create Order(PENDING);
:Create OrderItems from cart items;
:Publish order.created event;
:Execute OrderSaga;
if (Saga success?) then (yes)
  :Publish order.paid event;
  :Notify customer;
  :Return success response;
  stop
else (no)
  :Publish order.canceled event;
  :Notify customer failure;
  :Return failure response;
  stop
endif
@enduml
```

**Mermaid**

```mermaid
flowchart TD
  A([Start]) --> B[Receive checkout request]
  B --> C{customer_id/cart_id present?}
  C -->|no| D[Return error]
  D --> Z([End])
  C -->|yes| E[GET cart-service]
  E --> F{Cart available?}
  F -->|no| G[Return 404/503]
  G --> Z
  F -->|yes| H[Create Order PENDING]
  H --> I[Create OrderItems]
  I --> J[Publish order.created]
  J --> K[Execute OrderSaga]
  K --> L{Saga success?}
  L -->|yes| M[Publish order.paid + notify]
  M --> N[Return success]
  N --> Z
  L -->|no| O[Publish order.canceled + notify]
  O --> P[Return failure]
  P --> Z
```

**Giải thích business flow**

- Checkout là orchestration flow, tạo order rồi gọi Saga để xử lý payment/shipment/stock/cart.

**Runtime mapping**

- [order-service/app/views.py](order-service/app/views.py)
- [order-service/app/saga.py](order-service/app/saga.py)
- [order-service/app/events.py](order-service/app/events.py)

**Technical debt**

- Distributed monolith risk cao vì nhiều sync HTTP calls và compensation qua nhiều service.

---

### 4.3 Order Saga

**PlantUML**

```plantuml
@startuml
start
:reserve_payment;
if (payment ok?) then (yes)
  :reserve_shipping;
  if (shipping ok?) then (yes)
    :confirm_order;
    :clear_cart;
    :update_stock;
    stop
  else (no)
    :compensate_order;
    :refund_payment;
    stop
  endif
else (no)
  :compensate_order;
  stop
endif
@enduml
```

**Mermaid**

```mermaid
flowchart TD
  A([Start]) --> B[reserve_payment]
  B --> C{payment ok?}
  C -->|no| X[compensate_order]
  X --> Z([End])
  C -->|yes| D[reserve_shipping]
  D --> E{shipping ok?}
  E -->|no| Y[compensate_order + refund_payment]
  Y --> Z
  E -->|yes| F[confirm_order]
  F --> G[clear_cart]
  G --> H[update_stock]
  H --> Z
```

**Giải thích business flow**

- Saga là chuỗi bước có rollback/compensation nếu một bước sau thất bại.

**Runtime mapping**

- [order-service/app/saga.py](order-service/app/saga.py)

**Technical debt**

- Bước compensation hiện được cài bằng HTTP call trực tiếp, chưa có workflow engine.

---

### 4.4 Payment Process

**PlantUML**

```plantuml
@startuml
start
:Receive payment request;
:Validate serializer fields;
if (serializer invalid?) then (yes)
  :Return 400;
  stop
endif
:Create Payment(PENDING);
if (amount > 0?) then (yes)
  :Mark SUCCESS;
  :Notify payment success;
  :Return 200;
  stop
else (no)
  :Mark FAILED;
  :Notify payment failure;
  :Return 400;
  stop
endif
@enduml
```

**Mermaid**

```mermaid
flowchart TD
  A([Start]) --> B[Receive payment request]
  B --> C[Validate serializer]
  C -->|invalid| D[Return 400]
  D --> Z([End])
  C -->|valid| E[Create Payment PENDING]
  E --> F{amount > 0?}
  F -->|yes| G[Mark SUCCESS + notify]
  G --> H[Return 200]
  H --> Z
  F -->|no| I[Mark FAILED + notify]
  I --> J[Return 400]
  J --> Z
```

**Giải thích business flow**

- Payment flow tạo payment record rồi cập nhật trạng thái thành success/failed và gọi notification.

**Runtime mapping**

- [pay-service/app/views.py](pay-service/app/views.py)

**Technical debt**

- Viewset chứa logic xử lý thanh toán, refund, status check và gọi notification cùng lúc.

---

### 4.5 Shipping Process

**PlantUML**

```plantuml
@startuml
start
:Receive shipment request;
:Validate serializer;
if (shipment exists already?) then (yes)
  :Return 400;
  stop
endif
:Create Shipment(PROCESSING);
if (ship_order?) then (yes)
  :Mark SHIPPED;
endif
if (deliver_order?) then (yes)
  :Mark DELIVERED;
  :HTTP PATCH order-service status shipped;
endif
stop
@enduml
```

**Mermaid**

```mermaid
flowchart TD
  A([Start]) --> B[Receive shipment request]
  B --> C[Validate serializer]
  C --> D{shipment already exists?}
  D -->|yes| E[Return 400]
  E --> Z([End])
  D -->|no| F[Create Shipment PROCESSING]
  F --> G{ship_order?}
  G -->|yes| H[Mark SHIPPED]
  G -->|no| I[skip]
  H --> J{deliver_order?}
  I --> J
  J -->|yes| K[Mark DELIVERED + patch order-service]
  J -->|no| Z
  K --> Z
```

**Giải thích business flow**

- Shipment được tạo ở trạng thái processing, sau đó có thể ship/deliver.

**Runtime mapping**

- [ship-service/app/views.py](ship-service/app/views.py)

**Technical debt**

- Có sync dependency sang order-service trong deliver flow.

---

### 4.6 Recommendation Pipeline

**PlantUML**

```plantuml
@startuml
start
:Receive chat/recommend request;
:Detect intent;
:Extract entities;
if (intent == product_advice?) then (yes)
  :Load interactions and ratings;
  :BehaviorAnalysisService.analyze();
  :RecommendationService.get_personalized();
  :Neo4j graph score lookup;
  :RAG retrieve similar/context entries;
  :BestModelPredictor.predict_next_action();
  :ResponseComposer.compose();
  stop
else (no)
  :RAG retrieve KB sources;
  :ResponseComposer.compose();
  stop
endif
@enduml
```

**Mermaid**

```mermaid
flowchart TD
  A([Start]) --> B[Receive request]
  B --> C[Detect intent]
  C --> D[Extract entities]
  D --> E{product_advice?}
  E -->|yes| F[Load interactions/rating]
  F --> G[Behavior analysis]
  G --> H[Hybrid recommendation]
  H --> I[Neo4j graph score]
  I --> J[RAG retrieve context]
  J --> K[Best model inference]
  K --> L[Compose response]
  L --> Z([End])
  E -->|no| M[RAG retrieve KB]
  M --> N[Compose response]
  N --> Z
```

**Giải thích business flow**

- Pipeline recommendation kết hợp behavior, graph, RAG và best_model runtime.

**Runtime mapping**

- [recommender-ai-service/app/orchestrator.py](recommender-ai-service/app/orchestrator.py)
- [recommender-ai-service/app/services/recommendation.py](recommender-ai-service/app/services/recommendation.py)
- [recommender-ai-service/app/services/behavior_analysis.py](recommender-ai-service/app/services/behavior_analysis.py)

**Technical debt**

- Nhiều lớp nội bộ nhưng đều trong cùng service runtime, dễ làm code khó bảo trì.

---

### 4.7 Chatbot RAG Pipeline

**PlantUML**

```plantuml
@startuml
start
:Receive chat request;
:Detect intent;
:Extract entities;
if (knowledge intent?) then (yes)
  :RAG retrieve_with_graph_hints;
  :Load KB entries / FAISS index;
  :Keyword fallback if needed;
  :Compose answer;
  stop
else (no)
  :Fallback retrieve_with_graph_hints;
  :Compose answer;
  stop
endif
@enduml
```

**Mermaid**

```mermaid
flowchart TD
  A([Start]) --> B[Receive chat request]
  B --> C[Detect intent]
  C --> D[Extract entities]
  D --> E{knowledge intent?}
  E -->|yes| F[RAG retrieve]
  F --> G[Load KB/FAISS]
  G --> H[Keyword fallback]
  H --> I[Compose answer]
  I --> Z([End])
  E -->|no| J[Fallback retrieve]
  J --> I
```

**Giải thích business flow**

- RAG pipeline nội bộ, không phụ thuộc LLM ngoài.

**Runtime mapping**

- [recommender-ai-service/app/services/rag_retrieval.py](recommender-ai-service/app/services/rag_retrieval.py)
- [recommender-ai-service/app/services/kb_ingestion.py](recommender-ai-service/app/services/kb_ingestion.py)

---

### 4.8 Best Model Selection Pipeline

**PlantUML**

```plantuml
@startuml
start
:Run evaluate_models.py;
:Train RNN;
:Train LSTM;
:Train BiLSTM;
:Save all_model_results.json;
:Run select_best_model.py;
:Load metrics;
:Choose best model;
:Copy best model to model_best.pt;
:Write model_best_meta.json;
stop
@enduml
```

**Mermaid**

```mermaid
flowchart TD
  A([Start]) --> B[Run evaluate_models.py]
  B --> C[Train RNN]
  C --> D[Train LSTM]
  D --> E[Train BiLSTM]
  E --> F[Write all_model_results.json]
  F --> G[Run select_best_model.py]
  G --> H[Load metrics]
  H --> I[Choose best model]
  I --> J[Copy best model artifact]
  J --> K[Write model_best_meta.json]
  K --> Z([End])
```

**Giải thích business flow**

- Đây là pipeline training and selection của artifact best_model.

**Runtime mapping**

- [recommender-ai-service/app/ml/evaluate_models.py](recommender-ai-service/app/ml/evaluate_models.py)
- [recommender-ai-service/app/ml/select_best_model.py](recommender-ai-service/app/ml/select_best_model.py)

---

### 4.9 AI Inference Pipeline

**PlantUML**

```plantuml
@startuml
start
:Receive chat request;
:ChatOrchestrator.process();
if (customer_id available and predictor enabled?) then (yes)
  :BestModelPredictor.predict_next_action;
  :Load model_best_meta.json;
  :Load model_best.pt;
  :Encode sequence and infer;
endif
:ResponseComposer.compose(..., model_best_prediction);
stop
@enduml
```

**Mermaid**

```mermaid
flowchart TD
  A([Start]) --> B[Receive chat request]
  B --> C[ChatOrchestrator.process]
  C --> D{predictor enabled?}
  D -->|yes| E[Load model_best_meta.json]
  E --> F[Load model_best.pt]
  F --> G[Encode sequence + infer]
  G --> H[Compose response]
  D -->|no| H
  H --> Z([End])
```

**Giải thích business flow**

- AI inference runtime chỉ chạy khi predictor có artifact hợp lệ.

**Runtime mapping**

- [recommender-ai-service/app/ml/preprocess.py](recommender-ai-service/app/ml/preprocess.py)
- [recommender-ai-service/app/orchestrator.py](recommender-ai-service/app/orchestrator.py)
- [recommender-ai-service/app/services/response_composer.py](recommender-ai-service/app/services/response_composer.py)

---

## 5. Technical Debt Ghi Nhận

- `recommender-ai-service` có naming conflict giữa `app/models.py` và `app/models/`.
- `recommender-ai-service/app/serializers.py` tham chiếu model chưa tồn tại trong runtime package.
- `order-service` và `pay-service` tạo distributed coupling hai chiều.
- `ship-service` có code dead sau return.
- `notification-service` chưa có async worker thật.
- `book_id` legacy naming còn xuất hiện nhiều nơi dù hệ thống đã chuyển sang product-service.
- Nhiều flow cross-service dùng sync HTTP nên có distributed monolith risk.

---

## 6. Proposed Fixes

- Nếu giữ serializer hiện tại của AI service, cần bổ sung thật các model `CustomerBehaviorProfile`, `Recommendation`, `KBEntry`, `ChatSession`, `ChatMessage`.
- Nếu không muốn mở rộng domain, cần sửa serializer và code legacy để chỉ dùng model thật `CustomerProductInteraction` và DTO/schema thay thế.
- Chuẩn hóa naming sang `product_id` trên toàn hệ thống, giữ adapter compatibility cho `book_id` nếu cần.
- Tách orchestration khỏi viewset ở order/payment/shipping thành application service riêng.
- Bổ sung worker async cho notification-service hoặc đổi mô tả kiến trúc cho đúng runtime hiện tại.
- Dọn code chết và thêm test cho checkout/refund/shipment/recommendation flows.
- Quản lý version artifact `model_best.pt` và `model_best_meta.json` rõ ràng hơn.

---

## 7. Kết Luận

Tài liệu này đã gom toàn bộ phần phân tích trước đó vào một file Markdown duy nhất và bổ sung activity diagram theo đúng runtime thật của source code hiện tại. Các diagram đều giữ nguyên nguyên tắc: không bịa service, không bịa model, không vẽ FK cross-service giả, và tách rõ implemented vs proposed extension.

---

## 8. Production Review Theo Góc Nhìn Software Architect

### 8.1 Bảng Phân Tích

| Hạng mục | Đánh giá | Bằng chứng từ source | Tác động production |
|---|---|---|---|
| Monolithic smell còn sót lại | Cao | order-service, pay-service, ship-service, notification-service dùng nhiều sync HTTP và orchestration trong view/saga | khó scale độc lập, dễ lỗi dây chuyền |
| Distributed monolith risk | Rất cao | checkout flow kéo cart -> order -> payment -> shipment -> product -> notification | lỗi lan truyền, khó rollback nhất quán |
| Tight coupling | Cao | auth->user, cart->product, comment->order, ship->order, pay->order, ai->nhiều service | thay đổi một service ảnh hưởng dây chuyền |
| Sync HTTP bottleneck | Cao | phần lớn interaction là requests đồng bộ | tăng latency và giảm availability |
| Saga limitation | Cao | OrderSaga chạy bằng HTTP calls và compensation thủ công | thiếu workflow engine/outbox |
| Event-driven limitation | Cao | order-service có publish event nhưng thiếu consumer/event bus đầy đủ trong source đọc được | event chưa đủ để tách coupling |
| API Gateway limitation | Trung bình-Cao | gateway chủ yếu proxy + auth + rate limit in-memory | scaling ngang bị giới hạn bởi state in-memory |
| Security issue | Trung bình-Cao | secret/JWT config hardcode ở settings; một số route public theo alias; token validation phụ thuộc service khác | khó harden production |
| Scalability bottleneck | Cao | gateway routing sync, AI service làm nhiều bước trong một request | tăng p95 latency |
| Database isolation issue | Trung bình | DB tách theo service nhưng một số external reference trộn giữa schema logic và runtime | dễ hiểu nhầm FK cross-service |
| Technical debt | Rất cao | code dead, legacy naming, serializer mismatch, fat viewset | chi phí bảo trì cao |
| AI pipeline limitation | Cao | artifact-based runtime, best_model phụ thuộc file system | khó versioning và rollout |
| RAG limitation | Trung bình-Cao | FAISS + keyword fallback nội bộ, không có LLM orchestration ngoài | chất lượng phụ thuộc KB/embeddings |
| Neo4j integration limitation | Trung bình | Neo4j dùng như adapter bổ trợ, không thấy pipeline đồng bộ hóa/monitoring đầy đủ | dễ lệch dữ liệu graph |
| Serializer/model mismatch | Rất cao | recommender-ai-service serializers trỏ model chưa có | bug runtime / maintenance hazard |
| Naming inconsistency | Cao | book_id vs product_id, app/models.py vs app/models/ | giảm readability và tăng lỗi tích hợp |
| Fat ViewSet problem | Cao | payment, shipment, order, comment views chứa nhiều business logic | khó test, khó tách layer |
| Missing async worker | Cao | notification-service chưa thấy tasks/worker thật | queue semantics chưa đúng |
| Missing observability | Rất cao | không thấy tracing/metrics/log correlation id chuẩn | khó vận hành production |
| Missing tracing/logging | Rất cao | log phân tán chưa có chuẩn trace context xuyên service | không truy vết được request end-to-end |

### 8.2 Risk Matrix

| Risk | Probability | Impact | Risk Level | Nhận xét |
|---|---:|---:|---|---|
| Checkout chain failure | High | Critical | Red | nhiều sync dependency nối tiếp |
| Payment refund inconsistency | Medium | Critical | Red | compensation thủ công, thiếu atomicity |
| AI response timeout | High | High | Red | pipeline recommendation/RAG/graph khá nặng |
| Gateway overload | Medium | High | Amber | gateway còn in-memory rate limiting |
| Notification loss | Medium | Medium | Amber | chưa có worker async thật |
| Serializer crash in AI service | High | High | Red | model mismatch rõ ràng |
| Graph inconsistency | Medium | Medium | Amber | Neo4j là side system, sync tốt chưa thấy rõ |
| Operational blind spot | High | High | Red | thiếu tracing/metrics chuẩn |

### 8.3 Architectural Notes

- Hệ thống hiện là microservices về mặt deploy boundary, nhưng về runtime vẫn mang nhiều đặc trưng distributed monolith.
- Bounded context đã được chia tương đối rõ: Identity, User, Catalog, Cart, Order, Payment, Shipping, Review, Notification, AI.
- Điểm mạnh lớn nhất là product-service theo clean architecture và DB isolation tương đối tốt.
- Điểm yếu lớn nhất là orchestration sync nhiều tầng trong checkout và AI pipeline.
- AI service là tổ hợp orchestration + ML + RAG + graph; đây là điểm sáng về năng lực nghiệp vụ nhưng cũng là điểm rủi ro vận hành cao nhất.

### 8.4 Maturity Level

- **Current maturity**: khoảng mức **Level 2.5/5**.
- Lý do: đã có phân tách service và DB, nhưng chưa có observability, async worker, workflow engine, contract testing, hay deployment discipline đủ mạnh.
- Đối với production-grade system, đây chưa phải maturity cao dù code base đã có cấu trúc microservice rõ.

### 8.5 Khả Năng Scale

- **Scale theo service riêng lẻ**: trung bình.
- **Scale checkout path**: thấp đến trung bình vì chain sync dài.
- **Scale AI path**: trung bình, nhưng p95/p99 sẽ tăng nhanh nếu KB/Neo4j/model artifact lớn.
- **Scale gateway**: trung bình thấp nếu chưa externalize rate limit/session/state.

### 8.6 Maintainability

- **Đánh giá**: trung bình thấp.
- Lý do: coupling chéo nhiều, fat viewset nhiều, AI serializer mismatch, naming legacy kéo dài.
- Điểm tích cực: product-service có clean architecture tốt, dễ làm mẫu refactor.

### 8.7 Deployability

- **Đánh giá**: trung bình.
- Mỗi service có container riêng, nhưng deploy an toàn còn bị hạn chế bởi artifact ML, hardcoded URL, và thiếu observability.
- Hotfix production sẽ khó nếu không có health/metrics/tracing rõ ràng.

### 8.8 Extensibility

- **Đánh giá**: trung bình.
- Catalog và user-service mở rộng tốt hơn các service còn lại.
- Order/payment/shipping/extensibility thấp hơn vì orchestration logic lẫn trong viewset/saga.
- AI service extensibility cao về ý tưởng, nhưng thấp hơn về implementation hygiene do mismatch model và legacy naming.

### 8.9 Production-Grade Architecture Đề Xuất

1. Dùng API Gateway như edge router thuần, tách auth middleware, rate limit và tracing middleware chuẩn.
2. Tách orchestration business sang application layer hoặc workflow engine cho checkout.
3. Dùng outbox pattern + event bus thật cho order/payment/shipping/notification.
4. Đưa notification sang async worker tiêu chuẩn.
5. Chuẩn hóa contract DTO giữa service thay cho integer reference rời rạc.
6. AI service nên tách 3 lớp rõ: API orchestration, retrieval/recommendation, model runtime/artifact management.
7. Bổ sung OpenTelemetry tracing, structured logging, metrics và correlation id xuyên service.
8. Dùng configuration qua env/secret manager, không hardcode secret hoặc endpoint.

### 8.10 Refactor Roadmap

**Phase 1 - Quick Hardening**

- Chuẩn hóa logging/trace id.
- Xóa code dead và naming legacy nguy hiểm.
- Fix recommender-ai-service serializer/model mismatch.
- Đưa secret và URL sang env/secret manager.

**Phase 2 - Boundary Cleanup**

- Tách business logic khỏi fat ViewSet.
- Rà lại contract giữa order/pay/ship/comment/cart.
- Chuẩn hóa `product_id` thay `book_id` với adapter tương thích.

**Phase 3 - Reliability Upgrade**

- Triển khai outbox/event consumer thật.
- Đưa notification sang worker async.
- Thêm retry/backoff/circuit breaker cho sync HTTP dependency.

**Phase 4 - AI Productionization**

- Version hóa artifact `model_best.pt` và `model_best_meta.json`.
- Tách RAG index lifecycle rõ ràng.
- Thêm fallback strategy và health check cho Neo4j/FAISS/model loader.

**Phase 5 - Platform Maturity**

- Contract testing.
- SLO/SLI cho checkout, auth, AI, notification.
- Observability chuẩn production.
- Canary deploy/rollback strategy.

### 8.11 Recommendation Roadmap

| Ưu tiên | Việc làm | Mục tiêu |
|---|---|---|
| P0 | Fix AI serializer/model mismatch | tránh crash runtime |
| P0 | Bổ sung tracing/logging chuẩn | vận hành được production |
| P0 | Chuẩn hóa env/secret | tăng security |
| P1 | Tách fat ViewSet | dễ test và maintain |
| P1 | Giảm sync coupling checkout | giảm distributed monolith risk |
| P1 | Async hóa notification | tăng throughput |
| P2 | Version hóa artifact AI | dễ deploy/rollback |
| P2 | Chuẩn hóa naming product_id | giảm debt dài hạn |
| P3 | Outbox + consumer | hoàn thiện event-driven |
| P3 | Workflow engine cho Saga | tăng reliability |

---

## 9. Kết Luận Bổ Sung

Ở góc nhìn Software Architect và Production Engineering, hệ thống đã có nền tảng microservices rõ ràng nhưng chưa đạt production-grade maturity. Vấn đề không nằm ở số lượng service, mà nằm ở coupling runtime, khả năng quan sát hệ thống, orchestration sync, và độ sạch của boundary giữa các bounded context. Nếu xử lý được các điểm P0/P1 trong roadmap, hệ thống có thể tiến từ mức prototype nâng cao sang mức production-hardened tốt hơn.
