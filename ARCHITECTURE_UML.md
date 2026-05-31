# Architecture UML — Bookstore Microservices

## Phân tích: Auth-Service vs User-Service

### Vai trò hiện tại
- **auth-service**: Identity provider — lưu credentials (password hash), phát JWT, revoke token, validate token cho API Gateway.
- **user-service**: Domain profile — lưu thông tin người dùng (role, address, job), cung cấp RBAC, dashboard manager.

### Nên tách hay dùng AbstractUser?

**Giữ tách (kiến trúc hiện tại) — khuyến nghị:**
- Đúng với nguyên tắc Single Responsibility: auth-service chỉ lo authentication, user-service lo domain data.
- Scale độc lập: auth-service có thể scale riêng khi traffic login cao.
- Dễ thay thế auth provider (OAuth2, SSO) mà không đụng user-service.
- Phù hợp microservices — AbstractUser gắn chặt Django ORM, phá vỡ ranh giới service.

**Nhược điểm hiện tại cần cải thiện:**
- `register` trong auth-service gọi HTTP sang user-service → tight coupling đồng bộ.
- Nên dùng event (RabbitMQ `user.registered`) thay vì HTTP call trực tiếp.

---

## Class Diagrams

### 1. auth-service

```plantuml
@startuml auth-service-class
skinparam classAttributeIconSize 0
skinparam backgroundColor #FAFAFA

class AuthUser {
  +id: int
  +username: str
  +email: str
  +password_hash: str
  +role: UserRole
  +service_user_id: int
  +is_active: bool
  +created_at: datetime
  +last_login: datetime
  --
  +set_password(raw: str)
  +check_password(raw: str): bool
}

class RevokedToken {
  +id: int
  +jti: str
  +revoked_at: datetime
}

enum UserRole {
  CUSTOMER
  STAFF
  MANAGER
  ADMIN
}

class JwtUtils {
  +generate_tokens(user): (access, refresh)
  +decode_token(token): dict
  +validate_access_token(token): dict
}

class AuthViews {
  +register(request): Response
  +login(request): Response
  +refresh_token(request): Response
  +logout(request): Response
  +validate(request): Response
}

AuthUser --> UserRole
AuthViews --> AuthUser
AuthViews --> RevokedToken
AuthViews --> JwtUtils
@enduml
```

---

### 2. user-service

```plantuml
@startuml user-service-class
skinparam classAttributeIconSize 0

class UserAccount {
  +id: int
  +username: str
  +email: str
  +role: UserRole
  +address: Address
  +job: Job
  +cart_id: int
  +created_at: datetime
}

class Address {
  +id: int
  +street: str
  +city: str
  +country: str
}

class Job {
  +id: int
  +title: str
  +company: str
}

enum UserRole {
  MANAGER
  STAFF
  CUSTOMER
}

class UserAccountViewSet {
  +list()
  +retrieve()
  +create()
  +update()
  +destroy()
  +me()
}

class CustomerViewSet {
  +list()
  +retrieve()
}

class StaffViewSet {
  +list()
  +retrieve()
}

class ManagerViewSet {
  +list()
  +retrieve()
}

class ManagerDashboard {
  +dashboard()
  +sales_report()
  +inventory_report()
  +shipping_report()
  +update_inventory()
  +inventory_logs()
}

UserAccount --> UserRole
UserAccount --> Address
UserAccount --> Job
UserAccountViewSet --> UserAccount
CustomerViewSet --> UserAccount
StaffViewSet --> UserAccount
ManagerViewSet --> UserAccount
ManagerDashboard ..> UserAccount : uses
@enduml
```

---

### 3. api-gateway

```plantuml
@startuml api-gateway-class
skinparam classAttributeIconSize 0

class ApiGateway {
  +SERVICE_MAP: dict
  +PUBLIC_ROUTES: set
  +RATE_LIMIT: int = 120
  +RATE_WINDOW: int = 60
  --
  +api_proxy(request, path): Response
  +health(request): Response
  +metrics(request): Response
}

class RateLimiter {
  -_rate_windows: dict
  -_rate_lock: Lock
  +is_rate_limited(ip: str): bool
}

class JwtValidator {
  +validate_jwt(token: str): (bool, payload|error)
}

class ServiceRouter {
  +route(service_alias: str): str
  +build_url(service, path): str
}

class MetricsCollector {
  +total_requests: int
  +total_errors: int
  +rate_limited: int
  +auth_failures: int
  +by_service: dict
  +inc(key, service?)
}

ApiGateway --> RateLimiter
ApiGateway --> JwtValidator
ApiGateway --> ServiceRouter
ApiGateway --> MetricsCollector
JwtValidator ..> "auth-service" : POST /api/auth/validate/
@enduml
```

---

### 4. product-service (DDD)

```plantuml
@startuml product-service-class
skinparam classAttributeIconSize 0

package "Infrastructure (ORM)" {
  class ProductModel {
    +id: int
    +name: str
    +sku: str
    +price: decimal
    +stock: int
    +description: str
    +cover_image: str
    +attributes: JSON
    +is_active: bool
    +created_at: datetime
    +updated_at: datetime
  }

  class CategoryModel {
    +id: int
    +name: str
    +slug: str
    +description: str
    +icon: str
    +created_at: datetime
  }

  class BrandModel {
    +id: int
    +name: str
    +slug: str
    +logo_url: str
  }

  class ProductTypeModel {
    +id: int
    +name: str
  }

  class VariantModel {
    +id: int
    +name: str
    +sku: str
    +price: decimal
    +stock: int
    +attributes: JSON
  }
}

package "Application" {
  class ProductService {
    +create_product(cmd): Product
    +update_product(cmd): Product
    +get_product(id): Product
    +list_products(query): list
    +filter_products(query): list
    +create_variant(cmd): Variant
  }
}

package "Presentation" {
  class ProductAPI {
    +list()
    +retrieve()
    +create()
    +update()
    +partial_update()
  }
}

ProductModel --> CategoryModel
ProductModel --> BrandModel
ProductModel --> ProductTypeModel
VariantModel --> ProductModel
CategoryModel --> CategoryModel : parent (self-ref)
ProductAPI --> ProductService
ProductService --> ProductModel
@enduml
```

---

### 5. cart-service

```plantuml
@startuml cart-service-class
skinparam classAttributeIconSize 0

class Cart {
  +id: int
  +customer_id: int
  +created_at: datetime
  +updated_at: datetime
}

class CartItem {
  +id: int
  +book_id: int
  +quantity: int
  +price_at_add: decimal
}

class CartViewSet {
  +list()
  +retrieve()
  +create()
  +add_item()
  +update_item_quantity()
  +remove_item()
  +clear()
}

Cart "1" *-- "0..*" CartItem
CartViewSet --> Cart
CartViewSet --> CartItem
@enduml
```

---

### 6. order-service

```plantuml
@startuml order-service-class
skinparam classAttributeIconSize 0

class Order {
  +id: int
  +customer_id: int
  +total_amount: decimal
  +status: OrderStatus
  +shipping_address: str
  +created_at: datetime
}

class OrderItem {
  +id: int
  +book_id: int
  +quantity: int
  +price: decimal
}

enum OrderStatus {
  PENDING
  PAID
  SHIPPED
  CANCELED
}

class OrderSaga {
  -order: Order
  -items: list
  -cart_id: int
  -payment_method: str
  -shipping_address: str
  -payment_id: int
  -shipment_id: int
  --
  +execute(): dict
  -_step_reserve_payment()
  -_step_reserve_shipping()
  -_step_confirm_order()
  -_step_clear_cart()
  -_step_update_stock()
  -_compensate(failed_step)
}

class EventBus {
  +publish(routing_key, payload)
  +publish_order_created(order, items)
  +publish_order_paid(order, email?)
  +publish_order_canceled(order, email?)
}

class OrderViewSet {
  +list()
  +retrieve()
  +create()
  +cancel()
}

Order --> OrderStatus
Order "1" *-- "1..*" OrderItem
OrderViewSet --> Order
OrderViewSet --> OrderSaga
OrderViewSet --> EventBus
OrderSaga ..> "pay-service" : POST /api/payments/process/
OrderSaga ..> "ship-service" : POST /api/shipments/create_shipment/
OrderSaga ..> "cart-service" : POST /api/carts/{id}/update_item_quantity/
OrderSaga ..> "product-service" : PATCH /api/products/{id}/
@enduml
```

---

### 7. pay-service

```plantuml
@startuml pay-service-class
skinparam classAttributeIconSize 0

class Payment {
  +id: int
  +order_id: int
  +amount: decimal
  +status: PaymentStatus
  +payment_method: str
  +transaction_id: str
  +created_at: datetime
  +updated_at: datetime
}

enum PaymentStatus {
  PENDING
  SUCCESS
  FAILED
  REFUNDED
}

class PaymentViewSet {
  +list()
  +retrieve()
  +process()
  +refund()
  +by_order()
}

Payment --> PaymentStatus
PaymentViewSet --> Payment
@enduml
```

---

### 8. ship-service

```plantuml
@startuml ship-service-class
skinparam classAttributeIconSize 0

class Shipment {
  +id: int
  +order_id: int
  +status: ShipmentStatus
  +shipping_address: str
  +tracking_number: str
  +shipping_method: str
  +estimated_delivery: date
  +created_at: datetime
  +updated_at: datetime
}

enum ShipmentStatus {
  PENDING
  PROCESSING
  SHIPPED
  DELIVERED
  CANCELLED
}

class ShipmentViewSet {
  +list()
  +retrieve()
  +create_shipment()
  +update()
}

Shipment --> ShipmentStatus
ShipmentViewSet --> Shipment
@enduml
```

---

### 9. notification-service

```plantuml
@startuml notification-service-class
skinparam classAttributeIconSize 0

class Notification {
  +id: int
  +user_id: int
  +channel: NotificationChannel
  +recipient: str
  +subject: str
  +message: str
  +status: NotificationStatus
  +metadata: JSON
  +created_at: datetime
  +processed_at: datetime
}

enum NotificationStatus {
  QUEUED
  SENT
  FAILED
}

enum NotificationChannel {
  EMAIL
  SMS
}

class RabbitMQConsumer {
  +EXCHANGE: str = "bookstore"
  +QUEUE: str = "notification.email"
  +BINDING_KEYS: list
  --
  +start_consuming()
  -_on_message(ch, method, props, body)
  -_build_email(routing_key, payload): (subject, msg)
  -_get_customer_email(customer_id): str
  -_send_email(recipient, subject, message)
}

class ConsumeNotificationsCommand {
  +handle()
}

Notification --> NotificationStatus
Notification --> NotificationChannel
RabbitMQConsumer --> Notification
ConsumeNotificationsCommand --> RabbitMQConsumer
@enduml
```

---

### 10. comment-rate-service

```plantuml
@startuml comment-rate-service-class
skinparam classAttributeIconSize 0

class Comment {
  +id: int
  +customer_id: int
  +book_id: int
  +content: str
  +rating: int  ' 1-5
  +helpful_count: int
  +created_at: datetime
  +updated_at: datetime
}

class CommentViewSet {
  +list()
  +retrieve()
  +create()
  +update()
  +destroy()
  +mark_helpful()
}

CommentViewSet --> Comment
@enduml
```

---

### 11. recommender-ai-service

```plantuml
@startuml recommender-ai-service-class
skinparam classAttributeIconSize 0

class CustomerProductInteraction {
  +id: int
  +customer_id: int
  +product_id: int
  +interaction_type: str
  +rating: int
  +count: int
  +timestamp: datetime
  +category: str
  +price_range: int
  --
  +weighted_score(): float
}

class Orchestrator {
  +handle_chat(session_id, user_id, message): dict
}

class IntentDetector {
  +detect(message): Intent
}

class EntityExtractor {
  +extract(message): Entities
}

class RAGRetrieval {
  +retrieve(query): list[KBEntry]
}

class RecommendationService {
  +recommend(user_id, context): list[Product]
}

class BehaviorAnalysis {
  +analyze(user_id): BehaviorProfile
}

class ResponseComposer {
  +compose(intent, entities, context): str
}

class Neo4jAdapter {
  +query(cypher): list
  +build_graph(data)
}

class LSTMModel {
  +predict(sequence): tensor
  +load(path)
}

Orchestrator --> IntentDetector
Orchestrator --> EntityExtractor
Orchestrator --> RAGRetrieval
Orchestrator --> RecommendationService
Orchestrator --> BehaviorAnalysis
Orchestrator --> ResponseComposer
RecommendationService --> Neo4jAdapter
RecommendationService --> LSTMModel
RecommendationService --> CustomerProductInteraction
@enduml
```

---

## Sequence Diagrams

### SEQ-1: Register Flow

```plantuml
@startuml seq-register
skinparam sequenceMessageAlign center

actor Client
participant "API Gateway" as GW
participant "auth-service" as Auth
participant "user-service" as User
participant "cart-service" as Cart

Client -> GW: POST /api/auth/register/\n{username, email, password, role}
note right of GW: PUBLIC_ROUTE — no JWT check
GW -> Auth: POST /api/auth/register/
Auth -> Auth: Validate input\nCheck duplicate username/email
Auth -> User: POST /api/users/\n{username, email, role}
User -> Cart: POST /api/carts/\n{customer_id} (if CUSTOMER)
Cart --> User: {cart_id}
User --> Auth: {id, cart_id}
Auth -> Auth: Create AuthUser\nHash password\nGenerate JWT pair
Auth --> GW: 201 {access_token, refresh_token, user}
GW --> Client: 201 {access_token, refresh_token, user}
@enduml
```

---

### SEQ-2: Login & JWT Validation Flow

```plantuml
@startuml seq-login-validate
skinparam sequenceMessageAlign center

actor Client
participant "API Gateway" as GW
participant "auth-service" as Auth
participant "user-service" as User

== Login ==
Client -> GW: POST /api/auth/login/\n{username, password}
GW -> Auth: POST /api/auth/login/
Auth -> Auth: Lookup AuthUser\ncheck_password()
Auth -> User: GET /api/users/{service_user_id}/
User --> Auth: {cart_id, ...}
Auth -> Auth: Generate JWT pair\nUpdate last_login
Auth --> GW: 200 {access_token, refresh_token, user}
GW --> Client: 200 {access_token, refresh_token}

== Subsequent Protected Request ==
Client -> GW: GET /api/orders/\nAuthorization: Bearer <token>
GW -> Auth: POST /api/auth/validate/\n{token}
Auth -> Auth: decode_token()\nCheck RevokedToken
Auth --> GW: 200 {valid: true, payload}
GW -> GW: Inject headers:\nX-User-Id, X-User-Role,\nX-Username, X-Service-User-Id
GW -> "order-service": GET /api/orders/\n[with injected headers]
"order-service" --> GW: 200 {orders}
GW --> Client: 200 {orders}
@enduml
```

---

### SEQ-3: Order Creation Saga

```plantuml
@startuml seq-order-saga
skinparam sequenceMessageAlign center

actor Client
participant "API Gateway" as GW
participant "order-service" as Order
participant "pay-service" as Pay
participant "ship-service" as Ship
participant "cart-service" as Cart
participant "product-service" as Product
participant "RabbitMQ" as MQ
participant "notification-service" as Notif
participant "user-service" as User

Client -> GW: POST /api/orders/\n{cart_id, payment_method, shipping_address}
GW -> Order: POST /api/orders/ [+X-User headers]
Order -> Order: Create Order (PENDING)\nBuild OrderItems from cart

Order -> Pay: POST /api/payments/process/\n{order_id, amount, method}
Pay --> Order: 201 {payment_id, status: success}

Order -> Ship: POST /api/shipments/create_shipment/\n{order_id, address}
Ship --> Order: 201 {shipment_id}

Order -> Order: Update status → PAID
Order -> Cart: POST /api/carts/{id}/update_item_quantity/\n{quantity: 0} (clear)
Order -> Product: PATCH /api/products/{id}/\n{stock: new_stock}

Order -> MQ: publish("order.paid", {order_id, customer_id, total})
MQ -> Notif: consume("order.paid")
Notif -> User: GET /api/users/{customer_id}/
User --> Notif: {email}
Notif -> Notif: Send email\nSave Notification(SENT)

Order --> GW: 201 {order, steps}
GW --> Client: 201 {order}
@enduml
```

---

### SEQ-4: Saga Compensation (Payment Failure)

```plantuml
@startuml seq-saga-compensation
skinparam sequenceMessageAlign center

actor Client
participant "order-service" as Order
participant "pay-service" as Pay
participant "ship-service" as Ship
participant "RabbitMQ" as MQ

Client -> Order: POST /api/orders/
Order -> Order: Create Order (PENDING)
Order -> Pay: POST /api/payments/process/
Pay --> Order: 402 Payment Failed

Order -> Order: SagaException("reserve_payment")\nOrder.status → CANCELED
note right of Order: No compensation needed\n(payment never succeeded)

Order -> MQ: publish("order.canceled", {...})
Order --> Client: 400 {error: "Payment failed", steps}

== Compensation when Shipping fails ==
Order -> Pay: POST /api/payments/process/ ✓
Order -> Ship: POST /api/shipments/create_shipment/
Ship --> Order: 500 Error

Order -> Order: SagaException("reserve_shipping")
Order -> Pay: POST /api/payments/{id}/refund/
Pay --> Order: 200 Refunded
Order -> Order: Order.status → CANCELED
Order --> Client: 400 {error, steps}
@enduml
```

---

### SEQ-5: Token Refresh & Logout

```plantuml
@startuml seq-refresh-logout
skinparam sequenceMessageAlign center

actor Client
participant "API Gateway" as GW
participant "auth-service" as Auth

== Refresh Token ==
Client -> GW: POST /api/auth/refresh/\n{refresh_token}
GW -> Auth: POST /api/auth/refresh/
Auth -> Auth: decode_token()\nCheck type == "refresh"\nCheck RevokedToken
Auth -> Auth: Generate new (access, refresh)\nRevoke old refresh JTI
Auth --> GW: 200 {access_token, refresh_token}
GW --> Client: 200 {access_token, refresh_token}

== Logout ==
Client -> GW: POST /api/auth/logout/\nAuthorization: Bearer <token>
GW -> Auth: POST /api/auth/logout/
Auth -> Auth: decode_token()\nRevokedToken.create(jti)
Auth --> GW: 200 {message: "Logged out"}
GW --> Client: 200
@enduml
```

---

## Activity Diagrams

### ACT-1: API Gateway Request Processing

```plantuml
@startuml act-gateway
skinparam backgroundColor #FAFAFA

start
:Nhận HTTP Request;
:Extract client IP;

if (Rate limit exceeded?) then (yes)
  :Return 429 Too Many Requests;
  stop
else (no)
endif

:Parse service alias từ path;

if (service alias known?) then (no)
  :Return 404 Unknown Route;
  stop
else (yes)
endif

if (PUBLIC_ROUTE?) then (yes)
  :Forward request trực tiếp;
else (no)
  :Extract Bearer token;
  if (token present?) then (no)
    :Return 401 Authentication Required;
    stop
  else (yes)
  endif
  :POST /api/auth/validate/ → auth-service;
  if (token valid?) then (no)
    :Return 401 Invalid/Expired;
    stop
  else (yes)
    :Inject X-User-Id, X-User-Role,\nX-Username, X-Service-User-Id;
  endif
endif

:Forward request to upstream service;
:Log request (method, path, service, latency, status);
if (status >= 500?) then (yes)
  :Increment error counter;
endif
:Return upstream response to client;
stop
@enduml
```

---

### ACT-2: Order Saga Execution

```plantuml
@startuml act-order-saga
skinparam backgroundColor #FAFAFA

start
:Nhận POST /api/orders/;
:Validate customer headers;
:Fetch cart items;
:Create Order (PENDING);

:Step 1: Reserve Payment;
if (Payment success?) then (no)
  :SagaException → CANCELED;
  :Publish order.canceled;
  :Return 400;
  stop
else (yes)
endif

:Step 2: Reserve Shipping;
if (Shipping success?) then (no)
  :Refund payment;
  :Order → CANCELED;
  :Publish order.canceled;
  :Return 400;
  stop
else (yes)
endif

:Step 3: Order → PAID;
:Step 4: Clear cart;
:Step 5: Update product stock;
:Publish order.paid → RabbitMQ;
:Return 201 {order, steps};
stop
@enduml
```

---

### ACT-3: Notification Consumer

```plantuml
@startuml act-notification
skinparam backgroundColor #FAFAFA

start
:Start consume_notifications command;
:Connect to RabbitMQ;
:Bind queue "notification.email"\nto exchange "bookstore"\nkeys: order.paid, order.canceled, order.created;

repeat
  :Wait for message;
  :Parse routing_key + payload;
  :Build (subject, message) từ routing_key;
  if (email template found?) then (no)
    :ACK message (skip);
  else (yes)
    :GET /api/users/{customer_id}/ → user-service;
    if (email found?) then (yes)
      :Send email via SMTP;
      if (send success?) then (yes)
        :Save Notification(SENT);
      else (no)
        :Save Notification(FAILED);
      endif
    else (no)
      :Save Notification(FAILED)\n"no email";
    endif
    :ACK message;
  endif
repeat while (consumer running?)
stop
@enduml
```

---

### ACT-4: AI Recommendation Chat

```plantuml
@startuml act-ai-chat
skinparam backgroundColor #FAFAFA

start
:Nhận POST /api/v1/chat/\n{session_id, user_id, message};

:IntentDetector.detect(message);
note right: RECOMMEND / ORDER_SUPPORT\n/ GENERAL / GREETING

if (intent == RECOMMEND?) then (yes)
  :EntityExtractor.extract(message)\n→ {genre, author, price_range};
  fork
    :RAGRetrieval.retrieve(query)\n→ KB entries;
  fork again
    :RecommendationService.recommend(user_id)\n→ ML + Graph results;
  fork again
    :BehaviorAnalysis.analyze(user_id)\n→ behavior profile;
  end fork
  :Merge results;
else if (intent == ORDER_SUPPORT?) then (yes)
  :OrderSupportService.handle(user_id, entities);
else (GENERAL/GREETING)
  :RAGRetrieval.retrieve(message);
endif

:ResponseComposer.compose(intent, data);
:Save CustomerProductInteraction;
:Return {reply, recommendations};
stop
@enduml
```
