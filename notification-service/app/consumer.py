"""
RabbitMQ consumer for notification-service.
Listens to order events and sends email notifications.

Run as a management command: python manage.py consume_notifications
"""
import json
import logging
import os
import time

import django
from django.utils import timezone

logger = logging.getLogger(__name__)

RABBITMQ_URL = os.getenv('RABBITMQ_URL', 'amqp://guest:guest@rabbitmq:5672/')
EXCHANGE = 'bookstore'
QUEUE = 'notification.email'
BINDING_KEYS = [
    'order.paid',
    'order.canceled',
    'order.created',
]


def _fmt_price(amount) -> str:
    try:
        return f"{int(float(amount)):,}đ"
    except (TypeError, ValueError):
        return str(amount)


def _build_email(routing_key: str, payload: dict) -> tuple[str, str] | None:
    """Return (subject, message) or None if no email needed."""
    order_id = payload.get('order_id', '?')
    total = _fmt_price(payload.get('total_amount', 0))

    if routing_key == 'order.paid':
        subject = f'✅ Đơn hàng #{order_id} đã được xác nhận'
        message = (
            f"Xin chào!\n\n"
            f"Đơn hàng #{order_id} của bạn đã được xác nhận thành công.\n"
            f"Tổng tiền: {total}\n\n"
            f"Chúng tôi sẽ xử lý và giao hàng sớm nhất có thể.\n"
            f"Cảm ơn bạn đã mua sắm tại CloudBooks! 🛍️"
        )
        return subject, message

    if routing_key == 'order.canceled':
        subject = f'❌ Đơn hàng #{order_id} đã bị hủy'
        message = (
            f"Xin chào!\n\n"
            f"Đơn hàng #{order_id} của bạn đã bị hủy.\n"
            f"Nếu bạn đã thanh toán, hoàn tiền sẽ được xử lý trong 3-5 ngày làm việc.\n\n"
            f"Liên hệ support@cloudbooks.vn nếu cần hỗ trợ."
        )
        return subject, message

    if routing_key == 'order.created':
        subject = f'🛒 Đơn hàng #{order_id} đang chờ xử lý'
        message = (
            f"Xin chào!\n\n"
            f"Chúng tôi đã nhận đơn hàng #{order_id} của bạn.\n"
            f"Tổng tiền: {total}\n\n"
            f"Đơn hàng đang chờ xác nhận thanh toán."
        )
        return subject, message

    return None


def _get_customer_email(customer_id: int) -> str | None:
    """Fetch customer email from user-service."""
    import requests
    user_svc = os.getenv('USER_SERVICE_URL', 'http://user-service:8000')
    try:
        resp = requests.get(f'{user_svc}/api/users/{customer_id}/', timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            return data.get('email') or data.get('username')
    except Exception as exc:
        logger.warning('Could not fetch email for customer %s: %s', customer_id, exc)
    return None


def _handle_message(routing_key: str, payload: dict):
    """Process a single event and send email notification."""
    from app.models import Notification, NotificationChannel, NotificationStatus
    from app.views import _dispatch

    customer_id = payload.get('customer_id')
    if not customer_id:
        logger.warning('No customer_id in payload: %s', payload)
        return

    email_data = _build_email(routing_key, payload)
    if not email_data:
        return

    subject, message = email_data
    # Use email from payload if available, otherwise fetch from user-service
    recipient = (
        payload.get('customer_email')
        or _get_customer_email(customer_id)
        or f'user-{customer_id}@cloudbooks.vn'
    )

    notif = Notification.objects.create(
        user_id=customer_id,
        channel=NotificationChannel.EMAIL,
        recipient=recipient,
        subject=subject,
        message=message,
        status=NotificationStatus.QUEUED,
        metadata={'event': routing_key, 'order_id': payload.get('order_id')},
    )
    _dispatch(notif)
    logger.info(
        'Notification %s → %s [%s] status=%s',
        routing_key, recipient, notif.id, notif.status,
    )


def run_consumer():
    """Blocking consumer loop with reconnect on failure."""
    import pika

    while True:
        try:
            logger.info('Connecting to RabbitMQ: %s', RABBITMQ_URL)
            params = pika.URLParameters(RABBITMQ_URL)
            params.socket_timeout = 5
            conn = pika.BlockingConnection(params)
            ch = conn.channel()

            ch.exchange_declare(exchange=EXCHANGE, exchange_type='topic', durable=True)
            ch.queue_declare(queue=QUEUE, durable=True)
            for key in BINDING_KEYS:
                ch.queue_bind(exchange=EXCHANGE, queue=QUEUE, routing_key=key)

            ch.basic_qos(prefetch_count=1)

            def on_message(ch, method, properties, body):
                try:
                    payload = json.loads(body)
                    logger.info('Received event: %s → %s', method.routing_key, payload)
                    _handle_message(method.routing_key, payload)
                    ch.basic_ack(delivery_tag=method.delivery_tag)
                except Exception as exc:
                    logger.error('Error processing message: %s', exc, exc_info=True)
                    ch.basic_nack(delivery_tag=method.delivery_tag, requeue=False)

            ch.basic_consume(queue=QUEUE, on_message_callback=on_message)
            logger.info('Consumer started. Waiting for events on queue: %s', QUEUE)
            ch.start_consuming()

        except Exception as exc:
            logger.error('RabbitMQ connection error: %s — retrying in 5s', exc)
            time.sleep(5)
