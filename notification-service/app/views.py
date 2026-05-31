import logging

from django.core.mail import send_mail
from django.conf import settings
from django.utils import timezone
from rest_framework import status, viewsets
from rest_framework.decorators import action, api_view
from rest_framework.response import Response

from .models import Notification, NotificationChannel, NotificationStatus
from .serializers import NotificationSerializer

logger = logging.getLogger(__name__)


def _send_email(notif: Notification) -> bool:
    """Send email and return True on success."""
    try:
        send_mail(
            subject=notif.subject or 'Thông báo từ CloudBooks',
            message=notif.message,
            from_email=settings.DEFAULT_FROM_EMAIL,
            recipient_list=[notif.recipient],
            fail_silently=False,
        )
        return True
    except Exception as exc:
        logger.error('Failed to send email to %s: %s', notif.recipient, exc)
        return False


def _dispatch(notif: Notification):
    """Dispatch notification via the appropriate channel and update status."""
    success = False
    if notif.channel == NotificationChannel.EMAIL:
        success = _send_email(notif)
    else:
        # Other channels (SMS, etc.) not implemented yet
        logger.warning('Channel %s not implemented, skipping send', notif.channel)
        success = False

    notif.status = NotificationStatus.SENT if success else NotificationStatus.FAILED
    notif.processed_at = timezone.now()
    notif.save(update_fields=['status', 'processed_at'])


class NotificationViewSet(viewsets.ModelViewSet):
    queryset = Notification.objects.all()
    serializer_class = NotificationSerializer

    def create(self, request, *args, **kwargs):
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        notification = serializer.save(status=NotificationStatus.QUEUED)

        # Auto-dispatch immediately after creation
        _dispatch(notification)

        return Response(
            {'queued': True, 'sent': notification.status == NotificationStatus.SENT,
             'data': self.get_serializer(notification).data},
            status=status.HTTP_201_CREATED,
        )

    @action(detail=True, methods=['post'])
    def send(self, request, pk=None):
        """Manually re-trigger sending for a queued/failed notification."""
        notif = self.get_object()
        _dispatch(notif)
        return Response({'sent': notif.status == NotificationStatus.SENT, 'id': notif.id})


@api_view(['GET'])
def health(request):
    return Response({'service': 'notification-service', 'status': 'healthy'})
