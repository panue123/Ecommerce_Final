from django.core.management.base import BaseCommand
from app.consumer import run_consumer


class Command(BaseCommand):
    help = 'Start RabbitMQ consumer for notification events'

    def handle(self, *args, **options):
        self.stdout.write('Starting notification consumer...')
        run_consumer()
