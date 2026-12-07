from django.contrib.auth import get_user_model
from django.test import TestCase
from django.urls import reverse


class ChatViewTests(TestCase):
    def test_chat_page_renders_for_authenticated_user(self):
        User = get_user_model()
        user = User.objects.create_user(username='tester', password='secret123')

        self.client.force_login(user)
        response = self.client.get(reverse('dashboard:chat'))

        self.assertEqual(response.status_code, 200)
