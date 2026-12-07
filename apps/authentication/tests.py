from django.contrib.auth import get_user_model
from django.contrib.auth import authenticate
from django.test import TestCase


class EmailAuthenticationTests(TestCase):
    def test_authenticate_with_email(self):
        User = get_user_model()
        user = User.objects.create_user(
            username='testuser',
            email='test@example.com',
            password='secret123'
        )

        authenticated_user = authenticate(username='test@example.com', password='secret123')

        self.assertIsNotNone(authenticated_user)
        self.assertEqual(authenticated_user.pk, user.pk)
