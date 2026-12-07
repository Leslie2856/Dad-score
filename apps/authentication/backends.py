from django.contrib.auth.backends import ModelBackend
from django.contrib.auth import get_user_model


class EmailBackend(ModelBackend):
    def authenticate(self, request, username=None, password=None, **kwargs):
        UserModel = get_user_model()

        if username is None:
            username = kwargs.get(UserModel.USERNAME_FIELD)
        if not username or password is None:
            return None

        if '@' in username:
            # Plusieurs comptes peuvent partager le même email : on teste
            # le mot de passe sur chacun au lieu de planter avec .get().
            users = UserModel._default_manager.filter(email__iexact=username).order_by('pk')
            if not users.exists():
                # Hash factice pour limiter les attaques par mesure de temps
                UserModel().set_password(password)
                return None
            for user in users:
                if user.check_password(password) and self.user_can_authenticate(user):
                    return user
            return None

        return super().authenticate(request, username=username, password=password, **kwargs)
