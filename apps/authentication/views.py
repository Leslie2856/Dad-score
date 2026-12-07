"""
Views pour l'application d'authentification DAD-SCORE.
Gère la connexion et la déconnexion des utilisateurs.
"""
from django.shortcuts import render, redirect
from django.contrib.auth import authenticate, login, logout
from django.contrib import messages
from django.views.decorators.csrf import csrf_protect
from django.http import HttpResponseRedirect
from django.urls import reverse


# Le backend personnalisé permet la connexion via email.


@csrf_protect
def login_view(request):
    """
    Vue pour la page de connexion.
    Authentifie l'utilisateur avec email et mot de passe.
    
    Args:
        request: Objet HttpRequest
        
    Returns:
        HttpResponse: Page de connexion ou redirection vers le dashboard
    """
    # Si l'utilisateur est déjà connecté, rediriger vers le dashboard
    if request.user.is_authenticated:
        return HttpResponseRedirect(reverse('dashboard:dashboard'))
    
    if request.method == 'POST':
        # Récupération des identifiants depuis le formulaire
        email = request.POST.get('email', '')
        password = request.POST.get('password', '')

        # Authentification avec email (Django utilise username par défaut)
        # On utilise email comme username
        user = authenticate(request, username=email, password=password)

        if user is not None:
            # Connexion réussie
            login(request, user)
            messages.success(request, 'Connexion réussie ! Bienvenue sur DAD-SCORE.')
            return redirect('dashboard:dashboard')
        else:
            # Échec de l'authentification
            messages.error(request, 'Email ou mot de passe incorrect.')
            return render(request, 'authentication/login.html', {
                'email': email
            })
    
    # Affichage du formulaire de connexion
    return render(request, 'authentication/login.html')


def logout_view(request):
    """
    Vue pour la déconnexion.
    
    Args:
        request: Objet HttpRequest
        
    Returns:
        HttpResponse: Redirection vers la page de connexion
    """
    logout(request)
    messages.info(request, 'Vous avez été déconnecté.')
    return redirect('authentication:login')