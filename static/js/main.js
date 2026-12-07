/**
 * DAD-SCORE - JavaScript principal
 * Système intelligent d'évaluation des marchés publics
 * Version: 1.0
 */

document.addEventListener('DOMContentLoaded', function() {
    'use strict';

    // ============================================
    // Gestion de la Sidebar
    // ============================================
    const sidebar = document.getElementById('sidebar');
    const sidebarToggle = document.getElementById('sidebarToggle');
    const headerToggle = document.getElementById('headerToggle');

    // Bouton dans la sidebar (pour version mobile)
    if (sidebarToggle) {
        sidebarToggle.addEventListener('click', function(e) {
            e.stopPropagation();
            if (window.innerWidth <= 768) {
                sidebar.classList.toggle('open');
            } else {
                sidebar.classList.toggle('collapsed');
            }
        });
    }

    // Bouton dans l'en-tête (pour mobile)
    if (headerToggle) {
        headerToggle.addEventListener('click', function() {
            sidebar.classList.toggle('open');
        });
    }

    // Fermer la sidebar en cliquant à l'extérieur (mobile)
    document.addEventListener('click', function(e) {
        if (window.innerWidth <= 768) {
            const isClickInside = sidebar.contains(e.target);
            const isToggleClick = headerToggle && headerToggle.contains(e.target);
            if (!isClickInside && !isToggleClick) {
                sidebar.classList.remove('open');
            }
        }
    });

    // ============================================
    // Gestion des messages de notification
    // ============================================
    const messages = document.querySelectorAll('.message');
    messages.forEach(function(message) {
        // Auto-fermeture après 5 secondes
        setTimeout(function() {
            if (message && message.parentElement) {
                message.style.opacity = '0';
                message.style.transform = 'translateY(-10px)';
                setTimeout(function() {
                    if (message.parentElement) {
                        message.remove();
                    }
                }, 300);
            }
        }, 5000);
    });

    // ============================================
    // Gestion de la date dans l'en-tête
    // ============================================
    const dateElement = document.querySelector('.header-date span');
    if (dateElement) {
        const now = new Date();
        const options = { 
            weekday: 'long', 
            year: 'numeric', 
            month: 'long', 
            day: 'numeric' 
        };
        dateElement.textContent = now.toLocaleDateString('fr-FR', options);
    }

    // ============================================
    // Gestion du menu actif
    // ============================================
    const currentPath = window.location.pathname;
    const navItems = document.querySelectorAll('.nav-item');
    navItems.forEach(function(item) {
        const href = item.getAttribute('href');
        if (href && currentPath.includes(href) && href !== '/') {
            navItems.forEach(function(nav) {
                nav.classList.remove('active');
            });
            item.classList.add('active');
        }
    });

    // ============================================
    // Gestion des fichiers uploadés (feedback visuel)
    // ============================================
    const fileInputs = document.querySelectorAll('input[type="file"]');
    fileInputs.forEach(function(input) {
        input.addEventListener('change', function() {
            const dropzone = this.closest('.upload-dropzone');
            if (dropzone) {
                const fileName = this.files[0] ? this.files[0].name : null;
                const pElements = dropzone.querySelectorAll('p');
                if (fileName && pElements.length > 0) {
                    pElements[0].textContent = 'Fichier sélectionné : ' + fileName;
                }
            }
        });
    });

    // ============================================
    // Gestion de la conversation (chat)
    // ============================================
    const chatMessages = document.getElementById('chatMessages');
    if (chatMessages) {
        // Scroll automatique vers le bas
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    // Focus automatique sur le champ de message
    const messageInput = document.getElementById('message');
    if (messageInput && document.querySelector('.chat-form')) {
        messageInput.focus();
    }

    // ============================================
    // Gestion des notifications
    // ============================================
    const notifBadge = document.querySelector('.notification-badge');
    if (notifBadge) {
        const count = parseInt(notifBadge.textContent) || 0;
        if (count === 0) {
            notifBadge.style.display = 'none';
        }
    }

    // ============================================
    // Raccourcis clavier
    // ============================================
    document.addEventListener('keydown', function(e) {
        // Ctrl + / pour toggle sidebar
        if (e.ctrlKey && e.key === '/') {
            e.preventDefault();
            if (window.innerWidth <= 768) {
                sidebar.classList.toggle('open');
            } else {
                sidebar.classList.toggle('collapsed');
            }
        }
        
        // Échap pour fermer la sidebar en mobile
        if (e.key === 'Escape' && window.innerWidth <= 768) {
            sidebar.classList.remove('open');
        }
    });

    // ============================================
    // Gestion des suggestions de chat
    // ============================================
    const suggestionBtns = document.querySelectorAll('.suggestion-btn');
    suggestionBtns.forEach(function(btn) {
        btn.addEventListener('click', function() {
            const message = this.dataset.message;
            const input = document.getElementById('message');
            if (input && message) {
                input.value = message;
                input.focus();
                // Déclencher l'événement input pour les frameworks
                const event = new Event('input', { bubbles: true });
                input.dispatchEvent(event);
            }
        });
    });

    // ============================================
    // Détection des changements de taille d'écran
    // ============================================
    let resizeTimeout;
    window.addEventListener('resize', function() {
        clearTimeout(resizeTimeout);
        resizeTimeout = setTimeout(function() {
            if (window.innerWidth > 768) {
                sidebar.classList.remove('open');
            }
        }, 250);
    });

    // ============================================
    // Fonction de debounce pour les événements
    // ============================================
    function debounce(func, wait) {
        let timeout;
        return function executedFunction() {
            const context = this;
            const args = arguments;
            const later = function() {
                clearTimeout(timeout);
                func.apply(context, args);
            };
            clearTimeout(timeout);
            timeout = setTimeout(later, wait);
        };
    }

    // ============================================
    // Console informative
    // ============================================
    console.log('%c DAD-SCORE v1.0 ', 'background: #2C3E6B; color: #ffffff; padding: 8px 16px; border-radius: 4px; font-weight: bold;');
    console.log('%c Système intelligent d\'évaluation des marchés publics ', 'color: #4a6fa5; font-style: italic;');

    console.log('🔧 Application prête !');
});

// ============================================
// Fonctions utilitaires globales
// ============================================

/**
 * Formate une date en chaîne lisible
 * @param {Date|string} date - La date à formater
 * @param {string} format - Format optionnel (par défaut: 'fr-FR')
 * @returns {string} Date formatée
 */
function formatDate(date, format = 'fr-FR') {
    const d = new Date(date);
    if (isNaN(d.getTime())) return 'Date invalide';
    return d.toLocaleDateString(format, {
        year: 'numeric',
        month: 'long',
        day: 'numeric',
        hour: '2-digit',
        minute: '2-digit'
    });
}

/**
 * Truncate un texte avec une longueur maximale
 * @param {string} text - Le texte à tronquer
 * @param {number} maxLength - Longueur maximale
 * @param {string} suffix - Suffixe à ajouter (défaut: '...')
 * @returns {string} Texte tronqué
 */
function truncateText(text, maxLength = 100, suffix = '...') {
    if (!text) return '';
    if (text.length <= maxLength) return text;
    return text.substring(0, maxLength) + suffix;
}

/**
 * Génère un identifiant unique
 * @param {number} length - Longueur de l'ID
 * @returns {string} ID généré
 */
function generateId(length = 8) {
    const chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789';
    let result = '';
    for (let i = 0; i < length; i++) {
        result += chars.charAt(Math.floor(Math.random() * chars.length));
    }
    return result;
}

/**
 * Vérifie si une chaîne est un email valide
 * @param {string} email - L'email à vérifier
 * @returns {boolean} True si valide
 */
function isValidEmail(email) {
    const re = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
    return re.test(email);
}

/**
 * Vérifie si une chaîne est un PDF (par extension)
 * @param {string} filename - Nom du fichier
 * @returns {boolean} True si c'est un PDF
 */
function isPDF(filename) {
    if (!filename) return false;
    return filename.toLowerCase().endsWith('.pdf');
}

// Exporter les fonctions utilitaires
window.DADSCORE = {
    formatDate: formatDate,
    truncateText: truncateText,
    generateId: generateId,
    isValidEmail: isValidEmail,
    isPDF: isPDF
};