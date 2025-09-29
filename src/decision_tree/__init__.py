"""
Biblioteca de implementação de árvores de decisão do zero.

Implementa os algoritmos ID3, C4.5 e CART para classificação,
aplicados especificamente ao dataset Titanic.

Modules:
    id3: Implementação do algoritmo ID3
    c45: Implementação do algoritmo C4.5  
    cart: Implementação do algoritmo CART
    utils: Utilitários para preprocessing, métricas e visualização
"""

from .id3 import ID3
from .c45 import C45
from .cart import CART

__version__ = "1.0.0"
__author__ = "Sistema de Árvores de Decisão"

__all__ = ['ID3', 'C45', 'CART']
