"""
Módulo de utilitários para árvores de decisão.

Contém funções auxiliares para:
- Preprocessamento de dados
- Cálculo de métricas de impureza
- Busca de melhores splits
- Visualização de árvores
"""

from .preprocessing import load_titanic, clean_titanic, discretize_for_id3, split_data
from .impurity import entropy, information_gain, gain_ratio, gini, gini_gain
from .split_search import best_split_categorical, best_split_continuous, choose_best_attribute
from .visualization import tree_to_text, tree_to_rules, save_tree_text, plot_tree_networkx, plot_tree_graphviz

__all__ = [
    # Preprocessing
    'load_titanic', 'clean_titanic', 'discretize_for_id3', 'split_data',
    # Impurity measures
    'entropy', 'information_gain', 'gain_ratio', 'gini', 'gini_gain',
    # Split search
    'best_split_categorical', 'best_split_continuous', 'choose_best_attribute',
    # Visualization
    'tree_to_text', 'tree_to_rules', 'save_tree_text', 'plot_tree_networkx', 'plot_tree_graphviz'
]
