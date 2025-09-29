"""
Módulo de cálculo de impurezas e métricas para árvores de decisão.

Implementa as principais métricas usadas pelos algoritmos ID3, C4.5 e CART:
- Entropia e ganho de informação (ID3)
- Razão de ganho (C4.5) 
- Índice de Gini e redução de Gini (CART)
"""

import numpy as np
from collections import Counter


def entropy(y):
    """
    Calcula a entropia de Shannon para um conjunto de rótulos.
    
    A entropia mede a impureza/desordem em uma distribuição de classes.
    Valor 0 = distribuição pura (uma classe), valor máximo = distribuição uniforme.
    
    Fórmula: H(Y) = -∑(p_i * log2(p_i)) onde p_i é a proporção da classe i
    
    Args:
        y (array-like): Array de rótulos de classe
        
    Returns:
        float: Entropia do conjunto (entre 0 e log2(n_classes))
        
    Example:
        >>> entropy([1, 1, 1, 1])  # Puro
        0.0
        >>> entropy([1, 0, 1, 0])  # Balanceado
        1.0
    """
    if len(y) == 0:
        return 0.0
    
    # Contar frequências das classes
    class_counts = Counter(y)
    n_samples = len(y)
    
    # Calcular entropia usando proporções
    entropy_val = 0.0
    for count in class_counts.values():
        if count > 0:  # Evitar log(0)
            proportion = count / n_samples
            entropy_val -= proportion * np.log2(proportion)
    
    return entropy_val


def information_gain(parent_y, left_y, right_y):
    """
    Calcula o ganho de informação para um split binário.
    
    Ganho de informação = Entropia_antes - Entropia_ponderada_depois
    Mede o quanto um split reduz a incerteza/impureza.
    
    Args:
        parent_y (array-like): Rótulos do nó pai
        left_y (array-like): Rótulos do filho esquerdo
        right_y (array-like): Rótulos do filho direito
        
    Returns:
        float: Ganho de informação (sempre >= 0)
        
    Example:
        >>> parent = [1, 1, 0, 0]
        >>> left = [1, 1]
        >>> right = [0, 0] 
        >>> information_gain(parent, left, right)
        1.0  # Split perfeito
    """
    if len(parent_y) == 0:
        return 0.0
    
    # Entropia antes do split
    parent_entropy = entropy(parent_y)
    
    # Entropia ponderada após o split
    n_parent = len(parent_y)
    n_left = len(left_y)
    n_right = len(right_y)
    
    if n_left == 0 or n_right == 0:
        return 0.0  # Split inútil
    
    weighted_entropy = (n_left / n_parent) * entropy(left_y) + \
                      (n_right / n_parent) * entropy(right_y)
    
    # Ganho de informação
    gain = parent_entropy - weighted_entropy
    
    return max(0.0, gain)  # Garantir não-negativo


def gain_ratio(parent_y, children_splits):
    """
    Calcula a razão de ganho para splits multi-ramo (usado no C4.5).
    
    Razão de ganho = Ganho de informação / Entropia de split
    Normaliza o ganho pelo número e tamanho dos ramos, penalizando
    splits com muitos ramos pequenos.
    
    Args:
        parent_y (array-like): Rótulos do nó pai
        children_splits (list): Lista de arrays com rótulos de cada filho
        
    Returns:
        float: Razão de ganho (0 a 1, valores maiores = splits melhores)
        
    Example:
        >>> parent = [1, 1, 0, 0, 1, 0]
        >>> children = [[1, 1], [0, 0], [1, 0]]
        >>> gain_ratio(parent, children)
        # Retorna valor normalizado
    """
    if len(parent_y) == 0 or len(children_splits) == 0:
        return 0.0
    
    # Calcular ganho de informação total
    parent_entropy = entropy(parent_y)
    n_parent = len(parent_y)
    
    # Entropia ponderada dos filhos
    weighted_entropy = 0.0
    split_info = 0.0  # Para calcular entropia de split
    
    for child_y in children_splits:
        if len(child_y) == 0:
            continue
            
        n_child = len(child_y)
        proportion = n_child / n_parent
        
        # Adicionar à entropia ponderada
        weighted_entropy += proportion * entropy(child_y)
        
        # Adicionar à entropia de split
        if proportion > 0:
            split_info -= proportion * np.log2(proportion)
    
    # Ganho de informação
    info_gain = parent_entropy - weighted_entropy
    
    # Evitar divisão por zero
    if split_info == 0:
        return 0.0
    
    # Razão de ganho
    ratio = info_gain / split_info
    return max(0.0, ratio)


def gini(y):
    """
    Calcula o índice de Gini para um conjunto de rótulos.
    
    O índice de Gini mede a impureza de uma distribuição.
    Valor 0 = distribuição pura, valor máximo = distribuição uniforme.
    
    Fórmula: Gini = 1 - ∑(p_i²) onde p_i é a proporção da classe i
    
    Args:
        y (array-like): Array de rótulos de classe
        
    Returns:
        float: Índice de Gini (entre 0 e 1-1/n_classes)
        
    Example:
        >>> gini([1, 1, 1, 1])  # Puro
        0.0
        >>> gini([1, 0, 1, 0])  # Balanceado
        0.5
    """
    if len(y) == 0:
        return 0.0
    
    # Contar frequências das classes
    class_counts = Counter(y)
    n_samples = len(y)
    
    # Calcular índice de Gini
    gini_val = 1.0
    for count in class_counts.values():
        proportion = count / n_samples
        gini_val -= proportion ** 2
    
    return gini_val


def gini_gain(parent_y, left_y, right_y):
    """
    Calcula a redução de Gini para um split binário.
    
    Redução de Gini = Gini_antes - Gini_ponderado_depois
    Similar ao ganho de informação, mas usando índice de Gini.
    
    Args:
        parent_y (array-like): Rótulos do nó pai
        left_y (array-like): Rótulos do filho esquerdo  
        right_y (array-like): Rótulos do filho direito
        
    Returns:
        float: Redução de Gini (sempre >= 0)
        
    Example:
        >>> parent = [1, 1, 0, 0]
        >>> left = [1, 1]
        >>> right = [0, 0]
        >>> gini_gain(parent, left, right)
        0.5  # Split perfeito reduz Gini de 0.5 para 0
    """
    if len(parent_y) == 0:
        return 0.0
    
    # Gini antes do split
    parent_gini = gini(parent_y)
    
    # Gini ponderado após o split
    n_parent = len(parent_y)
    n_left = len(left_y)
    n_right = len(right_y)
    
    if n_left == 0 or n_right == 0:
        return 0.0  # Split inútil
    
    weighted_gini = (n_left / n_parent) * gini(left_y) + \
                   (n_right / n_parent) * gini(right_y)
    
    # Redução de Gini
    gain = parent_gini - weighted_gini
    
    return max(0.0, gain)  # Garantir não-negativo


if __name__ == "__main__":
    """
    Testes básicos das funções de impureza.
    """
    print("Testando módulo de impurezas...")
    
    # Teste 1: Distribuição pura
    pure_set = [1, 1, 1, 1]
    assert abs(entropy(pure_set) - 0.0) < 1e-10, "Entropia de conjunto puro deve ser 0"
    assert abs(gini(pure_set) - 0.0) < 1e-10, "Gini de conjunto puro deve ser 0"
    print("[OK] Conjuntos puros corretos")
    
    # Teste 2: Distribuição balanceada
    balanced_set = [1, 0, 1, 0]
    expected_entropy = 1.0  # log2(2) = 1
    expected_gini = 0.5     # 1 - (0.5² + 0.5²) = 0.5
    
    assert abs(entropy(balanced_set) - expected_entropy) < 1e-10, "Entropia balanceada incorreta"
    assert abs(gini(balanced_set) - expected_gini) < 1e-10, "Gini balanceado incorreto"
    print("[OK] Conjuntos balanceados corretos")
    
    # Teste 3: Split perfeito
    parent = [1, 1, 0, 0]
    left = [1, 1]
    right = [0, 0]
    
    info_gain = information_gain(parent, left, right)
    gini_reduction = gini_gain(parent, left, right)
    
    assert info_gain > 0.9, f"Ganho de informação muito baixo: {info_gain}"
    assert gini_reduction > 0.4, f"Redução de Gini muito baixa: {gini_reduction}"
    print("[OK] Splits perfeitos corretos")
    
    # Teste 4: Split inútil (não melhora nada)
    useless_left = [1, 0]
    useless_right = [1, 0]
    
    useless_gain = information_gain(parent, useless_left, useless_right)
    assert abs(useless_gain) < 1e-10, f"Split inútil deveria ter ganho 0: {useless_gain}"
    print("[OK] Splits inúteis detectados")
    
    # Teste 5: Razão de ganho com múltiplos ramos
    multi_parent = [1, 1, 0, 0, 1, 0]
    multi_children = [[1, 1], [0, 0], [1, 0]]
    
    ratio = gain_ratio(multi_parent, multi_children)
    assert 0 <= ratio <= 1, f"Razão de ganho fora do intervalo [0,1]: {ratio}"
    print("[OK] Razão de ganho calculada")
    
    print("\nTodos os testes de impureza passaram!")
    
    # Exemplo prático
    print("\nExemplo prático:")
    sample_data = [1, 1, 1, 0, 0, 1, 0, 0]
    print(f"Dados: {sample_data}")
    print(f"Entropia: {entropy(sample_data):.3f}")
    print(f"Gini: {gini(sample_data):.3f}")
