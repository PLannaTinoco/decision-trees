"""
Módulo de busca do melhor split para árvores de decisão.

Implementa algoritmos para encontrar os melhores pontos de divisão
tanto para atributos categóricos quanto contínuos, usando diferentes
critérios de impureza.
"""

import numpy as np
import pandas as pd
from collections import Counter
from itertools import combinations
from .impurity import entropy, information_gain, gain_ratio, gini, gini_gain


def best_split_categorical(X_col, y, criterion="information_gain"):
    """
    Encontra o melhor split para um atributo categórico.
    
    Para ID3 e C4.5: Cria splits multi-ramo (um ramo por categoria)
    Para CART: Encontra a melhor partição binária das categorias
    
    Args:
        X_col (array-like): Valores do atributo categórico
        y (array-like): Rótulos de classe correspondentes
        criterion (str): 'information_gain', 'gain_ratio', ou 'gini'
        
    Returns:
        dict: {
            'type': 'categorical_multi' ou 'categorical_binary',
            'gain': valor da métrica,
            'split_values': categorias ou partição binária,
            'partitions': dados divididos por categoria/partição
        }
    """
    if len(X_col) == 0 or len(y) == 0:
        return None
    
    # Converter para arrays do pandas para facilitar manipulação
    df = pd.DataFrame({'feature': X_col, 'target': y})
    
    # Obter categorias únicas
    categories = df['feature'].unique()
    
    if len(categories) <= 1:
        return None  # Não pode dividir com uma única categoria
    
    # Para CART, buscar melhor partição binária
    if criterion == "gini":
        return _best_binary_categorical_split(df, categories)
    
    # Para ID3/C4.5, criar split multi-ramo
    else:
        return _best_multi_categorical_split(df, categories, criterion)


def _best_multi_categorical_split(df, categories, criterion):
    """
    Cria split multi-ramo para atributos categóricos (ID3/C4.5).
    """
    # Dividir dados por categoria
    partitions = []
    children_y = []
    
    for category in categories:
        mask = df['feature'] == category
        partition_data = df[mask]
        partitions.append(partition_data)
        children_y.append(partition_data['target'].tolist())
    
    # Calcular métrica apropriada
    parent_y = df['target'].tolist()
    
    if criterion == "information_gain":
        # Para multi-ramo, calcular ganho de informação total
        parent_entropy = entropy(parent_y)
        weighted_entropy = 0.0
        n_parent = len(parent_y)
        
        for child_y in children_y:
            if len(child_y) > 0:
                weight = len(child_y) / n_parent
                weighted_entropy += weight * entropy(child_y)
        
        gain = parent_entropy - weighted_entropy
        
    elif criterion == "gain_ratio":
        gain = gain_ratio(parent_y, children_y)
    
    else:
        raise ValueError(f"Critério não suportado para split multi-ramo: {criterion}")
    
    return {
        'type': 'categorical_multi',
        'gain': gain,
        'split_values': list(categories),
        'partitions': {cat: part for cat, part in zip(categories, partitions)}
    }


def _best_binary_categorical_split(df, categories):
    """
    Encontra a melhor partição binária para atributos categóricos (CART).
    """
    if len(categories) <= 1:
        return None
    
    parent_y = df['target'].tolist()
    best_gain = -1
    best_split = None
    
    # Se muitas categorias, usar heurística de ordenação por média da classe
    if len(categories) > 10:
        # Calcular média da classe para cada categoria
        category_means = {}
        for cat in categories:
            mask = df['feature'] == cat
            cat_targets = df[mask]['target']
            category_means[cat] = cat_targets.mean() if len(cat_targets) > 0 else 0
        
        # Ordenar categorias por média
        sorted_categories = sorted(categories, key=lambda x: category_means[x])
        
        # Testar apenas pontos de corte adjacentes
        test_splits = []
        for i in range(1, len(sorted_categories)):
            left_set = set(sorted_categories[:i])
            right_set = set(sorted_categories[i:])
            test_splits.append((left_set, right_set))
    
    else:
        # Para poucas categorias, testar todas as partições binárias não triviais
        test_splits = []
        for r in range(1, len(categories)):
            for left_combo in combinations(categories, r):
                left_set = set(left_combo)
                right_set = set(categories) - left_set
                test_splits.append((left_set, right_set))
    
    # Avaliar cada partição
    for left_set, right_set in test_splits:
        # Dividir dados
        left_mask = df['feature'].isin(left_set)
        right_mask = df['feature'].isin(right_set)
        
        left_y = df[left_mask]['target'].tolist()
        right_y = df[right_mask]['target'].tolist()
        
        if len(left_y) == 0 or len(right_y) == 0:
            continue
        
        # Calcular redução de Gini
        gain = gini_gain(parent_y, left_y, right_y)
        
        if gain > best_gain:
            best_gain = gain
            best_split = {
                'type': 'categorical_binary',
                'gain': gain,
                'split_values': {'left': left_set, 'right': right_set},
                'partitions': {
                    'left': df[left_mask],
                    'right': df[right_mask]
                }
            }
    
    return best_split


def best_split_continuous(X_col, y, criterion="information_gain"):
    """
    Encontra o melhor split para um atributo contínuo.
    
    Testa limiares entre valores únicos adjacentes, usando o ponto médio
    como threshold para dividir os dados.
    
    Args:
        X_col (array-like): Valores do atributo contínuo
        y (array-like): Rótulos de classe correspondentes
        criterion (str): 'information_gain', 'gain_ratio', ou 'gini'
        
    Returns:
        dict: {
            'type': 'continuous',
            'gain': valor da métrica,
            'threshold': valor de corte,
            'partitions': {'left': dados <= threshold, 'right': dados > threshold}
        }
    """
    if len(X_col) == 0 or len(y) == 0:
        return None
    
    # Converter para DataFrame
    df = pd.DataFrame({'feature': X_col, 'target': y})
    
    # Ordenar por valor do atributo
    df = df.sort_values('feature').reset_index(drop=True)
    
    # Obter valores únicos
    unique_values = sorted(df['feature'].unique())
    
    if len(unique_values) <= 1:
        return None  # Não pode dividir com um único valor
    
    best_gain = -1
    best_threshold = None
    best_partitions = None
    
    # Testar thresholds entre pares de valores únicos adjacentes
    for i in range(len(unique_values) - 1):
        # Threshold no ponto médio entre valores adjacentes
        threshold = (unique_values[i] + unique_values[i + 1]) / 2
        
        # Dividir dados usando threshold
        left_mask = df['feature'] <= threshold
        right_mask = df['feature'] > threshold
        
        left_data = df[left_mask]
        right_data = df[right_mask]
        
        # Verificar se divisão é válida
        if len(left_data) == 0 or len(right_data) == 0:
            continue
        
        # Extrair rótulos
        parent_y = df['target'].tolist()
        left_y = left_data['target'].tolist()
        right_y = right_data['target'].tolist()
        
        # Calcular métrica apropriada
        if criterion == "information_gain":
            gain = information_gain(parent_y, left_y, right_y)
        elif criterion == "gain_ratio":
            # Para split binário, gain_ratio é equivalente a information_gain / split_info
            children = [left_y, right_y]
            gain = gain_ratio(parent_y, children)
        elif criterion == "gini":
            gain = gini_gain(parent_y, left_y, right_y)
        else:
            raise ValueError(f"Critério não suportado: {criterion}")
        
        # Atualizar melhor split se necessário
        if gain > best_gain:
            best_gain = gain
            best_threshold = threshold
            best_partitions = {'left': left_data, 'right': right_data}
    
    if best_threshold is None:
        return None
    
    return {
        'type': 'continuous',
        'gain': best_gain,
        'threshold': best_threshold,
        'partitions': best_partitions
    }


def choose_best_attribute(X, y, attributes=None, criterion="information_gain"):
    """
    Escolhe o melhor atributo para split entre todos os disponíveis.
    
    Percorre todos os atributos, calcula o melhor split para cada um,
    e retorna o atributo com maior ganho. Em caso de empate, usa
    critérios determinísticos de desempate.
    
    Args:
        X (DataFrame): Matriz de features
        y (array-like): Vetor de rótulos
        attributes (list, optional): Lista de atributos a considerar
        criterion (str): Critério de avaliação
        
    Returns:
        dict: {
            'attribute': nome do melhor atributo,
            'split_info': informações do melhor split,
            'gain': valor da métrica
        }
        ou None se nenhum split válido for encontrado
    """
    if attributes is None:
        attributes = X.columns.tolist()
    
    if len(attributes) == 0:
        return None
    
    best_gain = -1
    best_attribute = None
    best_split_info = None
    
    # Avaliar cada atributo
    for attr in attributes:
        if attr not in X.columns:
            continue
        
        X_col = X[attr]
        
        # Determinar se atributo é categórico ou contínuo
        if X_col.dtype == 'object' or X_col.dtype.name == 'category':
            # Atributo categórico
            split_info = best_split_categorical(X_col, y, criterion)
        else:
            # Atributo contínuo
            split_info = best_split_continuous(X_col, y, criterion)
        
        if split_info is None:
            continue
        
        gain = split_info['gain']
        
        # Critério de desempate determinístico
        if gain > best_gain or (gain == best_gain and _is_better_tie_breaker(attr, best_attribute, X)):
            best_gain = gain
            best_attribute = attr
            best_split_info = split_info
    
    if best_attribute is None:
        return None
    
    return {
        'attribute': best_attribute,
        'split_info': best_split_info,
        'gain': best_gain
    }


def _is_better_tie_breaker(attr1, attr2, X):
    """
    Critério determinístico de desempate entre atributos.
    
    Em caso de empate na métrica:
    1. Escolher atributo com menor índice no DataFrame
    2. Se ainda empatar, escolher nome alfabeticamente menor
    """
    if attr2 is None:
        return True
    
    # Critério 1: menor índice no DataFrame
    try:
        idx1 = X.columns.get_loc(attr1)
        idx2 = X.columns.get_loc(attr2)
        if idx1 != idx2:
            return idx1 < idx2
    except:
        pass
    
    # Critério 2: ordem alfabética
    return attr1 < attr2


if __name__ == "__main__":
    """
    Testes básicos das funções de busca de split.
    """
    print("Testando módulo de busca de splits...")
    
    # Dados de teste
    import pandas as pd
    
    # Teste 1: Split categórico
    X_cat = pd.Series(['A', 'A', 'B', 'B', 'C', 'C'])
    y_cat = pd.Series([1, 1, 0, 0, 1, 0])
    
    split_multi = best_split_categorical(X_cat, y_cat, "information_gain")
    split_binary = best_split_categorical(X_cat, y_cat, "gini")
    
    assert split_multi is not None, "Split categórico multi-ramo falhou"
    assert split_binary is not None, "Split categórico binário falhou"
    print("[OK] Splits categóricos funcionando")
    
    # Teste 2: Split contínuo
    X_cont = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    y_cont = pd.Series([0, 0, 0, 1, 1, 1])
    
    split_cont = best_split_continuous(X_cont, y_cont, "information_gain")
    assert split_cont is not None, "Split contínuo falhou"
    assert 3.0 < split_cont['threshold'] < 4.0, "Threshold incorreto"
    print("[OK] Splits contínuos funcionando")
    
    # Teste 3: Escolha do melhor atributo
    X_test = pd.DataFrame({
        'cat_feature': ['A', 'A', 'B', 'B'],
        'cont_feature': [1.0, 2.0, 3.0, 4.0]
    })
    y_test = pd.Series([0, 0, 1, 1])
    
    best = choose_best_attribute(X_test, y_test, criterion="information_gain")
    assert best is not None, "Escolha de melhor atributo falhou"
    print("[OK] Escolha de melhor atributo funcionando")
    
    print("\nTodos os testes de busca de splits passaram!")
