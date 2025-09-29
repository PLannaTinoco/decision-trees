"""
Implementação do algoritmo ID3 (Iterative Dichotomiser 3).

O ID3 é um algoritmo clássico para construção de árvores de decisão
que usa ganho de informação como critério de split. Trabalha apenas
com atributos categóricos e gera árvores multi-ramificadas.
"""

import numpy as np
import pandas as pd
from collections import Counter
from .utils.impurity import entropy, information_gain
from .utils.visualization import save_tree_text, plot_tree_networkx


class ID3Node:
    """
    Representa um nó na árvore ID3.
    
    Attributes:
        is_leaf (bool): Se é nó folha
        feature (str): Nome da feature usada para split (se não for folha)
        predicted_class: Classe predita (se for folha)
        class_distribution (dict): Distribuição de classes no nó
        children (dict): Filhos do nó (valor -> nó filho)
        depth (int): Profundidade do nó na árvore
    """
    
    def __init__(self, is_leaf=False, feature=None, predicted_class=None, 
                 class_distribution=None, depth=0):
        self.is_leaf = is_leaf
        self.feature = feature
        self.predicted_class = predicted_class
        self.class_distribution = class_distribution or {}
        self.children = {}
        self.depth = depth


class ID3:
    """
    Implementação do algoritmo ID3 para árvores de decisão.
    
    O ID3 constrói árvores usando ganho de informação como critério de seleção
    de atributos. Requer que todos os atributos sejam categóricos.
    
    Parameters:
        max_depth (int, optional): Profundidade máxima da árvore
        min_samples_split (int): Número mínimo de amostras para fazer split
        min_impurity_decrease (float): Ganho mínimo necessário para split
        
    Attributes:
        root: Nó raiz da árvore construída
        feature_names: Nomes das features usadas no treinamento
        class_names: Nomes das classes
    """
    
    def __init__(self, max_depth=None, min_samples_split=2, min_impurity_decrease=0.0):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_impurity_decrease = min_impurity_decrease
        self.root = None
        self.feature_names = None
        self.class_names = None
    
    def fit(self, X, y):
        """
        Treina a árvore ID3 com os dados fornecidos.
        
        Args:
            X (DataFrame): Matriz de features categóricas
            y (array-like): Vetor de rótulos de classe
            
        Raises:
            ValueError: Se dados contêm features não categóricas
        """
        # Validar entrada
        self._validate_input(X, y)
        
        # Armazenar metadados
        self.feature_names = list(X.columns)
        self.class_names = sorted(np.unique(y))
        
        print(f"Iniciando treinamento ID3...")
        print(f"Features: {len(self.feature_names)}")
        print(f"Classes: {len(self.class_names)}")
        print(f"Amostras: {len(X)}")
        
        # Construir árvore recursivamente
        available_features = set(self.feature_names)
        self.root = self._build_tree(X, y, available_features, depth=0)
        
        print(f"Árvore ID3 construída com sucesso!")
    
    def _validate_input(self, X, y):
        """
        Valida se os dados de entrada são apropriados para ID3.
        """
        # Verificar se todas as features são categóricas
        for col in X.columns:
            if X[col].dtype not in ['object', 'category'] and not self._is_discrete(X[col]):
                raise ValueError(
                    f"Feature '{col}' parece ser contínua. ID3 requer features categóricas. "
                    f"Use preprocessing.discretize_for_id3() primeiro."
                )
        
        # Verificar se há dados suficientes
        if len(X) < self.min_samples_split:
            raise ValueError(f"Dados insuficientes: {len(X)} < {self.min_samples_split}")
    
    def _is_discrete(self, series):
        """
        Verifica se uma série numérica é discreta (inteiros em pequeno intervalo).
        """
        if series.dtype == 'object':
            return True
        
        # Se todos são inteiros e há poucos valores únicos, considerar discreto
        if series.dtype in ['int64', 'int32'] and series.nunique() <= 20:
            return True
        
        return False
    
    def _build_tree(self, X, y, available_features, depth=0):
        """
        Constrói a árvore recursivamente usando o algoritmo ID3.
        
        Args:
            X (DataFrame): Dados de features
            y (array-like): Rótulos de classe
            available_features (set): Features ainda disponíveis para split
            depth (int): Profundidade atual
            
        Returns:
            ID3Node: Nó construído
        """
        # Calcular distribuição de classes no nó atual
        class_counts = Counter(y)
        most_common_class = max(class_counts, key=class_counts.get)
        
        # Critérios de parada
        
        # 1. Nó puro (uma única classe)
        if len(class_counts) == 1:
            return ID3Node(
                is_leaf=True,
                predicted_class=most_common_class,
                class_distribution=class_counts,
                depth=depth
            )
        
        # 2. Profundidade máxima atingida
        if self.max_depth is not None and depth >= self.max_depth:
            return ID3Node(
                is_leaf=True,
                predicted_class=most_common_class,
                class_distribution=class_counts,
                depth=depth
            )
        
        # 3. Amostras insuficientes para split
        if len(X) < self.min_samples_split:
            return ID3Node(
                is_leaf=True,
                predicted_class=most_common_class,
                class_distribution=class_counts,
                depth=depth
            )
        
        # 4. Nenhuma feature disponível
        if len(available_features) == 0:
            return ID3Node(
                is_leaf=True,
                predicted_class=most_common_class,
                class_distribution=class_counts,
                depth=depth
            )
        
        # Encontrar melhor feature usando ganho de informação
        best_feature, best_gain = self._choose_best_feature(X, y, available_features)
        
        # 5. Ganho insuficiente
        if best_gain < self.min_impurity_decrease:
            return ID3Node(
                is_leaf=True,
                predicted_class=most_common_class,
                class_distribution=class_counts,
                depth=depth
            )
        
        # Criar nó interno
        node = ID3Node(
            is_leaf=False,
            feature=best_feature,
            class_distribution=class_counts,
            depth=depth
        )
        
        # Dividir dados por valores da melhor feature
        feature_values = X[best_feature].unique()
        
        # Criar filhos para cada valor da feature
        remaining_features = available_features - {best_feature}
        
        for value in feature_values:
            # Filtrar dados para este valor
            mask = X[best_feature] == value
            X_subset = X[mask].reset_index(drop=True)
            y_subset = y[mask].reset_index(drop=True) if hasattr(y, 'reset_index') else np.array(y)[mask]
            
            if len(X_subset) == 0:
                # Criar folha com classe mais comum do nó pai
                child = ID3Node(
                    is_leaf=True,
                    predicted_class=most_common_class,
                    class_distribution={most_common_class: 1},
                    depth=depth + 1
                )
            else:
                # Construir subárvore recursivamente
                child = self._build_tree(X_subset, y_subset, remaining_features, depth + 1)
            
            node.children[value] = child
        
        return node
    
    def _choose_best_feature(self, X, y, available_features):
        """
        Escolhe a melhor feature usando ganho de informação.
        
        Args:
            X (DataFrame): Dados de features
            y (array-like): Rótulos
            available_features (set): Features disponíveis
            
        Returns:
            tuple: (melhor_feature, melhor_ganho)
        """
        best_gain = -1
        best_feature = None
        
        # Avaliar cada feature disponível
        for feature in available_features:
            # Calcular ganho de informação para esta feature
            gain = self._calculate_information_gain(X[feature], y)
            
            # Critério de desempate: feature com menor nome alfabético
            if gain > best_gain or (gain == best_gain and (best_feature is None or feature < best_feature)):
                best_gain = gain
                best_feature = feature
        
        return best_feature, best_gain
    
    def _calculate_information_gain(self, feature_values, y):
        """
        Calcula o ganho de informação para uma feature categórica.
        
        Args:
            feature_values (Series): Valores da feature
            y (array-like): Rótulos de classe
            
        Returns:
            float: Ganho de informação
        """
        # Entropia antes do split
        parent_entropy = entropy(y)
        
        # Calcular entropia ponderada após split
        n_total = len(y)
        weighted_entropy = 0.0
        
        for value in feature_values.unique():
            # Filtrar rótulos para este valor da feature
            mask = feature_values == value
            subset_y = y[mask] if hasattr(y, '__getitem__') else np.array(y)[mask]
            
            if len(subset_y) > 0:
                weight = len(subset_y) / n_total
                weighted_entropy += weight * entropy(subset_y)
        
        # Ganho de informação
        gain = parent_entropy - weighted_entropy
        return max(0.0, gain)
    
    def predict(self, X):
        """
        Faz predições para novas amostras.
        
        Args:
            X (DataFrame): Matriz de features
            
        Returns:
            array: Predições de classe
            
        Raises:
            ValueError: Se modelo não foi treinado
        """
        if self.root is None:
            raise ValueError("Modelo não foi treinado. Execute fit() primeiro.")
        
        predictions = []
        for i in range(len(X)):
            sample = X.iloc[i]
            prediction = self._predict_sample(sample, self.root)
            predictions.append(prediction)
        
        return np.array(predictions)
    
    def _predict_sample(self, sample, node):
        """
        Prediz classe para uma única amostra.
        
        Args:
            sample (Series): Amostra a ser classificada
            node (ID3Node): Nó atual da árvore
            
        Returns:
            Classe predita
        """
        if node.is_leaf:
            return node.predicted_class
        
        # Obter valor da feature do split
        feature_value = sample[node.feature]
        
        # Navegar para filho apropriado
        if feature_value in node.children:
            return self._predict_sample(sample, node.children[feature_value])
        else:
            # Valor não visto no treinamento - retornar classe mais comum do nó
            return max(node.class_distribution, key=node.class_distribution.get)
    
    def print_tree(self, indent=0):
        """
        Imprime a árvore no console em formato hierárquico.
        
        Args:
            indent (int): Nível de indentação inicial
        """
        if self.root is None:
            print("Árvore não construída. Execute fit() primeiro.")
            return
        
        print("ÁRVORE ID3:")
        print("=" * 40)
        self._print_node(self.root, indent)
    
    def _print_node(self, node, indent=0):
        """
        Imprime um nó e seus filhos recursivamente.
        """
        indent_str = "  " * indent
        
        if node.is_leaf:
            total_samples = sum(node.class_distribution.values())
            main_class = node.predicted_class
            confidence = node.class_distribution.get(main_class, 0) / total_samples
            
            print(f"{indent_str}Predição: {main_class}")
            print(f"{indent_str}Distribuição: {dict(node.class_distribution)}")
            print(f"{indent_str}Confiança: {confidence:.3f}")
        else:
            print(f"{indent_str}Feature: {node.feature}")
            print(f"{indent_str}Distribuição: {dict(node.class_distribution)}")
            
            for value, child in node.children.items():
                print(f"{indent_str}  Se {node.feature} = {value}:")
                self._print_node(child, indent + 2)
    
    def export_text(self, filepath):
        """
        Exporta a árvore para arquivo de texto.
        
        Args:
            filepath (str): Caminho do arquivo de saída
        """
        if self.root is None:
            raise ValueError("Árvore não construída. Execute fit() primeiro.")
        
        save_tree_text(self.root, filepath, self.feature_names, self.class_names)
    
    def save_plot(self, filepath):
        """
        Salva visualização da árvore como imagem.
        
        Args:
            filepath (str): Caminho do arquivo de imagem
        """
        if self.root is None:
            raise ValueError("Árvore não construída. Execute fit() primeiro.")
        
        plot_tree_networkx(self.root, filepath, self.feature_names, self.class_names)
    
    def get_feature_importance(self):
        """
        Calcula importância das features baseada na frequência de uso.
        
        Returns:
            dict: {feature_name: importance_score}
        """
        if self.root is None:
            return {}
        
        importance = {feature: 0.0 for feature in self.feature_names}
        self._calculate_importance(self.root, importance)
        
        # Normalizar importâncias
        total_importance = sum(importance.values())
        if total_importance > 0:
            importance = {k: v/total_importance for k, v in importance.items()}
        
        return importance
    
    def _calculate_importance(self, node, importance):
        """
        Calcula importância recursivamente baseada no uso das features.
        """
        if not node.is_leaf:
            # Incrementar importância da feature usada neste nó
            # Peso baseado no número de amostras no nó
            samples_in_node = sum(node.class_distribution.values())
            importance[node.feature] += samples_in_node
            
            # Recursão nos filhos
            for child in node.children.values():
                self._calculate_importance(child, importance)


if __name__ == "__main__":
    """
    Teste básico do algoritmo ID3.
    """
    print("Testando implementação ID3...")
    
    # Dados de teste simples
    X_test = pd.DataFrame({
        'tempo': ['sol', 'sol', 'nublado', 'chuva', 'chuva', 'chuva', 'nublado', 'sol'],
        'temperatura': ['quente', 'quente', 'quente', 'moderada', 'fria', 'fria', 'fria', 'moderada'],
        'umidade': ['alta', 'alta', 'alta', 'alta', 'normal', 'normal', 'normal', 'alta']
    })
    y_test = pd.Series(['não', 'não', 'sim', 'sim', 'sim', 'não', 'sim', 'não'])
    
    # Treinar modelo
    model = ID3(max_depth=3, min_samples_split=1)
    model.fit(X_test, y_test)
    
    # Testar predição
    predictions = model.predict(X_test)
    print(f"Predições: {predictions}")
    
    # Testar impressão
    model.print_tree()
    
    # Testar importância
    importance = model.get_feature_importance()
    print(f"Importância das features: {importance}")
    
    print("[OK] Teste ID3 concluído com sucesso!")
