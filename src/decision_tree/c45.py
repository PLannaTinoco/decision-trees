"""
Implementação do algoritmo C4.5 (sucessor do ID3).

O C4.5 é uma extensão do ID3 que usa gain ratio para seleção de atributos,
pode lidar com atributos contínuos e categóricos, e inclui poda pós-construção.
"""

import numpy as np
import pandas as pd
from collections import Counter
from .utils.impurity import entropy, gain_ratio
from .utils.split_search import best_split_continuous, best_split_categorical
from .utils.visualization import save_tree_text, plot_tree_networkx


class C45Node:
    """
    Representa um nó na árvore C4.5.
    
    Attributes:
        is_leaf (bool): Se é nó folha
        feature (str): Nome da feature usada para split
        split_type (str): Tipo de split ('categorical', 'continuous')
        split_value: Valor/threshold para split contínuo
        predicted_class: Classe predita (se for folha)
        class_distribution (dict): Distribuição de classes no nó
        children (dict): Filhos do nó
        depth (int): Profundidade do nó na árvore
        samples (int): Número de amostras no nó
    """
    
    def __init__(self, is_leaf=False, feature=None, split_type=None, split_value=None,
                 predicted_class=None, class_distribution=None, depth=0, samples=0):
        self.is_leaf = is_leaf
        self.feature = feature
        self.split_type = split_type
        self.split_value = split_value
        self.predicted_class = predicted_class
        self.class_distribution = class_distribution or {}
        self.children = {}
        self.depth = depth
        self.samples = samples


class C45:
    """
    Implementação do algoritmo C4.5 para árvores de decisão.
    
    O C4.5 usa gain ratio para seleção de atributos, pode lidar com atributos
    categóricos e contínuos, e inclui funcionalidades de poda.
    
    Parameters:
        max_depth (int, optional): Profundidade máxima da árvore
        min_samples_split (int): Número mínimo de amostras para fazer split
        min_samples_leaf (int): Número mínimo de amostras em folha
        min_impurity_decrease (float): Ganho mínimo necessário para split
        pruning (bool): Se deve aplicar poda pós-construção
        
    Attributes:
        root: Nó raiz da árvore construída
        feature_names: Nomes das features usadas no treinamento
        class_names: Nomes das classes
        feature_types: Tipos das features ('categorical' ou 'continuous')
    """
    
    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 min_impurity_decrease=0.0, pruning=False):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_impurity_decrease = min_impurity_decrease
        self.pruning = pruning
        self.root = None
        self.feature_names = None
        self.class_names = None
        self.feature_types = {}
    
    def fit(self, X, y):
        """
        Treina a árvore C4.5 com os dados fornecidos.
        
        Args:
            X (DataFrame): Matriz de features (categóricas e/ou contínuas)
            y (array-like): Vetor de rótulos de classe
        """
        # Validar entrada
        self._validate_input(X, y)
        
        # Armazenar metadados
        self.feature_names = list(X.columns)
        self.class_names = sorted(np.unique(y))
        
        # Determinar tipos das features
        self._detect_feature_types(X)
        
        print(f"Iniciando treinamento C4.5...")
        print(f"Features: {len(self.feature_names)}")
        print(f"  - Categóricas: {sum(1 for t in self.feature_types.values() if t == 'categorical')}")
        print(f"  - Contínuas: {sum(1 for t in self.feature_types.values() if t == 'continuous')}")
        print(f"Classes: {len(self.class_names)}")
        print(f"Amostras: {len(X)}")
        
        # Construir árvore recursivamente
        available_features = set(self.feature_names)
        self.root = self._build_tree(X, y, available_features, depth=0)
        
        # Aplicar poda se solicitado
        if self.pruning:
            print("Aplicando poda pós-construção...")
            self._prune_tree(self.root, X, y)
        
        print(f"Árvore C4.5 construída com sucesso!")
    
    def _validate_input(self, X, y):
        """
        Valida os dados de entrada.
        """
        if len(X) < self.min_samples_split:
            raise ValueError(f"Dados insuficientes: {len(X)} < {self.min_samples_split}")
        
        if len(X) != len(y):
            raise ValueError("X e y devem ter o mesmo número de amostras")
    
    def _detect_feature_types(self, X):
        """
        Detecta automaticamente se features são categóricas ou contínuas.
        """
        for col in X.columns:
            if X[col].dtype in ['object', 'category', 'bool']:
                self.feature_types[col] = 'categorical'
            elif X[col].dtype in ['int64', 'int32'] and X[col].nunique() <= 10:
                # Inteiros com poucos valores únicos são categóricos
                self.feature_types[col] = 'categorical'
            else:
                # Tipos numéricos com muitos valores são contínuos
                self.feature_types[col] = 'continuous'
    
    def _build_tree(self, X, y, available_features, depth=0):
        """
        Constrói a árvore recursivamente usando o algoritmo C4.5.
        
        Args:
            X (DataFrame): Dados de features
            y (array-like): Rótulos de classe
            available_features (set): Features ainda disponíveis
            depth (int): Profundidade atual
            
        Returns:
            C45Node: Nó construído
        """
        # Calcular distribuição de classes
        class_counts = Counter(y)
        most_common_class = max(class_counts, key=class_counts.get)
        n_samples = len(X)
        
        # Critérios de parada
        
        # 1. Nó puro (uma única classe)
        if len(class_counts) == 1:
            return C45Node(
                is_leaf=True,
                predicted_class=most_common_class,
                class_distribution=class_counts,
                depth=depth,
                samples=n_samples
            )
        
        # 2. Profundidade máxima atingida
        if self.max_depth is not None and depth >= self.max_depth:
            return C45Node(
                is_leaf=True,
                predicted_class=most_common_class,
                class_distribution=class_counts,
                depth=depth,
                samples=n_samples
            )
        
        # 3. Amostras insuficientes para split
        if n_samples < self.min_samples_split:
            return C45Node(
                is_leaf=True,
                predicted_class=most_common_class,
                class_distribution=class_counts,
                depth=depth,
                samples=n_samples
            )
        
        # 4. Nenhuma feature disponível
        if len(available_features) == 0:
            return C45Node(
                is_leaf=True,
                predicted_class=most_common_class,
                class_distribution=class_counts,
                depth=depth,
                samples=n_samples
            )
        
        # Encontrar melhor split usando gain ratio
        best_split = self._choose_best_split(X, y, available_features)
        
        if best_split is None:
            return C45Node(
                is_leaf=True,
                predicted_class=most_common_class,
                class_distribution=class_counts,
                depth=depth,
                samples=n_samples
            )
        
        feature, split_info, gain_ratio_value = best_split
        
        # 5. Ganho insuficiente
        if gain_ratio_value < self.min_impurity_decrease:
            return C45Node(
                is_leaf=True,
                predicted_class=most_common_class,
                class_distribution=class_counts,
                depth=depth,
                samples=n_samples
            )
        
        # Criar nó interno
        node = C45Node(
            is_leaf=False,
            feature=feature,
            split_type=self.feature_types[feature],
            class_distribution=class_counts,
            depth=depth,
            samples=n_samples
        )
        
        # Dividir dados baseado no tipo de feature
        if self.feature_types[feature] == 'continuous':
            # Split contínuo: valor <= threshold vs valor > threshold
            threshold = split_info['threshold']
            node.split_value = threshold
            
            # Filho esquerdo: <= threshold
            mask_left = X[feature] <= threshold
            X_left = X[mask_left].reset_index(drop=True)
            y_left = y[mask_left].reset_index(drop=True) if hasattr(y, 'reset_index') else np.array(y)[mask_left]
            
            # Filho direito: > threshold
            mask_right = X[feature] > threshold
            X_right = X[mask_right].reset_index(drop=True)
            y_right = y[mask_right].reset_index(drop=True) if hasattr(y, 'reset_index') else np.array(y)[mask_right]
            
            # Construir filhos se tiverem amostras suficientes
            if len(X_left) >= self.min_samples_leaf:
                node.children['<='] = self._build_tree(X_left, y_left, available_features, depth + 1)
            else:
                node.children['<='] = C45Node(
                    is_leaf=True,
                    predicted_class=most_common_class,
                    class_distribution=class_counts,
                    depth=depth + 1,
                    samples=len(X_left)
                )
            
            if len(X_right) >= self.min_samples_leaf:
                node.children['>'] = self._build_tree(X_right, y_right, available_features, depth + 1)
            else:
                node.children['>'] = C45Node(
                    is_leaf=True,
                    predicted_class=most_common_class,
                    class_distribution=class_counts,
                    depth=depth + 1,
                    samples=len(X_right)
                )
        
        else:
            # Split categórico: um filho para cada valor
            remaining_features = available_features - {feature}
            feature_values = X[feature].unique()
            
            for value in feature_values:
                mask = X[feature] == value
                X_subset = X[mask].reset_index(drop=True)
                y_subset = y[mask].reset_index(drop=True) if hasattr(y, 'reset_index') else np.array(y)[mask]
                
                if len(X_subset) >= self.min_samples_leaf:
                    child = self._build_tree(X_subset, y_subset, remaining_features, depth + 1)
                else:
                    child = C45Node(
                        is_leaf=True,
                        predicted_class=most_common_class,
                        class_distribution={most_common_class: len(X_subset)},
                        depth=depth + 1,
                        samples=len(X_subset)
                    )
                
                node.children[value] = child
        
        return node
    
    def _choose_best_split(self, X, y, available_features):
        """
        Escolhe o melhor split usando gain ratio.
        
        Args:
            X (DataFrame): Dados de features
            y (array-like): Rótulos
            available_features (set): Features disponíveis
            
        Returns:
            tuple: (feature, split_info, gain_ratio) ou None
        """
        best_gain_ratio = -1
        best_split = None
        
        for feature in available_features:
            if self.feature_types[feature] == 'continuous':
                # Encontrar melhor threshold para feature contínua
                split_info = best_split_continuous(X[feature], y, criterion='gain_ratio')
                if split_info and split_info['gain'] > best_gain_ratio:
                    best_gain_ratio = split_info['gain']
                    best_split = (feature, split_info, best_gain_ratio)
            
            else:
                # Calcular gain ratio para feature categórica
                split_info = best_split_categorical(X[feature], y, criterion='gain_ratio')
                if split_info and split_info['gain'] > best_gain_ratio:
                    best_gain_ratio = split_info['gain']
                    best_split = (feature, split_info, best_gain_ratio)
        
        return best_split
    
    def _prune_tree(self, node, X, y):
        """
        Aplica poda pós-construção (reduced error pruning).
        
        Args:
            node (C45Node): Nó a ser podado
            X (DataFrame): Dados de validação
            y (array-like): Rótulos de validação
        """
        if node.is_leaf:
            return
        
        # Podar filhos primeiro (poda bottom-up)
        for child in node.children.values():
            self._prune_tree(child, X, y)
        
        # Calcular erro antes da poda (subárvore)
        predictions_subtree = self._predict_with_subtree(X, node)
        error_subtree = np.mean(predictions_subtree != y)
        
        # Calcular erro após poda (nó como folha)
        most_common_class = max(node.class_distribution, key=node.class_distribution.get)
        error_leaf = np.mean([most_common_class] * len(y) != y)
        
        # Podar se erro não aumenta significativamente
        if error_leaf <= error_subtree:
            # Converter para folha
            node.is_leaf = True
            node.predicted_class = most_common_class
            node.children = {}
            node.feature = None
            node.split_type = None
            node.split_value = None
    
    def _predict_with_subtree(self, X, root_node):
        """
        Faz predições usando uma subárvore específica.
        """
        predictions = []
        for i in range(len(X)):
            sample = X.iloc[i]
            prediction = self._predict_sample(sample, root_node)
            predictions.append(prediction)
        return np.array(predictions)
    
    def predict(self, X):
        """
        Faz predições para novas amostras.
        
        Args:
            X (DataFrame): Matriz de features
            
        Returns:
            array: Predições de classe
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
            node (C45Node): Nó atual da árvore
            
        Returns:
            Classe predita
        """
        if node.is_leaf:
            return node.predicted_class
        
        feature_value = sample[node.feature]
        
        if node.split_type == 'continuous':
            # Split contínuo
            if pd.isna(feature_value):
                # Tratar valor ausente - usar classe mais comum
                return max(node.class_distribution, key=node.class_distribution.get)
            
            if feature_value <= node.split_value:
                if '<=' in node.children:
                    return self._predict_sample(sample, node.children['<='])
            else:
                if '>' in node.children:
                    return self._predict_sample(sample, node.children['>'])
        
        else:
            # Split categórico
            if feature_value in node.children:
                return self._predict_sample(sample, node.children[feature_value])
        
        # Fallback: classe mais comum do nó atual
        return max(node.class_distribution, key=node.class_distribution.get)
    
    def print_tree(self, indent=0):
        """
        Imprime a árvore no console em formato hierárquico.
        """
        if self.root is None:
            print("Árvore não construída. Execute fit() primeiro.")
            return
        
        print("ÁRVORE C4.5:")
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
            confidence = node.class_distribution.get(main_class, 0) / total_samples if total_samples > 0 else 0
            
            print(f"{indent_str}Predição: {main_class}")
            print(f"{indent_str}Amostras: {node.samples}")
            print(f"{indent_str}Distribuição: {dict(node.class_distribution)}")
            print(f"{indent_str}Confiança: {confidence:.3f}")
        else:
            print(f"{indent_str}Feature: {node.feature} ({node.split_type})")
            print(f"{indent_str}Amostras: {node.samples}")
            print(f"{indent_str}Distribuição: {dict(node.class_distribution)}")
            
            if node.split_type == 'continuous':
                print(f"{indent_str}Threshold: {node.split_value:.3f}")
                
                if '<=' in node.children:
                    print(f"{indent_str}  Se {node.feature} <= {node.split_value:.3f}:")
                    self._print_node(node.children['<='], indent + 2)
                
                if '>' in node.children:
                    print(f"{indent_str}  Se {node.feature} > {node.split_value:.3f}:")
                    self._print_node(node.children['>'], indent + 2)
            
            else:
                for value, child in node.children.items():
                    print(f"{indent_str}  Se {node.feature} = {value}:")
                    self._print_node(child, indent + 2)
    
    def export_text(self, filepath):
        """
        Exporta a árvore para arquivo de texto.
        """
        if self.root is None:
            raise ValueError("Árvore não construída. Execute fit() primeiro.")
        
        save_tree_text(self.root, filepath, self.feature_names, self.class_names)
    
    def save_plot(self, filepath):
        """
        Salva visualização da árvore como imagem.
        """
        if self.root is None:
            raise ValueError("Árvore não construída. Execute fit() primeiro.")
        
        plot_tree_networkx(self.root, filepath, self.feature_names, self.class_names)
    
    def get_feature_importance(self):
        """
        Calcula importância das features baseada no gain ratio acumulado.
        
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
        Calcula importância recursivamente baseada no uso e ganho das features.
        """
        if not node.is_leaf and node.feature:
            # Incrementar importância baseada no número de amostras
            importance[node.feature] += node.samples
            
            # Recursão nos filhos
            for child in node.children.values():
                self._calculate_importance(child, importance)


if __name__ == "__main__":
    """
    Teste básico do algoritmo C4.5.
    """
    print("Testando implementação C4.5...")
    
    # Dados de teste com features mistas
    X_test = pd.DataFrame({
        'idade': [25, 35, 45, 55, 65, 30, 40, 50],
        'salario': [30000, 50000, 80000, 100000, 120000, 40000, 70000, 90000],
        'experiencia': ['baixa', 'media', 'alta', 'alta', 'alta', 'baixa', 'media', 'alta'],
        'educacao': ['graduacao', 'pos', 'pos', 'mestrado', 'mestrado', 'graduacao', 'pos', 'mestrado']
    })
    y_test = pd.Series(['não', 'não', 'sim', 'sim', 'sim', 'não', 'sim', 'sim'])
    
    # Treinar modelo
    model = C45(max_depth=4, min_samples_split=2, min_samples_leaf=1, pruning=True)
    model.fit(X_test, y_test)
    
    # Testar predição
    predictions = model.predict(X_test)
    print(f"Predições: {predictions}")
    
    # Testar impressão
    model.print_tree()
    
    # Testar importância
    importance = model.get_feature_importance()
    print(f"Importância das features: {importance}")
    
    print("[OK] Teste C4.5 concluído com sucesso!")
