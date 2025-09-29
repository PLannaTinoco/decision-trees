"""
Implementação do algoritmo CART (Classification and Regression Trees).

O CART é um algoritmo que usa índice de Gini para seleção de atributos,
sempre produz árvores binárias, e inclui funcionalidades de poda avançadas.
"""

import numpy as np
import pandas as pd
from collections import Counter
from .utils.impurity import gini, gini_gain
from .utils.split_search import best_split_continuous, best_split_categorical
from .utils.visualization import save_tree_text, plot_tree_networkx


class CARTNode:
    """
    Representa um nó na árvore CART.
    
    Attributes:
        is_leaf (bool): Se é nó folha
        feature (str): Nome da feature usada para split
        split_type (str): Tipo de split ('categorical', 'continuous')
        split_value: Valor/threshold para split
        split_categories (set): Categorias para split categórico binário
        predicted_class: Classe predita (se for folha)
        class_distribution (dict): Distribuição de classes no nó
        left_child: Filho esquerdo
        right_child: Filho direito
        depth (int): Profundidade do nó na árvore
        samples (int): Número de amostras no nó
        impurity (float): Impureza (Gini) do nó
    """
    
    def __init__(self, is_leaf=False, feature=None, split_type=None, split_value=None,
                 split_categories=None, predicted_class=None, class_distribution=None,
                 depth=0, samples=0, impurity=0.0):
        self.is_leaf = is_leaf
        self.feature = feature
        self.split_type = split_type
        self.split_value = split_value
        self.split_categories = split_categories or set()
        self.predicted_class = predicted_class
        self.class_distribution = class_distribution or {}
        self.left_child = None
        self.right_child = None
        self.depth = depth
        self.samples = samples
        self.impurity = impurity


class CART:
    """
    Implementação do algoritmo CART para árvores de decisão.
    
    O CART usa índice de Gini para seleção de atributos, sempre produz
    splits binários, e inclui poda baseada em custo-complexidade.
    
    Parameters:
        max_depth (int, optional): Profundidade máxima da árvore
        min_samples_split (int): Número mínimo de amostras para fazer split
        min_samples_leaf (int): Número mínimo de amostras em folha
        min_impurity_decrease (float): Redução mínima de impureza para split
        ccp_alpha (float): Parâmetro de poda por custo-complexidade
        
    Attributes:
        root: Nó raiz da árvore construída
        feature_names: Nomes das features usadas no treinamento
        class_names: Nomes das classes
        feature_types: Tipos das features ('categorical' ou 'continuous')
    """
    
    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 min_impurity_decrease=0.0, ccp_alpha=0.0):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_impurity_decrease = min_impurity_decrease
        self.ccp_alpha = ccp_alpha
        self.root = None
        self.feature_names = None
        self.class_names = None
        self.feature_types = {}
    
    def fit(self, X, y):
        """
        Treina a árvore CART com os dados fornecidos.
        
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
        
        print(f"Iniciando treinamento CART...")
        print(f"Features: {len(self.feature_names)}")
        print(f"  - Categóricas: {sum(1 for t in self.feature_types.values() if t == 'categorical')}")
        print(f"  - Contínuas: {sum(1 for t in self.feature_types.values() if t == 'continuous')}")
        print(f"Classes: {len(self.class_names)}")
        print(f"Amostras: {len(X)}")
        
        # Construir árvore recursivamente
        self.root = self._build_tree(X, y, depth=0)
        
        # Aplicar poda por custo-complexidade se solicitada
        if self.ccp_alpha > 0:
            print(f"Aplicando poda por custo-complexidade (alpha={self.ccp_alpha})...")
            self._cost_complexity_pruning()
        
        print(f"Árvore CART construída com sucesso!")
    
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
    
    def _build_tree(self, X, y, depth=0):
        """
        Constrói a árvore recursivamente usando o algoritmo CART.
        
        Args:
            X (DataFrame): Dados de features
            y (array-like): Rótulos de classe
            depth (int): Profundidade atual
            
        Returns:
            CARTNode: Nó construído
        """
        # Calcular distribuição de classes e impureza
        class_counts = Counter(y)
        most_common_class = max(class_counts, key=class_counts.get)
        n_samples = len(X)
        node_impurity = gini(y)
        
        # Critérios de parada
        
        # 1. Nó puro (impureza zero)
        if node_impurity == 0:
            return CARTNode(
                is_leaf=True,
                predicted_class=most_common_class,
                class_distribution=class_counts,
                depth=depth,
                samples=n_samples,
                impurity=node_impurity
            )
        
        # 2. Profundidade máxima atingida
        if self.max_depth is not None and depth >= self.max_depth:
            return CARTNode(
                is_leaf=True,
                predicted_class=most_common_class,
                class_distribution=class_counts,
                depth=depth,
                samples=n_samples,
                impurity=node_impurity
            )
        
        # 3. Amostras insuficientes para split
        if n_samples < self.min_samples_split:
            return CARTNode(
                is_leaf=True,
                predicted_class=most_common_class,
                class_distribution=class_counts,
                depth=depth,
                samples=n_samples,
                impurity=node_impurity
            )
        
        # Encontrar melhor split binário
        best_split = self._find_best_split(X, y)
        
        if best_split is None:
            return CARTNode(
                is_leaf=True,
                predicted_class=most_common_class,
                class_distribution=class_counts,
                depth=depth,
                samples=n_samples,
                impurity=node_impurity
            )
        
        feature, split_info, impurity_decrease = best_split
        
        # 4. Redução de impureza insuficiente
        if impurity_decrease < self.min_impurity_decrease:
            return CARTNode(
                is_leaf=True,
                predicted_class=most_common_class,
                class_distribution=class_counts,
                depth=depth,
                samples=n_samples,
                impurity=node_impurity
            )
        
        # Criar nó interno
        node = CARTNode(
            is_leaf=False,
            feature=feature,
            split_type=self.feature_types[feature],
            class_distribution=class_counts,
            depth=depth,
            samples=n_samples,
            impurity=node_impurity
        )
        
        # Dividir dados baseado no tipo de split
        if self.feature_types[feature] == 'continuous':
            # Split contínuo binário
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
        
        else:
            # Split categórico binário
            # CART sempre faz splits binários mesmo para categóricas
            categories_left = split_info['categories_left']
            node.split_categories = set(categories_left)
            
            # Filho esquerdo: categorias em categories_left
            mask_left = X[feature].isin(categories_left)
            X_left = X[mask_left].reset_index(drop=True)
            y_left = y[mask_left].reset_index(drop=True) if hasattr(y, 'reset_index') else np.array(y)[mask_left]
            
            # Filho direito: categorias não em categories_left
            mask_right = ~mask_left
            X_right = X[mask_right].reset_index(drop=True)
            y_right = y[mask_right].reset_index(drop=True) if hasattr(y, 'reset_index') else np.array(y)[mask_right]
        
        # Construir filhos se tiverem amostras suficientes
        if len(X_left) >= self.min_samples_leaf:
            node.left_child = self._build_tree(X_left, y_left, depth + 1)
        else:
            node.left_child = CARTNode(
                is_leaf=True,
                predicted_class=most_common_class,
                class_distribution=class_counts,
                depth=depth + 1,
                samples=len(X_left),
                impurity=gini(y_left) if len(y_left) > 0 else 0
            )
        
        if len(X_right) >= self.min_samples_leaf:
            node.right_child = self._build_tree(X_right, y_right, depth + 1)
        else:
            node.right_child = CARTNode(
                is_leaf=True,
                predicted_class=most_common_class,
                class_distribution=class_counts,
                depth=depth + 1,
                samples=len(X_right),
                impurity=gini(y_right) if len(y_right) > 0 else 0
            )
        
        return node
    
    def _find_best_split(self, X, y):
        """
        Encontra o melhor split binário usando índice de Gini.
        
        Args:
            X (DataFrame): Dados de features
            y (array-like): Rótulos
            
        Returns:
            tuple: (feature, split_info, impurity_decrease) ou None
        """
        best_gini_gain = -1
        best_split = None
        
        for feature in self.feature_names:
            if self.feature_types[feature] == 'continuous':
                # Encontrar melhor threshold para feature contínua
                split_info = best_split_continuous(X[feature], y, criterion='gini')
                if split_info and split_info['gain'] > best_gini_gain:
                    best_gini_gain = split_info['gain']
                    best_split = (feature, split_info, best_gini_gain)
            
            else:
                # Encontrar melhor partição binária para feature categórica
                split_info = self._best_binary_categorical_split(X[feature], y)
                if split_info and split_info['gain'] > best_gini_gain:
                    best_gini_gain = split_info['gain']
                    best_split = (feature, split_info, best_gini_gain)
        
        return best_split
    
    def _best_binary_categorical_split(self, feature_values, y):
        """
        Encontra a melhor partição binária para uma feature categórica.
        
        Para features categóricas, CART testa todos os possíveis splits binários.
        
        Args:
            feature_values (Series): Valores da feature categórica
            y (array-like): Rótulos de classe
            
        Returns:
            dict: Informações do melhor split ou None
        """
        unique_values = list(feature_values.unique())
        n_values = len(unique_values)
        
        if n_values < 2:
            return None
        
        best_gini_gain = -1
        best_split = None
        
        # Para reduzir complexidade, usar heurística ordenada por proporção de classes
        if len(self.class_names) == 2:
            # Para classificação binária, ordenar por proporção da classe positiva
            target_class = self.class_names[1]  # assumir segunda classe como positiva
            
            value_ratios = []
            for value in unique_values:
                mask = feature_values == value
                subset_y = y[mask] if hasattr(y, '__getitem__') else np.array(y)[mask]
                if len(subset_y) > 0:
                    ratio = np.mean(subset_y == target_class)
                    value_ratios.append((value, ratio))
            
            # Ordenar por ratio
            value_ratios.sort(key=lambda x: x[1])
            sorted_values = [x[0] for x in value_ratios]
            
            # Testar splits consecutivos na ordem
            for i in range(1, len(sorted_values)):
                categories_left = sorted_values[:i]
                
                # Calcular ganho de Gini para este split
                gini_gain_value = self._calculate_binary_gini_gain(
                    feature_values, y, categories_left
                )
                
                if gini_gain_value > best_gini_gain:
                    best_gini_gain = gini_gain_value
                    best_split = {
                        'categories_left': categories_left,
                        'gain': gini_gain_value
                    }
        
        else:
            # Para classificação multi-classe, testar subconjuntos menores
            # (heurística: testar apenas subconjuntos de tamanho 1 a n//2)
            from itertools import combinations
            
            max_subset_size = min(n_values // 2, 3)  # Limitar para evitar explosão combinatorial
            
            for size in range(1, max_subset_size + 1):
                for categories_left in combinations(unique_values, size):
                    gini_gain_value = self._calculate_binary_gini_gain(
                        feature_values, y, categories_left
                    )
                    
                    if gini_gain_value > best_gini_gain:
                        best_gini_gain = gini_gain_value
                    best_split = {
                        'categories_left': list(categories_left),
                        'gain': gini_gain_value
                    }
        
        return best_split
    
    def _calculate_binary_gini_gain(self, feature_values, y, categories_left):
        """
        Calcula ganho de Gini para um split categórico binário.
        
        Args:
            feature_values (Series): Valores da feature
            y (array-like): Rótulos
            categories_left (list): Categorias para o filho esquerdo
            
        Returns:
            float: Ganho de Gini
        """
        # Dividir em dois grupos
        mask_left = feature_values.isin(categories_left)
        y_left = y[mask_left] if hasattr(y, '__getitem__') else np.array(y)[mask_left]
        y_right = y[~mask_left] if hasattr(y, '__getitem__') else np.array(y)[~mask_left]
        
        if len(y_left) == 0 or len(y_right) == 0:
            return 0.0
        
        # Calcular ganho de Gini
        n_total = len(y)
        n_left = len(y_left)
        n_right = len(y_right)
        
        gini_parent = gini(y)
        gini_left = gini(y_left)
        gini_right = gini(y_right)
        
        # Gini ponderado após split
        weighted_gini = (n_left / n_total) * gini_left + (n_right / n_total) * gini_right
        
        # Ganho = redução na impureza
        gain = gini_parent - weighted_gini
        return max(0.0, gain)
    
    def _cost_complexity_pruning(self):
        """
        Aplica poda por custo-complexidade (minimal cost-complexity pruning).
        """
        # Implementação simplificada da poda por custo-complexidade
        # Em uma implementação completa, seria necessário calcular a sequência
        # de árvores podadas e escolher baseado no alpha
        
        self._prune_node_if_beneficial(self.root)
    
    def _prune_node_if_beneficial(self, node):
        """
        Poda um nó se o custo-complexidade for benéfico.
        """
        if node.is_leaf:
            return
        
        # Podar filhos primeiro (bottom-up)
        if node.left_child:
            self._prune_node_if_beneficial(node.left_child)
        if node.right_child:
            self._prune_node_if_beneficial(node.right_child)
        
        # Calcular custo-complexidade
        # Custo da subárvore
        subtree_leaves = self._count_leaves(node)
        subtree_error = self._calculate_subtree_error(node)
        subtree_cost = subtree_error + self.ccp_alpha * subtree_leaves
        
        # Custo como folha
        leaf_error = node.impurity * node.samples
        leaf_cost = leaf_error + self.ccp_alpha * 1
        
        # Podar se custo como folha for menor
        if leaf_cost <= subtree_cost:
            # Converter para folha
            node.is_leaf = True
            node.predicted_class = max(node.class_distribution, key=node.class_distribution.get)
            node.left_child = None
            node.right_child = None
    
    def _count_leaves(self, node):
        """
        Conta o número de folhas na subárvore.
        """
        if node.is_leaf:
            return 1
        
        count = 0
        if node.left_child:
            count += self._count_leaves(node.left_child)
        if node.right_child:
            count += self._count_leaves(node.right_child)
        
        return count
    
    def _calculate_subtree_error(self, node):
        """
        Calcula o erro total na subárvore.
        """
        if node.is_leaf:
            return node.impurity * node.samples
        
        error = 0
        if node.left_child:
            error += self._calculate_subtree_error(node.left_child)
        if node.right_child:
            error += self._calculate_subtree_error(node.right_child)
        
        return error
    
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
            node (CARTNode): Nó atual da árvore
            
        Returns:
            Classe predita
        """
        if node.is_leaf:
            return node.predicted_class
        
        feature_value = sample[node.feature]
        
        # Decidir qual filho seguir
        if node.split_type == 'continuous':
            # Split contínuo
            if pd.isna(feature_value):
                # Tratar valor ausente - usar classe mais comum
                return max(node.class_distribution, key=node.class_distribution.get)
            
            if feature_value <= node.split_value:
                return self._predict_sample(sample, node.left_child)
            else:
                return self._predict_sample(sample, node.right_child)
        
        else:
            # Split categórico binário
            if feature_value in node.split_categories:
                return self._predict_sample(sample, node.left_child)
            else:
                return self._predict_sample(sample, node.right_child)
    
    def print_tree(self, indent=0):
        """
        Imprime a árvore no console em formato hierárquico.
        """
        if self.root is None:
            print("Árvore não construída. Execute fit() primeiro.")
            return
        
        print("ÁRVORE CART:")
        print("=" * 40)
        self._print_node(self.root, indent)
    
    def _print_node(self, node, indent=0):
        """
        Imprime um nó e seus filhos recursivamente.
        """
        indent_str = "  " * indent
        
        if node.is_leaf:
            main_class = node.predicted_class
            
            print(f"{indent_str}Predição: {main_class}")
            print(f"{indent_str}Amostras: {node.samples}")
            print(f"{indent_str}Impureza (Gini): {node.impurity:.3f}")
            print(f"{indent_str}Distribuição: {dict(node.class_distribution)}")
        else:
            print(f"{indent_str}Feature: {node.feature} ({node.split_type})")
            print(f"{indent_str}Amostras: {node.samples}")
            print(f"{indent_str}Impureza (Gini): {node.impurity:.3f}")
            print(f"{indent_str}Distribuição: {dict(node.class_distribution)}")
            
            if node.split_type == 'continuous':
                print(f"{indent_str}Threshold: {node.split_value:.3f}")
                
                if node.left_child:
                    print(f"{indent_str}  Esquerda ({node.feature} <= {node.split_value:.3f}):")
                    self._print_node(node.left_child, indent + 2)
                
                if node.right_child:
                    print(f"{indent_str}  Direita ({node.feature} > {node.split_value:.3f}):")
                    self._print_node(node.right_child, indent + 2)
            
            else:
                categories_left = list(node.split_categories)
                print(f"{indent_str}Categorias esquerda: {categories_left}")
                
                if node.left_child:
                    print(f"{indent_str}  Esquerda ({node.feature} in {categories_left}):")
                    self._print_node(node.left_child, indent + 2)
                
                if node.right_child:
                    print(f"{indent_str}  Direita ({node.feature} not in {categories_left}):")
                    self._print_node(node.right_child, indent + 2)
    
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
        Calcula importância das features baseada na redução total de impureza.
        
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
        Calcula importância recursivamente baseada na redução de impureza.
        """
        if not node.is_leaf and node.feature:
            # Calcular redução de impureza neste nó
            if node.left_child and node.right_child:
                n_samples = node.samples
                n_left = node.left_child.samples
                n_right = node.right_child.samples
                
                # Redução de impureza ponderada
                impurity_decrease = (
                    node.impurity - 
                    (n_left / n_samples) * node.left_child.impurity -
                    (n_right / n_samples) * node.right_child.impurity
                ) * n_samples
                
                importance[node.feature] += impurity_decrease
            
            # Recursão nos filhos
            if node.left_child:
                self._calculate_importance(node.left_child, importance)
            if node.right_child:
                self._calculate_importance(node.right_child, importance)


if __name__ == "__main__":
    """
    Teste básico do algoritmo CART.
    """
    print("Testando implementação CART...")
    
    # Dados de teste com features mistas
    X_test = pd.DataFrame({
        'idade': [25, 35, 45, 55, 65, 30, 40, 50],
        'salario': [30000, 50000, 80000, 100000, 120000, 40000, 70000, 90000],
        'experiencia': ['baixa', 'media', 'alta', 'alta', 'alta', 'baixa', 'media', 'alta'],
        'educacao': ['graduacao', 'pos', 'pos', 'mestrado', 'mestrado', 'graduacao', 'pos', 'mestrado']
    })
    y_test = pd.Series(['não', 'não', 'sim', 'sim', 'sim', 'não', 'sim', 'sim'])
    
    # Treinar modelo
    model = CART(max_depth=4, min_samples_split=2, min_samples_leaf=1, ccp_alpha=0.01)
    model.fit(X_test, y_test)
    
    # Testar predição
    predictions = model.predict(X_test)
    print(f"Predições: {predictions}")
    
    # Testar impressão
    model.print_tree()
    
    # Testar importância
    importance = model.get_feature_importance()
    print(f"Importância das features: {importance}")
    
    print("[OK] Teste CART concluído com sucesso!")
