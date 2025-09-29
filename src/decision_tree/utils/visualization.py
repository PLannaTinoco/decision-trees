"""
Módulo de visualização de árvores de decisão.

Implementa diferentes formas de visualizar e exportar árvores de decisão:
- Texto ASCII para console e arquivos
- Regras if-then em formato legível
- Gráficos usando Graphviz ou NetworkX
"""

import os
import matplotlib.pyplot as plt
import networkx as nx
from collections import Counter


def tree_to_text(node, feature_names=None, class_names=None, indent=0):
    """
    Converte uma árvore de decisão para representação textual hierárquica.
    
    Args:
        node: Nó da árvore (deve ter atributos como is_leaf, feature, etc.)
        feature_names (list, optional): Nomes das features para exibição
        class_names (list, optional): Nomes das classes para exibição
        indent (int): Nível de indentação atual
        
    Returns:
        str: Representação textual da árvore
    """
    text_lines = []
    indent_str = "  " * indent
    
    if hasattr(node, 'is_leaf') and node.is_leaf:
        # Nó folha - mostrar classe predita e estatísticas
        class_label = node.predicted_class
        if class_names and class_label < len(class_names):
            class_label = class_names[class_label]
        
        # Mostrar distribuição de classes se disponível
        if hasattr(node, 'class_distribution'):
            dist_str = str(dict(node.class_distribution))
            text_lines.append(f"{indent_str}Predição: {class_label} {dist_str}")
        else:
            text_lines.append(f"{indent_str}Predição: {class_label}")
    
    else:
        # Nó interno - mostrar condição de split
        feature_name = node.feature
        if feature_names and isinstance(node.feature, int) and node.feature < len(feature_names):
            feature_name = feature_names[node.feature]
        
        if hasattr(node, 'threshold'):
            # Split contínuo
            text_lines.append(f"{indent_str}Se {feature_name} <= {node.threshold:.3f}:")
            if hasattr(node, 'left'):
                text_lines.extend(tree_to_text(node.left, feature_names, class_names, indent + 1).split('\n'))
            
            text_lines.append(f"{indent_str}Senão ({feature_name} > {node.threshold:.3f}):")
            if hasattr(node, 'right'):
                text_lines.extend(tree_to_text(node.right, feature_names, class_names, indent + 1).split('\n'))
        
        elif hasattr(node, 'children') and isinstance(node.children, dict):
            # Split categórico multi-ramo
            text_lines.append(f"{indent_str}{feature_name}:")
            for value, child in node.children.items():
                text_lines.append(f"{indent_str}  Se {feature_name} = {value}:")
                text_lines.extend(tree_to_text(child, feature_names, class_names, indent + 2).split('\n'))
        
        elif hasattr(node, 'split_values') and isinstance(node.split_values, dict):
            # Split categórico binário (CART)
            left_values = node.split_values['left']
            right_values = node.split_values['right']
            
            text_lines.append(f"{indent_str}Se {feature_name} em {set(left_values)}:")
            if hasattr(node, 'left'):
                text_lines.extend(tree_to_text(node.left, feature_names, class_names, indent + 1).split('\n'))
            
            text_lines.append(f"{indent_str}Senão ({feature_name} em {set(right_values)}):")
            if hasattr(node, 'right'):
                text_lines.extend(tree_to_text(node.right, feature_names, class_names, indent + 1).split('\n'))
    
    return '\n'.join(line for line in text_lines if line.strip())


def tree_to_rules(node, feature_names=None, class_names=None, current_rule=""):
    """
    Converte uma árvore em lista de regras if-then.
    
    Args:
        node: Nó da árvore
        feature_names (list, optional): Nomes das features
        class_names (list, optional): Nomes das classes
        current_rule (str): Regra acumulada até o momento
        
    Returns:
        list: Lista de strings com regras if-then
    """
    rules = []
    
    if hasattr(node, 'is_leaf') and node.is_leaf:
        # Nó folha - finalizar regra
        class_label = node.predicted_class
        if class_names and class_label < len(class_names):
            class_label = class_names[class_label]
        
        # Criar regra completa
        if current_rule:
            rule = f"SE {current_rule} ENTÃO Classe = {class_label}"
        else:
            rule = f"Classe = {class_label}"
        
        # Adicionar estatísticas se disponíveis
        if hasattr(node, 'class_distribution'):
            total_samples = sum(node.class_distribution.values())
            confidence = node.class_distribution.get(node.predicted_class, 0) / total_samples
            rule += f" (confiança: {confidence:.2f}, amostras: {total_samples})"
        
        rules.append(rule)
    
    else:
        # Nó interno - construir condições
        feature_name = node.feature
        if feature_names and isinstance(node.feature, int) and node.feature < len(feature_names):
            feature_name = feature_names[node.feature]
        
        if hasattr(node, 'threshold'):
            # Split contínuo
            left_condition = f"{feature_name} <= {node.threshold:.3f}"
            right_condition = f"{feature_name} > {node.threshold:.3f}"
            
            left_rule = f"{current_rule} E {left_condition}" if current_rule else left_condition
            right_rule = f"{current_rule} E {right_condition}" if current_rule else right_condition
            
            if hasattr(node, 'left'):
                rules.extend(tree_to_rules(node.left, feature_names, class_names, left_rule))
            if hasattr(node, 'right'):
                rules.extend(tree_to_rules(node.right, feature_names, class_names, right_rule))
        
        elif hasattr(node, 'children') and isinstance(node.children, dict):
            # Split categórico multi-ramo
            for value, child in node.children.items():
                condition = f"{feature_name} = {value}"
                new_rule = f"{current_rule} E {condition}" if current_rule else condition
                rules.extend(tree_to_rules(child, feature_names, class_names, new_rule))
        
        elif hasattr(node, 'split_values') and isinstance(node.split_values, dict):
            # Split categórico binário
            left_values = list(node.split_values['left'])
            right_values = list(node.split_values['right'])
            
            left_condition = f"{feature_name} em {left_values}"
            right_condition = f"{feature_name} em {right_values}"
            
            left_rule = f"{current_rule} E {left_condition}" if current_rule else left_condition
            right_rule = f"{current_rule} E {right_condition}" if current_rule else right_condition
            
            if hasattr(node, 'left'):
                rules.extend(tree_to_rules(node.left, feature_names, class_names, left_rule))
            if hasattr(node, 'right'):
                rules.extend(tree_to_rules(node.right, feature_names, class_names, right_rule))
    
    return rules


def save_tree_text(node, filepath, feature_names=None, class_names=None):
    """
    Salva representação textual da árvore em arquivo.
    
    Args:
        node: Nó raiz da árvore
        filepath (str): Caminho do arquivo de saída
        feature_names (list, optional): Nomes das features
        class_names (list, optional): Nomes das classes
    """
    # Criar diretório se não existir
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    # Gerar conteúdo
    tree_text = tree_to_text(node, feature_names, class_names)
    rules = tree_to_rules(node, feature_names, class_names)
    
    # Escrever arquivo
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write("ÁRVORE DE DECISÃO\n")
        f.write("=" * 50 + "\n\n")
        f.write("Estrutura hierárquica:\n")
        f.write("-" * 25 + "\n")
        f.write(tree_text)
        f.write("\n\n")
        f.write("Regras de decisão:\n")
        f.write("-" * 20 + "\n")
        for i, rule in enumerate(rules, 1):
            f.write(f"{i}. {rule}\n")
    
    print(f"Árvore salva em formato texto: {filepath}")


def plot_tree_networkx(node, filepath=None, feature_names=None, class_names=None):
    """
    Visualiza árvore usando NetworkX e Matplotlib.
    
    Alternativa ao Graphviz para casos onde este não está disponível.
    
    Args:
        node: Nó raiz da árvore
        filepath (str, optional): Caminho para salvar a imagem
        feature_names (list, optional): Nomes das features
        class_names (list, optional): Nomes das classes
    """
    # Criar grafo
    G = nx.DiGraph()
    pos = {}
    labels = {}
    colors = []
    
    # Função recursiva para adicionar nós
    def add_nodes(current_node, node_id=0, x=0, y=0, level=0, parent_id=None):
        # Determinar label do nó
        if hasattr(current_node, 'is_leaf') and current_node.is_leaf:
            # Nó folha
            class_label = current_node.predicted_class
            if class_names and class_label < len(class_names):
                class_label = class_names[class_label]
            
            label = f"Classe: {class_label}"
            if hasattr(current_node, 'class_distribution'):
                total = sum(current_node.class_distribution.values())
                label += f"\n({total} amostras)"
            
            colors.append('lightgreen')
        else:
            # Nó interno
            feature_name = current_node.feature
            if feature_names and isinstance(current_node.feature, int):
                if current_node.feature < len(feature_names):
                    feature_name = feature_names[current_node.feature]
            
            if hasattr(current_node, 'threshold'):
                label = f"{feature_name}\n<= {current_node.threshold:.3f}?"
            else:
                label = f"{feature_name}"
            
            colors.append('lightblue')
        
        # Adicionar nó ao grafo
        G.add_node(node_id)
        pos[node_id] = (x, y)
        labels[node_id] = label
        
        # Adicionar aresta do pai
        if parent_id is not None:
            G.add_edge(parent_id, node_id)
        
        # Processar filhos
        next_id = node_id + 1
        
        if hasattr(current_node, 'left') and hasattr(current_node, 'right'):
            # Split binário
            next_id = add_nodes(current_node.left, next_id, x - 1, y - 1, level + 1, node_id)
            next_id = add_nodes(current_node.right, next_id, x + 1, y - 1, level + 1, node_id)
        
        elif hasattr(current_node, 'children') and isinstance(current_node.children, dict):
            # Split multi-ramo
            n_children = len(current_node.children)
            for i, (value, child) in enumerate(current_node.children.items()):
                child_x = x + (i - n_children/2 + 0.5) * 0.8
                next_id = add_nodes(child, next_id, child_x, y - 1, level + 1, node_id)
        
        return next_id
    
    # Construir grafo
    add_nodes(node)
    
    # Criar figura
    plt.figure(figsize=(12, 8))
    
    # Desenhar grafo
    nx.draw(G, pos, labels=labels, node_color=colors, 
            node_size=3000, font_size=8, font_weight='bold',
            arrows=True, arrowsize=20, edge_color='gray')
    
    plt.title("Árvore de Decisão", fontsize=14, fontweight='bold')
    plt.axis('off')
    
    # Salvar se solicitado
    if filepath:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"Árvore salva como imagem: {filepath}")
    
    plt.tight_layout()
    return plt.gcf()


def plot_tree_graphviz(node, filepath, feature_names=None, class_names=None):
    """
    Visualiza árvore usando Graphviz (se disponível).
    
    Args:
        node: Nó raiz da árvore
        filepath (str): Caminho para salvar a imagem
        feature_names (list, optional): Nomes das features
        class_names (list, optional): Nomes das classes
    """
    try:
        import graphviz
    except ImportError:
        print("Graphviz não disponível, usando NetworkX como alternativa...")
        return plot_tree_networkx(node, filepath, feature_names, class_names)
    
    # Criar objeto Graphviz
    dot = graphviz.Digraph(comment='Decision Tree')
    dot.attr(rankdir='TB')
    
    # Função recursiva para adicionar nós
    def add_graphviz_nodes(current_node, node_id=0, parent_id=None, edge_label=""):
        # Determinar label e cor do nó
        if hasattr(current_node, 'is_leaf') and current_node.is_leaf:
            # Nó folha
            class_label = current_node.predicted_class
            if class_names and class_label < len(class_names):
                class_label = class_names[class_label]
            
            label = f"Classe: {class_label}"
            if hasattr(current_node, 'class_distribution'):
                total = sum(current_node.class_distribution.values())
                label += f"\\n({total} amostras)"
            
            dot.node(str(node_id), label, style='filled', fillcolor='lightgreen')
        else:
            # Nó interno
            feature_name = current_node.feature
            if feature_names and isinstance(current_node.feature, int):
                if current_node.feature < len(feature_names):
                    feature_name = feature_names[current_node.feature]
            
            if hasattr(current_node, 'threshold'):
                label = f"{feature_name}\\n<= {current_node.threshold:.3f}?"
            else:
                label = f"{feature_name}"
            
            dot.node(str(node_id), label, style='filled', fillcolor='lightblue')
        
        # Adicionar aresta do pai
        if parent_id is not None:
            dot.edge(str(parent_id), str(node_id), label=edge_label)
        
        # Processar filhos
        next_id = node_id + 1
        
        if hasattr(current_node, 'left') and hasattr(current_node, 'right'):
            # Split binário
            next_id = add_graphviz_nodes(current_node.left, next_id, node_id, "Sim")
            next_id = add_graphviz_nodes(current_node.right, next_id, node_id, "Não")
        
        elif hasattr(current_node, 'children') and isinstance(current_node.children, dict):
            # Split multi-ramo
            for value, child in current_node.children.items():
                next_id = add_graphviz_nodes(child, next_id, node_id, str(value))
        
        return next_id
    
    # Construir grafo
    add_graphviz_nodes(node)
    
    # Renderizar e salvar
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    base_name = os.path.splitext(filepath)[0]
    dot.render(base_name, format='png', cleanup=True)
    print(f"Árvore salva com Graphviz: {filepath}")


if __name__ == "__main__":
    """
    Teste básico das funções de visualização com uma árvore mock.
    """
    print("Testando módulo de visualização...")
    
    # Criar nó mock para teste
    class MockNode:
        def __init__(self, is_leaf=False):
            self.is_leaf = is_leaf
    
    class MockLeaf(MockNode):
        def __init__(self, predicted_class, class_distribution=None):
            super().__init__(is_leaf=True)
            self.predicted_class = predicted_class
            self.class_distribution = class_distribution or {predicted_class: 10}
    
    class MockInternal(MockNode):
        def __init__(self, feature, threshold=None, children=None):
            super().__init__(is_leaf=False)
            self.feature = feature
            if threshold is not None:
                self.threshold = threshold
                self.left = None
                self.right = None
            else:
                self.children = children or {}
    
    # Criar árvore de teste simples
    root = MockInternal(0, threshold=2.5)
    root.left = MockLeaf(0, {0: 8, 1: 2})
    root.right = MockLeaf(1, {0: 1, 1: 9})
    
    # Testar conversão para texto
    text = tree_to_text(root, feature_names=['idade'], class_names=['não', 'sim'])
    assert len(text) > 0, "Conversão para texto falhou"
    print("[OK] Conversão para texto funcionando")
    
    # Testar conversão para regras
    rules = tree_to_rules(root, feature_names=['idade'], class_names=['não', 'sim'])
    assert len(rules) >= 2, "Conversão para regras falhou"
    print("[OK] Conversão para regras funcionando")
    
    print("\nTodos os testes de visualização passaram!")