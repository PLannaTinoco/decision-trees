"""
Script de exemplo completo comparando ID3, C4.5 e CART no dataset Titanic.

Este script demonstra como usar a biblioteca decision_tree implementada,
aplicando os três algoritmos ao Titanic, gerando métricas comparativas
e salvando todos os artefatos (árvores, regras, visualizações).
"""

import os
import sys
import time
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

# Adicionar o diretório src ao path para imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from decision_tree.id3 import ID3
from decision_tree.c45 import C45
from decision_tree.cart import CART
from decision_tree.utils.preprocessing import load_titanic, clean_titanic, discretize_for_id3, split_data


def ensure_output_dirs():
    """
    Cria diretórios de saída se não existirem.
    """
    output_dirs = [
        '../outputs/trees',
        '../outputs/rules', 
        '../outputs/metrics',
        '../outputs/visualizations'
    ]
    
    for dir_path in output_dirs:
        full_path = os.path.join(os.path.dirname(__file__), dir_path)
        os.makedirs(full_path, exist_ok=True)
        print(f"[OK] Diretório criado/verificado: {full_path}")


def load_and_prepare_data():
    """
    Carrega e prepara os dados do Titanic para todos os algoritmos.
    
    Returns:
        tuple: (X_id3, X_c45_cart, y, feature_info)
    """
    print("=" * 60)
    print("CARREGANDO E PREPARANDO DADOS DO TITANIC")
    print("=" * 60)
    
    # Carregar dados brutos
    train_df = load_titanic("../data/train.csv")
    print(f"Dados carregados: {len(train_df)} amostras")
    
    # Limpar dados
    train_cleaned = clean_titanic(train_df)
    print(f"Dados limpos: {len(train_cleaned)} amostras")
    
    # Separar features e target
    feature_cols = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
    X = train_cleaned[feature_cols].copy()
    y = train_cleaned['Survived'].copy()
    
    print(f"Features selecionadas: {feature_cols}")
    print(f"Distribuição de classes: {y.value_counts().to_dict()}")
    
    # Preparar dados para ID3 (apenas categóricos)
    print("\\nPreparando dados para ID3...")
    X_id3 = discretize_for_id3(X.copy())
    print(f"Features discretizadas para ID3: {list(X_id3.columns)}")
    
    # Preparar dados para C4.5 e CART (aceita features mistas)
    X_c45_cart = X.copy()
    
    # Informações sobre features
    feature_info = {
        'original_dtypes': X.dtypes.to_dict(),
        'id3_dtypes': X_id3.dtypes.to_dict(),
        'unique_counts': {col: X[col].nunique() for col in X.columns}
    }
    
    return X_id3, X_c45_cart, y, feature_info


def train_and_evaluate_model(model, model_name, X_train, X_test, y_train, y_test):
    """
    Treina um modelo e calcula métricas de avaliação.
    
    Args:
        model: Instância do modelo (ID3, C45, ou CART)
        model_name (str): Nome do modelo para logs
        X_train, X_test, y_train, y_test: Dados de treino e teste
        
    Returns:
        dict: Métricas e informações do modelo
    """
    print(f"\\n{'='*20} TREINANDO {model_name} {'='*20}")
    
    # Treinar modelo
    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time
    
    # Fazer predições
    start_time = time.time()
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    prediction_time = time.time() - start_time
    
    # Calcular métricas
    metrics = {
        'model_name': model_name,
        'training_time': training_time,
        'prediction_time': prediction_time,
        'train_accuracy': accuracy_score(y_train, y_pred_train),
        'test_accuracy': accuracy_score(y_test, y_pred_test),
        'train_precision': precision_score(y_train, y_pred_train, average='weighted', zero_division=0),
        'test_precision': precision_score(y_test, y_pred_test, average='weighted', zero_division=0),
        'train_recall': recall_score(y_train, y_pred_train, average='weighted', zero_division=0),
        'test_recall': recall_score(y_test, y_pred_test, average='weighted', zero_division=0),
        'train_f1': f1_score(y_train, y_pred_train, average='weighted', zero_division=0),
        'test_f1': f1_score(y_test, y_pred_test, average='weighted', zero_division=0),
        'feature_importance': model.get_feature_importance(),
        'predictions_train': y_pred_train,
        'predictions_test': y_pred_test
    }
    
    # Imprimir resultados
    print(f"Tempo de treinamento: {training_time:.3f}s")
    print(f"Tempo de predição: {prediction_time:.3f}s")
    print(f"Acurácia treino: {metrics['train_accuracy']:.3f}")
    print(f"Acurácia teste: {metrics['test_accuracy']:.3f}")
    print(f"F1-score teste: {metrics['test_f1']:.3f}")
    
    # Relatório de classificação detalhado
    print("\\nRelatório de classificação (teste):")
    print(classification_report(y_test, y_pred_test, zero_division=0))
    
    # Matriz de confusão
    print("\\nMatriz de confusão (teste):")
    print(confusion_matrix(y_test, y_pred_test))
    
    return metrics


def save_model_artifacts(model, model_name, metrics):
    """
    Salva artefatos do modelo (árvore em texto, regras, visualização).
    
    Args:
        model: Modelo treinado
        model_name (str): Nome do modelo
        metrics (dict): Métricas do modelo
    """
    print(f"\\nSalvando artefatos do {model_name}...")
    
    base_path = os.path.join(os.path.dirname(__file__), '..', 'outputs')
    
    try:
        # Salvar árvore em formato texto
        tree_path = os.path.join(base_path, 'trees', f'{model_name.lower()}_tree.txt')
        model.export_text(tree_path)
        print(f"[OK] Árvore salva: {tree_path}")
        
        # Salvar visualização da árvore
        viz_path = os.path.join(base_path, 'visualizations', f'{model_name.lower()}_tree.png')
        model.save_plot(viz_path)
        print(f"[OK] Visualização salva: {viz_path}")
        
    except Exception as e:
        print(f"⚠ Erro ao salvar artefatos do {model_name}: {e}")
    
    # Salvar métricas detalhadas
    try:
        metrics_path = os.path.join(base_path, 'metrics', f'{model_name.lower()}_metrics.txt')
        with open(metrics_path, 'w', encoding='utf-8') as f:
            f.write(f"MÉTRICAS DETALHADAS - {model_name}\\n")
            f.write("=" * 50 + "\\n\\n")
            
            f.write(f"Tempo de treinamento: {metrics['training_time']:.3f}s\\n")
            f.write(f"Tempo de predição: {metrics['prediction_time']:.3f}s\\n\\n")
            
            f.write("MÉTRICAS DE TREINO:\\n")
            f.write(f"  Acurácia: {metrics['train_accuracy']:.3f}\\n")
            f.write(f"  Precisão: {metrics['train_precision']:.3f}\\n")
            f.write(f"  Recall: {metrics['train_recall']:.3f}\\n")
            f.write(f"  F1-score: {metrics['train_f1']:.3f}\\n\\n")
            
            f.write("MÉTRICAS DE TESTE:\\n")
            f.write(f"  Acurácia: {metrics['test_accuracy']:.3f}\\n")
            f.write(f"  Precisão: {metrics['test_precision']:.3f}\\n")
            f.write(f"  Recall: {metrics['test_recall']:.3f}\\n")
            f.write(f"  F1-score: {metrics['test_f1']:.3f}\\n\\n")
            
            f.write("IMPORTÂNCIA DAS FEATURES:\\n")
            importance = metrics['feature_importance']
            for feature, score in sorted(importance.items(), key=lambda x: x[1], reverse=True):
                f.write(f"  {feature}: {score:.3f}\\n")
        
        print(f"[OK] Métricas salvas: {metrics_path}")
        
    except Exception as e:
        print(f"⚠ Erro ao salvar métricas do {model_name}: {e}")


def create_comparison_report(all_metrics, feature_info):
    """
    Cria relatório comparativo entre os três algoritmos.
    
    Args:
        all_metrics (list): Lista com métricas de todos os modelos
        feature_info (dict): Informações sobre as features
    """
    print("\\n" + "=" * 60)
    print("CRIANDO RELATÓRIO COMPARATIVO")
    print("=" * 60)
    
    # Criar DataFrame comparativo
    comparison_data = []
    for metrics in all_metrics:
        comparison_data.append({
            'Algoritmo': metrics['model_name'],
            'Acurácia Treino': f"{metrics['train_accuracy']:.3f}",
            'Acurácia Teste': f"{metrics['test_accuracy']:.3f}",
            'F1-Score Teste': f"{metrics['test_f1']:.3f}",
            'Tempo Treino (s)': f"{metrics['training_time']:.3f}",
            'Tempo Predição (s)': f"{metrics['prediction_time']:.3f}"
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    
    print("\\nCOMPARAÇÃO GERAL DOS ALGORITMOS:")
    print(comparison_df.to_string(index=False))
    
    # Encontrar melhor modelo por métrica
    best_models = {
        'Melhor Acurácia Teste': max(all_metrics, key=lambda x: x['test_accuracy'])['model_name'],
        'Melhor F1-Score': max(all_metrics, key=lambda x: x['test_f1'])['model_name'],
        'Mais Rápido Treino': min(all_metrics, key=lambda x: x['training_time'])['model_name'],
        'Mais Rápido Predição': min(all_metrics, key=lambda x: x['prediction_time'])['model_name']
    }
    
    print("\\nMELHORES MODELOS POR MÉTRICA:")
    for metric, model in best_models.items():
        print(f"  {metric}: {model}")
    
    # Salvar relatório completo
    report_path = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'metrics', 'comparison_report.txt')
    
    try:
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("RELATÓRIO COMPARATIVO - ALGORITMOS DE ÁRVORE DE DECISÃO\\n")
            f.write("Dataset: Titanic\\n")
            f.write("=" * 70 + "\\n\\n")
            
            f.write("INFORMAÇÕES DOS DADOS:\\n")
            f.write(f"Features originais: {list(feature_info['original_dtypes'].keys())}\\n")
            f.write(f"Total de amostras processadas: Varia por algoritmo\\n\\n")
            
            f.write("COMPARAÇÃO GERAL:\\n")
            f.write(comparison_df.to_string(index=False))
            f.write("\\n\\n")
            
            f.write("MELHORES MODELOS POR MÉTRICA:\\n")
            for metric, model in best_models.items():
                f.write(f"  {metric}: {model}\\n")
            f.write("\\n")
            
            f.write("ANÁLISE DETALHADA POR ALGORITMO:\\n\\n")
            
            for metrics in all_metrics:
                f.write(f"{metrics['model_name']}:\\n")
                f.write("-" * 20 + "\\n")
                f.write(f"  Acurácia (treino/teste): {metrics['train_accuracy']:.3f} / {metrics['test_accuracy']:.3f}\\n")
                f.write(f"  F1-Score (treino/teste): {metrics['train_f1']:.3f} / {metrics['test_f1']:.3f}\\n")
                f.write(f"  Tempo treinamento: {metrics['training_time']:.3f}s\\n")
                f.write(f"  Features mais importantes:\\n")
                
                importance = metrics['feature_importance']
                top_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:3]
                for feature, score in top_features:
                    f.write(f"    {feature}: {score:.3f}\\n")
                f.write("\\n")
        
        print(f"[OK] Relatório comparativo salvo: {report_path}")
        
    except Exception as e:
        print(f"⚠ Erro ao salvar relatório comparativo: {e}")
    
    # Criar gráfico comparativo
    create_comparison_plots(all_metrics)


def create_comparison_plots(all_metrics):
    """
    Cria gráficos comparativos entre os algoritmos.
    
    Args:
        all_metrics (list): Lista com métricas de todos os modelos
    """
    try:
        # Preparar dados para gráficos
        model_names = [m['model_name'] for m in all_metrics]
        test_accuracies = [m['test_accuracy'] for m in all_metrics]
        f1_scores = [m['test_f1'] for m in all_metrics]
        training_times = [m['training_time'] for m in all_metrics]
        
        # Criar figura com subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Comparação de Algoritmos de Árvore de Decisão - Dataset Titanic', fontsize=16)
        
        # Gráfico 1: Acurácia de Teste
        axes[0, 0].bar(model_names, test_accuracies, color=['blue', 'green', 'red'], alpha=0.7)
        axes[0, 0].set_title('Acurácia no Conjunto de Teste')
        axes[0, 0].set_ylabel('Acurácia')
        axes[0, 0].set_ylim(0, 1)
        for i, v in enumerate(test_accuracies):
            axes[0, 0].text(i, v + 0.01, f'{v:.3f}', ha='center')
        
        # Gráfico 2: F1-Score
        axes[0, 1].bar(model_names, f1_scores, color=['blue', 'green', 'red'], alpha=0.7)
        axes[0, 1].set_title('F1-Score no Conjunto de Teste')
        axes[0, 1].set_ylabel('F1-Score')
        axes[0, 1].set_ylim(0, 1)
        for i, v in enumerate(f1_scores):
            axes[0, 1].text(i, v + 0.01, f'{v:.3f}', ha='center')
        
        # Gráfico 3: Tempo de Treinamento
        axes[1, 0].bar(model_names, training_times, color=['blue', 'green', 'red'], alpha=0.7)
        axes[1, 0].set_title('Tempo de Treinamento')
        axes[1, 0].set_ylabel('Tempo (segundos)')
        for i, v in enumerate(training_times):
            axes[1, 0].text(i, v + max(training_times) * 0.01, f'{v:.3f}s', ha='center')
        
        # Gráfico 4: Importância das Features (exemplo com ID3)
        id3_metrics = next(m for m in all_metrics if m['model_name'] == 'ID3')
        importance = id3_metrics['feature_importance']
        features = list(importance.keys())
        scores = list(importance.values())
        
        axes[1, 1].barh(features, scores, alpha=0.7)
        axes[1, 1].set_title('Importância das Features (ID3)')
        axes[1, 1].set_xlabel('Score de Importância')
        
        plt.tight_layout()
        
        # Salvar gráfico
        plot_path = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'visualizations', 'algorithm_comparison.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"[OK] Gráficos comparativos salvos: {plot_path}")
        
    except Exception as e:
        print(f"⚠ Erro ao criar gráficos comparativos: {e}")


def main():
    """
    Função principal que executa todo o pipeline de comparação.
    """
    print("COMPARAÇÃO DE ALGORITMOS DE ÁRVORE DE DECISÃO")
    print("Dataset: Titanic")
    print("Algoritmos: ID3, C4.5, CART")
    print("=" * 70)
    
    # Criar diretórios de saída
    ensure_output_dirs()
    
    # Carregar e preparar dados
    X_id3, X_c45_cart, y, feature_info = load_and_prepare_data()
    
    # Dividir dados em treino e teste (mesmo split para todos os algoritmos)
    print("\\nDividindo dados em treino/teste...")
    
    # Criar DataFrames completos para usar split_data
    df_id3 = X_id3.copy()
    df_id3['Survived'] = y
    
    df_c45_cart = X_c45_cart.copy()
    df_c45_cart['Survived'] = y
    
    # Para ID3 (dados discretizados)
    X_train_id3, X_test_id3, y_train, y_test = split_data(df_id3, target='Survived', test_size=0.2, random_state=42)
    
    # Para C4.5 e CART (dados originais) - usar mesmo random_state para splits idênticos
    X_train_c45_cart, X_test_c45_cart, _, _ = split_data(df_c45_cart, target='Survived', test_size=0.2, random_state=42)
    
    print(f"Dados de treino: {len(X_train_id3)} amostras")
    print(f"Dados de teste: {len(X_test_id3)} amostras")
    
    # Lista para armazenar métricas de todos os modelos
    all_metrics = []
    
    # ========== ID3 ==========
    print("\\n" + "=" * 60)
    print("Algoritmo ID3 - Apenas features categóricas")
    id3_model = ID3(
        max_depth=10,
        min_samples_split=5,
        min_impurity_decrease=0.01
    )
    
    id3_metrics = train_and_evaluate_model(
        id3_model, 'ID3', X_train_id3, X_test_id3, y_train, y_test
    )
    all_metrics.append(id3_metrics)
    save_model_artifacts(id3_model, 'ID3', id3_metrics)
    
    # ========== C4.5 ==========
    print("\\n" + "🌲" * 20)
    print("Algoritmo C4.5 - Features mistas com gain ratio")
    c45_model = C45(
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        min_impurity_decrease=0.01,
        pruning=True
    )
    
    c45_metrics = train_and_evaluate_model(
        c45_model, 'C4.5', X_train_c45_cart, X_test_c45_cart, y_train, y_test
    )
    all_metrics.append(c45_metrics)
    save_model_artifacts(c45_model, 'C4.5', c45_metrics)
    
    # ========== CART ==========
    print("\\n" + "🎋" * 20) 
    print("Algoritmo CART - Splits binários com índice de Gini")
    cart_model = CART(
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        min_impurity_decrease=0.01,
        ccp_alpha=0.01
    )
    
    cart_metrics = train_and_evaluate_model(
        cart_model, 'CART', X_train_c45_cart, X_test_c45_cart, y_train, y_test
    )
    all_metrics.append(cart_metrics)
    save_model_artifacts(cart_model, 'CART', cart_metrics)
    
    # ========== RELATÓRIO FINAL ==========
    create_comparison_report(all_metrics, feature_info)  
    
    print("\\n" + "=" * 60)
    print("EXECUÇÃO CONCLUÍDA COM SUCESSO!")
    print("=" * 60)
    print("\\nArtefatos gerados:")
    print("* outputs/trees/ - Árvores em formato texto")
    print("* outputs/visualizations/ - Gráficos das árvores")
    print("* outputs/metrics/ - Métricas detalhadas e comparação")
    print("\\nPara visualizar os resultados, consulte os arquivos gerados.")


if __name__ == "__main__":
    """
    Ponto de entrada do script.
    
    Execute este script para comparar os três algoritmos de árvore de decisão
    implementados (ID3, C4.5, CART) no dataset Titanic.
    
    Uso:
        python run_all_titanic.py
    """
    try:
        main()
    except KeyboardInterrupt:
        print("\\n\\n⚠ Execução interrompida pelo usuário.")
    except Exception as e:
        print(f"\\n\\n[ERRO] Erro durante a execução: {e}")
        import traceback
        traceback.print_exc()