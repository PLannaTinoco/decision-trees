"""
Módulo de preprocessamento para o dataset Titanic.

Este módulo contém funções para carregar, limpar e preparar os dados
do Titanic para uso com os algoritmos de árvore de decisão.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


def load_titanic(path="data/train.csv"):
    """
    Carrega o dataset Titanic a partir do arquivo CSV.
    
    Args:
        path (str): Caminho para o arquivo CSV do Titanic
        
    Returns:
        pd.DataFrame: DataFrame com os dados brutos do Titanic
        
    Raises:
        FileNotFoundError: Se o arquivo não for encontrado
    """
    try:
        df = pd.read_csv(path)
        print(f"Dataset carregado: {df.shape[0]} amostras, {df.shape[1]} colunas")
        return df
    except FileNotFoundError:
        raise FileNotFoundError(f"Arquivo não encontrado: {path}")


def clean_titanic(df, keep_cols=None, one_hot=False):
    """
    Limpa e prepara o dataset Titanic para treinamento.
    
    Aplica as seguintes transformações:
    1. Remove colunas não úteis (PassengerId, Name, Ticket, Cabin)
    2. Trata valores ausentes usando estratégias apropriadas
    3. Converte variáveis categóricas
    
    Args:
        df (pd.DataFrame): DataFrame bruto do Titanic
        keep_cols (list, optional): Colunas adicionais para manter
        one_hot (bool): Se True, aplica one-hot encoding nas categóricas
        
    Returns:
        pd.DataFrame: DataFrame limpo e preparado
    """
    # Criar cópia para não modificar o original
    df_clean = df.copy()
    
    # Colunas a remover por padrão (não informativas ou muito esparsas)
    cols_to_drop = ['PassengerId', 'Name', 'Ticket', 'Cabin']
    
    # Manter colunas específicas se solicitado
    if keep_cols:
        cols_to_drop = [col for col in cols_to_drop if col not in keep_cols]
    
    # Remover colunas não úteis
    df_clean = df_clean.drop(columns=[col for col in cols_to_drop if col in df_clean.columns])
    
    # Tratar valores ausentes
    
    # Age: preencher com média
    # Justificativa: Age é uma variável importante e a média preserva a distribuição central
    if 'Age' in df_clean.columns and df_clean['Age'].isna().any():
        mean_age = df_clean['Age'].mean()
        df_clean['Age'] = df_clean['Age'].fillna(mean_age)
        print(f"Valores ausentes em Age preenchidos com média: {mean_age:.2f}")
    
    # Fare: preencher com média
    # Justificativa: Similar ao Age, preserva a tendência central dos preços
    if 'Fare' in df_clean.columns and df_clean['Fare'].isna().any():
        mean_fare = df_clean['Fare'].mean()
        df_clean['Fare'] = df_clean['Fare'].fillna(mean_fare)
        print(f"Valores ausentes em Fare preenchidos com média: {mean_fare:.2f}")
    
    # Embarked: preencher com moda
    # Justificativa: Para variável categórica, a moda (valor mais frequente) é mais apropriada
    if 'Embarked' in df_clean.columns and df_clean['Embarked'].isna().any():
        mode_embarked = df_clean['Embarked'].mode()[0]
        df_clean['Embarked'] = df_clean['Embarked'].fillna(mode_embarked)
        print(f"Valores ausentes em Embarked preenchidos com moda: {mode_embarked}")
    
    # Converter variáveis categóricas
    if 'Sex' in df_clean.columns:
        if one_hot:
            # One-hot encoding
            sex_dummies = pd.get_dummies(df_clean['Sex'], prefix='Sex')
            df_clean = pd.concat([df_clean.drop('Sex', axis=1), sex_dummies], axis=1)
        else:
            # Label encoding: male=0, female=1
            df_clean['Sex'] = df_clean['Sex'].map({'male': 0, 'female': 1})
    
    if 'Embarked' in df_clean.columns:
        if one_hot:
            # One-hot encoding
            embarked_dummies = pd.get_dummies(df_clean['Embarked'], prefix='Embarked')
            df_clean = pd.concat([df_clean.drop('Embarked', axis=1), embarked_dummies], axis=1)
        else:
            # Label encoding: C=0, Q=1, S=2
            embarked_mapping = {'C': 0, 'Q': 1, 'S': 2}
            df_clean['Embarked'] = df_clean['Embarked'].map(embarked_mapping)
    
    print(f"Dataset limpo: {df_clean.shape[0]} amostras, {df_clean.shape[1]} colunas")
    print(f"Valores ausentes restantes: {df_clean.isna().sum().sum()}")
    
    return df_clean


def discretize_for_id3(df, cols=["Age", "Fare"], n_bins=5, method="quantile"):
    """
    Discretiza variáveis contínuas para uso com o algoritmo ID3.
    
    O ID3 trabalha apenas com atributos categóricos, então variáveis contínuas
    precisam ser discretizadas. Usamos quantis para preservar o balanceamento
    entre as bins e evitar bins vazias.
    
    Args:
        df (pd.DataFrame): DataFrame com dados limpos
        cols (list): Lista de colunas para discretizar
        n_bins (int): Número de bins para discretização
        method (str): Método de discretização ('quantile' ou 'uniform')
        
    Returns:
        pd.DataFrame: DataFrame com colunas discretizadas
        
    Raises:
        ValueError: Se método não for suportado
    """
    df_disc = df.copy()
    
    if method not in ['quantile', 'uniform']:
        raise ValueError("Método deve ser 'quantile' ou 'uniform'")
    
    for col in cols:
        if col in df_disc.columns:
            if method == 'quantile':
                # Discretização por quantis (equal-frequency)
                # Preserva balanceamento entre bins
                df_disc[f'{col}_disc'] = pd.qcut(
                    df_disc[col], 
                    q=n_bins, 
                    labels=[f'{col}_bin_{i}' for i in range(n_bins)],
                    duplicates='drop'  # Remove bins duplicadas se houver
                )
            else:  # uniform
                # Discretização uniforme (equal-width)
                df_disc[f'{col}_disc'] = pd.cut(
                    df_disc[col], 
                    bins=n_bins, 
                    labels=[f'{col}_bin_{i}' for i in range(n_bins)]
                )
            
            # Remover coluna original para forçar uso da discretizada
            df_disc = df_disc.drop(columns=[col])
            print(f"Coluna {col} discretizada em {n_bins} bins usando método {method}")
    
    return df_disc


def split_data(df, target="Survived", test_size=0.2, stratify=True, random_state=42):
    """
    Divide o dataset em conjuntos de treino e teste.
    
    Args:
        df (pd.DataFrame): DataFrame preparado
        target (str): Nome da coluna alvo
        test_size (float): Proporção do conjunto de teste
        stratify (bool): Se True, mantém proporção das classes
        random_state (int): Seed para reproducibilidade
        
    Returns:
        tuple: (X_train, X_test, y_train, y_test)
        
    Raises:
        KeyError: Se coluna alvo não existir
    """
    if target not in df.columns:
        raise KeyError(f"Coluna alvo '{target}' não encontrada no DataFrame")
    
    # Separar features e target
    X = df.drop(columns=[target])
    y = df[target]
    
    # Aplicar estratificação se solicitado
    stratify_param = y if stratify else None
    
    # Realizar split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        stratify=stratify_param,
        random_state=random_state
    )
    
    print(f"Split realizado:")
    print(f"  Treino: {X_train.shape[0]} amostras")
    print(f"  Teste: {X_test.shape[0]} amostras")
    print(f"  Proporção teste: {test_size:.1%}")
    
    if stratify:
        print(f"  Distribuição classes treino: {y_train.value_counts().to_dict()}")
        print(f"  Distribuição classes teste: {y_test.value_counts().to_dict()}")
    
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    """
    Teste básico das funções de preprocessing.
    """
    print("Testando módulo de preprocessing...")
    
    # Tentar carregar dados de exemplo (se existirem)
    try:
        df = load_titanic()
        print("[OK] Carregamento funcionando")
        
        df_clean = clean_titanic(df)
        print("[OK] Limpeza funcionando")
        
        df_disc = discretize_for_id3(df_clean)
        print("[OK] Discretização funcionando")
        
        X_train, X_test, y_train, y_test = split_data(df_clean)
        print("[OK] Split funcionando")
        
        print("\nTodos os testes passaram!")
        
    except FileNotFoundError:
        print("Arquivo de dados não encontrado - testes básicos não executados")
        print("Para testar completamente, coloque train.csv em data/")
