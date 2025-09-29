"""
Script de teste simples para verificar a biblioteca.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from decision_tree.id3 import ID3
from decision_tree.c45 import C45  
from decision_tree.cart import CART
from decision_tree.utils.preprocessing import load_titanic, clean_titanic, discretize_for_id3, split_data

def test_basic_functionality():
    """
    Teste básico da funcionalidade da biblioteca.
    """
    print("Testando biblioteca de árvores de decisão...")
    
    # Carregar dados pequenos para teste rápido
    try:
        df = load_titanic("../data/train.csv")
        df_clean = clean_titanic(df)
        
        # Pegar apenas uma amostra pequena para teste rápido
        df_sample = df_clean.sample(100, random_state=42)
        
        feature_cols = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
        X = df_sample[feature_cols]
        y = df_sample['Survived']
        
        print(f"[OK] Dados carregados: {len(X)} amostras")
        
        # Teste ID3
        print("\\nTestando ID3...")
        X_id3 = discretize_for_id3(X.copy())
        df_id3 = X_id3.copy()
        df_id3['Survived'] = y
        X_train, X_test, y_train, y_test = split_data(df_id3, test_size=0.3, random_state=42)
        
        id3 = ID3(max_depth=5, min_samples_split=2)
        id3.fit(X_train, y_train)
        pred_id3 = id3.predict(X_test)
        print(f"[OK] ID3 executado: {len(pred_id3)} predições")
        
        # Teste C4.5
        print("\\n🌲 Testando C4.5...")
        df_c45 = X.copy()
        df_c45['Survived'] = y
        X_train, X_test, y_train, y_test = split_data(df_c45, test_size=0.3, random_state=42)
        
        c45 = C45(max_depth=5, min_samples_split=2, pruning=False)  # Sem poda para teste rápido
        c45.fit(X_train, y_train)
        pred_c45 = c45.predict(X_test)
        print(f"[OK] C4.5 executado: {len(pred_c45)} predições")
        
        # Teste CART
        print("\\n🎋 Testando CART...")
        cart = CART(max_depth=5, min_samples_split=2, ccp_alpha=0.0)  # Sem poda para teste rápido
        cart.fit(X_train, y_train)
        pred_cart = cart.predict(X_test)
        print(f"[OK] CART executado: {len(pred_cart)} predições")
        
        print("\\nTodos os algoritmos funcionando corretamente!")
        print("Biblioteca pronta para uso!")
        
        return True
        
    except Exception as e:
        print(f"[ERRO] Erro no teste: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_basic_functionality()
    sys.exit(0 if success else 1)