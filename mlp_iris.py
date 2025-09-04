import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

# Carregar os dados do Excel
file_path = 'iris_data.xlsx'
df = pd.read_excel(file_path)

# Supondo que a última coluna seja a classe
y = df.iloc[:, -1]
X = df.iloc[:, :-1]

# Codificar as classes
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Dividir em treino e teste
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

# Criar e treinar o MLP
mlp = MLPClassifier(hidden_layer_sizes=(10,), max_iter=1000, random_state=42)
mlp.fit(X_train, y_train)

# Avaliar
y_pred = mlp.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f'Acurácia: {acc*100:.2f}%')
