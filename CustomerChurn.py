import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
#print(df.head())
#df.info()
#print(df['Churn'].value_counts())


df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'] = df['TotalCharges'].fillna(0)
df = df.drop('customerID', axis=1)

df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
# Filtrar solo las columnas de tipo texto (object)
columnas_texto = df.select_dtypes(include=['object']).columns

# Imprimir los valores únicos de cada una
#for columna in columnas_texto:
    #print(f"{columna}: {df[columna].unique()}")
df['gender']= df['gender'].map({'Female': 1, 'Male': 0})
df['Partner']= df['Partner'].map({'Yes': 1, 'No': 0})
df['Dependents']= df['Dependents'].map({'Yes': 1, 'No':0})
df['PhoneService']= df['PhoneService'].map({'Yes': 1, 'No': 0})
df['PaperlessBilling']= df['PaperlessBilling'].map({'Yes': 1, 'No': 0})

columnas_multiclase = [
    'MultipleLines', 'InternetService', 'OnlineSecurity', 
    'OnlineBackup', 'DeviceProtection', 'TechSupport', 
    'StreamingTV', 'StreamingMovies', 'Contract', 'PaymentMethod'
]

# get_dummies aplica tu lógica de separar cada categoría en columnas de 1 y 0
df = pd.get_dummies(df, columns=columnas_multiclase, dtype=int)
#print(df.shape)

X=df.drop('Churn', axis=1)
y=df['Churn']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

print(f"Entrenamiento: {X_train.shape[0]} clientes")
print(f"Prueba: {X_test.shape[0]} clientes")

modelo_rf = RandomForestClassifier(n_estimators=100, random_state=42)
modelo_rf.fit(X_train, y_train)

predicciones = modelo_rf.predict(X_test)

matriz = confusion_matrix(y_test, predicciones)

# Crear el gráfico de mapa de calor
plt.figure(figsize=(8, 6))
sns.heatmap(matriz, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Se Queda (0)', 'Se Va (1)'], 
            yticklabels=['Se Queda (0)', 'Se Va (1)'])

plt.title('Matriz de Confusión - Random Forest', fontsize=15)
plt.ylabel('Valor Real', fontsize=12)
plt.xlabel('Predicción del Modelo', fontsize=12)
plt.show()

importancias = pd.Series(modelo_rf.feature_importances_, index=X.columns)

plt.figure(figsize=(10, 6))
importancias.nlargest(10).sort_values().plot(kind='barh', color='teal')
plt.title('Top 10 Variables que Predicen la Fuga de Clientes')
plt.xlabel('Nivel de Importancia')
plt.show()  


probabilidades = modelo_rf.predict_proba(X_test)[:, 1]

# Calcular la curva ROC y el área bajo la curva (AUC)
fpr, tpr, umbrales = roc_curve(y_test, probabilidades)
area_roc = auc(fpr, tpr)

# Graficar
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'Curva ROC (Área = {area_roc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--') # Línea de suerte (50/50)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('Tasa de Falsos Positivos (Falsas Alarmas)', fontsize=12)
plt.ylabel('Tasa de Verdaderos Positivos (Aciertos)', fontsize=12)
plt.title('Curva ROC - Desempeño del Modelo', fontsize=15)
plt.legend(loc="lower right")
plt.show()