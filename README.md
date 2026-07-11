# 📊 Telco Customer Churn Prediction - Machine Learning

Este proyecto desarrolla un modelo predictivo de Machine Learning para identificar qué clientes de una empresa de telecomunicaciones tienen mayor riesgo de cancelar su servicio (Customer Churn). El objetivo es proporcionar información accionable para estrategias de retención.

## 🚀 Descripción del Proyecto
Se analizó un dataset de clientes evaluando variables demográficas, tipos de contrato y servicios contratados. Se aplicó limpieza de datos, ingeniería de características (One-Hot Encoding) y se entrenó un algoritmo de **Random Forest Classifier** para predecir la fuga de clientes.

## 🛠️ Tecnologías Utilizadas
- **Python** (Pandas, NumPy)
- **Scikit-Learn** (Random Forest, Train/Test Split, Métricas de evaluación)
- **Matplotlib & Seaborn** (Visualización de datos, Curva ROC, Matriz de Confusión)

## 📈 Resultados del Modelo
El modelo logró un rendimiento muy sólido, superando las métricas base por el desbalance de clases:
- **Precisión (Precision para Churn):** 0.78 
- **Sensibilidad (Recall para Churn):** 0.79
- **Área bajo la curva (ROC AUC):** 0.84 (Demuestra una alta capacidad de distinción entre clientes leales y en riesgo).

## 💡 Conclusiones de Negocio (Feature Importance)
Al extraer la importancia de las variables del modelo, se descubrió que los servicios adicionales (como soporte técnico o streaming) tienen un impacto menor en la decisión del cliente. Los tres factores más críticos para la fuga son:
1. **Tenure (Antigüedad):** Los clientes nuevos tienen un riesgo de abandono drásticamente mayor.
2. **Monthly Charges (Cargos Mensuales):** La sensibilidad al precio mensual es un detonante principal.
3. **Total Charges (Cargos Totales acumulados).**

*Recomendación estratégica:* La empresa debería enfocar su presupuesto de retención en ofrecer descuentos o beneficios durante los primeros meses de contrato para generar lealtad y superar la barrera crítica de la antigüedad.

## ⚙️ Cómo ejecutar este proyecto
1. Clona este repositorio.
2. Asegúrate de tener instaladas las dependencias: `pip install pandas scikit-learn matplotlib seaborn`
3. Ejecuta el archivo Jupyter Notebook (`Customer_Churn_RF.ipynb`) para ver el análisis paso a paso y la generación de gráficos.