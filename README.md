# Proyecto: Loan Approval (parcial final)

Trabajo de 7mo semestre para predecir si una solicitud de prestamo sera aprobada (`loan_status`) usando el dataset `Loan_approval_data_2025.csv`.

## Estructura de carpetas
- `data/Loan_approval_data_2025.csv`: dataset.
- `notebooks/proyecto_credit_scoring.ipynb`: notebook con EDA, preparacion, modelado, evaluacion y resumen ejecutivo.
- `src/train.py`: entrenamiento y guardado del mejor modelo (`models/best_model.pkl`).
- `src/app.py`: app Streamlit para probar el modelo.
- `models/best_model.pkl`: modelo ya entrenado.
- `docs/CasoEstudio_N07.docx` y `docs/rubrica_proyecto_final.docx`: enunciado y rubrica.
- `requirements.txt` y este `README` en la raiz.

## Resumen rapido del enfoque
- Negocio: estimar aprobacion de prestamo para priorizar riesgo. Metrica principal: AUC-ROC; metricas de apoyo: F1/recall/precision.
- Variables: demograficas, laborales, financieras (income, credit_score, ratios), producto y proposito del prestamo.
- Data prep: se elimina `customer_id`, imputacion (mediana numericas, moda categoricas), escalado robusto para numericas, OneHot para categoricas, `class_weight=balanced` en modelos.
- Modelos probados: Regresion Logistica, Random Forest, Gradient Boosting con GridSearch liviano (cv=3).
- Resultado obtenido en la ultima corrida: mejor modelo Gradient Boosting con AUC~0.984, Accuracy~0.926, F1~0.934 (balance de clases ~55/45).
- Justificacion del modelo final: LogReg sirve de baseline interpretable; RF captura interacciones y es robusto; Gradient Boosting dio el mejor AUC y mejor F1/recall, por eso se eligio como modelo final.

## Checklist de la rubrica (que se entrega)
- Business Understanding: problema, objetivo y metricas definidos (README y 1a celda del notebook).
- EDA: descripcion de datos, nulls (no hay), balance de clases y visualizaciones basicas.
- Preparacion: transformacion estructurada (drop `customer_id`, imputacion, escalado, one-hot, class_weight, split estratificado).
- Modelado: 3 algoritmos comparados con GridSearch por AUC.
- Evaluacion: AUC, F1, precision, recall, accuracy + ROC y matriz de confusion.
- Comunicacion: resumen ejecutivo en el notebook y README; app web con el modelo corriendo.
- Organizacion: notebook limpio, scripts (`train.py`, `app.py`), `requirements.txt`, `best_model.pkl`.

## Como correr
1) Instala dependencias:
```bash
pip install -r requirements.txt
```
2) Entrena y guarda el modelo (usa el nuevo CSV):
```bash
python train.py
```
Se imprime el ranking de modelos y se genera `best_model.pkl`.

3) Probar la app:
```bash
streamlit run app.py
```
Ingresa los campos y obten la probabilidad de aprobacion.

## Notas para la entrega
- El notebook muestra las graficas del EDA, distribucion de la clase y las metricas comparadas.
- Ajusta los grids en `train.py` si necesitas mas performance o menos tiempo de computo.
- Si cambias el dataset, vuelve a correr `train.py` antes de lanzar la app.
