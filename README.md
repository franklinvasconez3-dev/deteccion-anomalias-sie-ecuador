# deteccion-anomalias-sie-ecuador
Modelo GAE para detección de anomalías en contratación pública - TFM
# Detección de Patrones Atípicos en la Contratación Pública Ecuatoriana (SIE)

Este repositorio contiene el código fuente y el Desarrollo Práctico (Tipo 1) correspondiente al Trabajo de Fin de Máster (TFM): **"Detección de patrones de comportamiento atípico en la contratación pública ecuatoriana en subasta inversa electrónica"**, desarrollado para la Universidad Internacional de La Rioja (UNIR).

## Descripción del Proyecto
El objetivo principal de este sistema es automatizar la detección de comportamientos anómalos (como redes de clientelismo, proveedores de fachada y colusión) en los procedimientos de Subasta Inversa Electrónica (SIE) del Servicio Nacional de Contratación Pública (SERCOP) del Ecuador, analizando el periodo 2015-2025.

Para superar las limitaciones del análisis estadístico tabular tradicional, el modelo transforma los registros de adquisiciones estandarizados (Open Contracting Data Standard - OCDS) en una topología de red compleja y aplica técnicas de aprendizaje profundo geométrico.

## Metodología y Arquitectura
El pipeline de procesamiento ejecutado en `Limpieza.py` consta de tres fases fundamentales:

1. **Modelado de Redes Complejas (NetworkX):** Construcción de un grafo dirigido múltiple (`MultiDiGraph`) donde los nodos representan Autoridades Contratantes y Proveedores, y las aristas representan contratos adjudicados.
2. **Aprendizaje de Representaciones (PyTorch Geometric):** Implementación de un Autoencoder de Grafos (GAE) con capas convolucionales (GCN) para comprimir las características topológicas (grados de entrada/salida) y económicas (monto total) en un espacio latente de 16 dimensiones.
3. **Detección de Anomalías (Scikit-Learn):** Aplicación de un algoritmo de aprendizaje no supervisado (*Isolation Forest*) sobre los *embeddings* generados para identificar nodos y clústeres que se desvían de la varianza estándar del mercado (contaminación estimada del 2%).

## Estructura del Repositorio
* `Limpieza.py`: Script principal en Python que ejecuta la ingesta de datos, la construcción de la matriz de adyacencia, el entrenamiento de la GNN y la extracción topológica mediante PCA.
* `anomalias_contratacion_publica.png`: Visualización gráfica de los resultados obtenidos tras reducir la dimensionalidad del espacio latente.
* `README.md`: Documentación técnica del proyecto.

> **Nota sobre los Datos (Datasets):** 
> Por buenas prácticas de control de versiones y restricciones de almacenamiento, los archivos CSV originales que conforman la base de datos transaccional de la década 2015-2025 no se incluyen en este repositorio. El script está diseñado para procesar dinámicamente los archivos OCDS descargados desde las fuentes oficiales de datos abiertos del estado.

## Requisitos de Ejecución
Para replicar el entorno de ejecución, se requieren las siguientes librerías de Python:
* `pandas`
* `networkx`
* `torch`
* `torch_geometric`
* `scikit-learn`
* `matplotlib`
* `numpy`
