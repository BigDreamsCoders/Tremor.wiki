Estamos utilizando como base un algoritmo de Aprendizaje Supervisado llamado _**Random Forest**_ el cual utiliza métodos combinados de aprendizaje para realizar clasificación y regresión. Por lo cual nuestro trabajo fue implementarlo por medio de Python como back-end y preparar una interfaz de usuario para la utilización del mismo. En esta sección vamos a explicar qué es Random Forest, porqué y cómo lo implementamos en nuestro proyecto, así como una explicación de cómo está conectado nuestro back-end con el front-end. 

## Índice

[1. Bases teóricas ](https://github.com/BigDreamsCoders/Tremor/wiki/Manual-T%C3%A9cnico#1-bases-te%C3%B3ricas)

***

### 1. Bases teóricas

***

### 1.1 Métodos Combinados de Aprendizaje
Los métodos combinados de aprendizaje, del inglés "[Ensemble Learning](https://en.wikipedia.org/wiki/Ensemble_learning)", son una técnica que combina las predicciones de múltiples algoritmos de Machine Learning para crear predicciones más precisas que cualquier modelo individual. Un modelo compuesto por varios modelos es llamado un modelo combinado.  Existen varios tipos de modelos combinados, pero nos vamos a remitir a los dos más relevantes para nosotros: Boosting y Bootstrap Aggregation, también conocido como Bagging.

### 1.2 Boosting

Se refiere a un grupo de algoritmos que utilizan promedios ponderados para hacer que modelos débiles (weak learners) se conviertan en modelos fuertes (stronger learners). Boosting es sobre trabajo en equipo. Cada modelo que se ejecuta, dicta las características en las que el siguiente modelo tiene que enfocarse. 

### 1.3 Bootstrap Aggregation

También conocido como Bagging, se refiere al muestreo aleatorio con reemplazo. Bootstrap nos permite entender mejor el sesgo y la varianza con el conjunto de datos; Bootstrap involucra muestreo aleatorio de pequeños subconjuntos de datos del conjunto de datos principal. 

Es un procedimiento general que se puede utilizar para reducir la varianza de aquellos algoritmos con gran varianza, típicamente árboles de decisión. El Bagging hace que cada modelo se ejecute de forma independiente y luego agrega los resultados al final sin preferencia a ningún modelo. 