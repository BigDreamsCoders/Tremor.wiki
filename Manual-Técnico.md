Estamos utilizando como base un algoritmo de Aprendizaje Supervisado llamado _**Random Forest**_ el cual utiliza métodos combinados de aprendizaje para realizar clasificación y regresión. Por lo cual nuestro trabajo fue implementarlo por medio de Python como back-end y preparar una interfaz de usuario para la utilización del mismo. En esta sección vamos a explicar qué es Random Forest, porqué y cómo lo implementamos en nuestro proyecto, así como una explicación de cómo está conectado nuestro back-end con el front-end. 


## Índice

1. [Bases teóricas ](https://github.com/BigDreamsCoders/Tremor/wiki/Manual-T%C3%A9cnico#1-bases-te%C3%B3ricas)

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;1.1. [Métodos Combinados de Aprendizaje](https://github.com/BigDreamsCoders/Tremor/wiki/Manual-T%C3%A9cnico#11-m%C3%A9todos-combinados-de-aprendizaje)

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;1.1.1. [Boosting](https://github.com/BigDreamsCoders/Tremor/wiki/Manual-T%C3%A9cnico#111-boosting)

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;1.1.2. [Bootstrap Aggregation](https://github.com/BigDreamsCoders/Tremor/wiki/Manual-T%C3%A9cnico#112-bootstrap-aggregation)

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;1.2. [Random Forest](https://github.com/BigDreamsCoders/Tremor/wiki/Manual-T%C3%A9cnico#12-random-forest)

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;1.2.1. [Características y ventajas de Random Forest](https://github.com/BigDreamsCoders/Tremor/wiki/Manual-T%C3%A9cnico#121-caracter%C3%ADsticas-y-ventajas-de-random-forest)

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;1.2.2. [Desventajas de Random Forest](https://github.com/BigDreamsCoders/Tremor/wiki/Manual-T%C3%A9cnico#122-desventajas-de-random-forest)

2. [Implementación de Random Forest Regression en TremorSV](https://github.com/BigDreamsCoders/Tremor/wiki/Manual-T%C3%A9cnico#2-implementaci%C3%B3n-de-random-forest-regression-en-tremorsv)

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;2.1. [Desarrollo de los dos modelos de Random Forest Regression](https://github.com/BigDreamsCoders/Tremor/wiki/Manual-T%C3%A9cnico#21-desarrollo-de-los-dos-modelos-de-random-forest-regression)

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;2.1.1. [Paquetes de Ubuntu necesarios](https://github.com/BigDreamsCoders/Tremor/wiki/Manual-T%C3%A9cnico#211-paquetes-de-ubuntu-necesarios)

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;2.1.2. [Librerías de Python necesarias](https://github.com/BigDreamsCoders/Tremor/wiki/Manual-T%C3%A9cnico#212-librer%C3%ADas-de-python-necesarias)

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;2.1.3. [Lectura de datos proporcionados por el MARN](https://github.com/BigDreamsCoders/Tremor/wiki/Manual-T%C3%A9cnico#213-lectura-de-datos-proporcionados-por-el-marn)

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;2.1.4. [Modelos de Random Forest Regression](https://github.com/BigDreamsCoders/Tremor/wiki/Manual-T%C3%A9cnico#214-modelos-de-random-forest-regression)

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;2.1.4.A. [Modelo de predicción de latitud y longitud](https://github.com/BigDreamsCoders/Tremor/wiki/Manual-T%C3%A9cnico#214a-modelo-de-predicci%C3%B3n-de-latitud-y-longitud)

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;2.1.4.B. [Modelo de predicción de magnitud y profundidad](https://github.com/BigDreamsCoders/Tremor/wiki/Manual-T%C3%A9cnico#214b-modelo-de-predicci%C3%B3n-de-magnitud-y-profundidad)

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;2.2. [Desarrollo del back-end de la página web](https://github.com/BigDreamsCoders/Tremor/wiki/Manual-T%C3%A9cnico#22-desarrollo-del-back-end-de-la-p%C3%A1gina-web)

***

## 1. Bases teóricas

### 1.1. Métodos Combinados de Aprendizaje
Los métodos combinados de aprendizaje, del inglés "[Ensemble Learning](https://en.wikipedia.org/wiki/Ensemble_learning)", son una técnica que combina las predicciones de múltiples algoritmos de Machine Learning para crear predicciones más precisas que cualquier modelo individual. Un modelo compuesto por varios modelos es llamado un modelo combinado.  Existen varios tipos de modelos combinados, pero nos vamos a remitir a los dos más relevantes para nosotros: Boosting y Bootstrap Aggregation, también conocido como Bagging.

### 1.1.1. Boosting

Se refiere a un grupo de algoritmos que utilizan promedios ponderados para hacer que modelos débiles (weak learners) se conviertan en modelos fuertes (stronger learners). Boosting es sobre trabajo en equipo. Cada modelo que se ejecuta, dicta las características en las que el siguiente modelo tiene que enfocarse. 

### 1.1.2. Bootstrap Aggregation

También conocido como _Bagging_, se refiere al muestreo aleatorio con reemplazo. Bootstrap nos permite entender mejor el sesgo y la varianza con el conjunto de datos; Bootstrap involucra muestreo aleatorio de pequeños subconjuntos de datos del conjunto de datos principal. 

Es un procedimiento general que se puede utilizar para reducir la varianza de aquellos algoritmos con gran varianza, típicamente árboles de decisión. El Bagging hace que cada modelo se ejecute de forma independiente y luego agrega los resultados al final sin preferencia a ningún modelo. 

### 1.2. Random Forest

<p align="center">
  <img src="https://github.com/BigDreamsCoders/Tremor/blob/master/static/img/0_f_qQPFpdofWGLQqc.png" alt="Random Forest Structure"/>
</p>

Random Forest es un algoritmo de Aprendizaje Supervisado, en inglés _Supervised Learning Algorithm_, el cual utiliza un método combinado de aprendizaje para clasificación o regresión; En nuestro caso por la naturaleza de nuestra tarea, lo estamos utilizando para regresión. 

Random Forest utiliza la técnica de Bagging, en vez de Boosting. Los árboles en Random Forest corren en paralelo, no hay ninguna interacción entre estos árboles cuando se están formando. Funciona mediante la construcción de una multitud de árboles de decisión en el momento del entrenamiento y la salida el nodo de predicción es el modo de las clases al utilizar clasificación o nuestro caso es una predicción media (regresión) de los árboles individuales. Es un meta estimulador, es decir, combina el resultado de múltiples predicciones al agregar muchos árboles de decisión, con algunas modificaciones útiles:

1. El número de características que se pueden dividir en cada nodo está limitado a un porcentaje del total (que se conoce como hiper parámetro). Esto garantiza que el modelo de conjunto no dependa demasiado de ninguna característica individual y haga un uso justo de todas las características potencialmente predictivas.

2. Cada árbol extrae una muestra aleatoria del conjunto de datos original al generar sus divisiones, agregando un elemento adicional de aleatoriedad que evita el sobreajuste, también conocido en inglés como _overfitting_.

### 1.2.1. Características y ventajas de Random Forest

* Es uno de los algoritmos de aprendizaje más precisos disponibles. Para muchos conjuntos de datos, produce un clasificador altamente preciso.

* Se ejecuta eficientemente en grandes bases de datos.

* Puede manejar miles de variables de entrada sin eliminación de variables.

* Da estimaciones de qué variables son importantes en la clasificación.

* Genera una estimación imparcial interna del error de generalización a medida que avanza la construcción forestal.

* Tiene un método efectivo para estimar datos faltantes y mantiene la precisión cuando falta una gran parte de los datos.

### 1.2.2. Desventajas de Random Forest

* Random Forest tiende a hacer _overfit_ para algunos conjuntos de datos con tareas ruidosas de clasificación / regresión.

* Para los datos que incluyen variables categóricas con diferente número de niveles, Random Forest está sesgado a favor de aquellos atributos con más niveles. Por lo tanto, los puntajes de importancia variable del bosque aleatorio no son confiables para este tipo de datos.

## 2. Implementación de Random Forest Regression en TremorSV

Para el proyecto TremorSV hemos manejado dos flujos de trabajo, uno para preparar dos versiones del algoritmo de Random Forest Regression, y el segundo para integrarlo con el back-end de la [página web](https://tremorsv.herokuapp.com/), la razón por la división de ambos trabajos, es por que el entrenamiento del modelo requiere de más capacidad de procesamiento y memoria que las que nos provee Heroku, si hubiéramos optado por una solución de Plataforma como servicio ([PaaS](https://azure.microsoft.com/es-es/overview/what-is-paas/)) más potente tendríamos la oportunidad de compaginar todo nuestro trabajo en un solo flujo automatizado. Pero por el momento, lo trabajamos de la siguiente manera: Desarrollamos dos versiones de Random Forest Regression en un Google Colab ([Jupyter Notebook](https://github.com/BigDreamsCoders/Tremor/tree/master/notebook)), ambas las guardamos en [archivos . sav](https://github.com/BigDreamsCoders/Tremor/tree/master/static) y es con estos dos modelos que armamos nuestro back-end de la página web. Vamos a detallar ambos flujos de trabajo.

### 2.1. Desarrollo de los dos modelos de Random Forest Regression.

El beneficio más grande que nos trajo hacer todo el desarrollo de los modelos de Random Forest Regression en un flujo de trabajo es que nos permitió hacer una documentación extensa de cada parte del proceso, para revisarlo y ejecutarlo por su cuenta, solamente tiene que descargar el archivo [.ipynb](https://github.com/BigDreamsCoders/Tremor/tree/master/notebook) y subirlo a Google Colab, así como subir el archivo [.csv](https://github.com/BigDreamsCoders/Tremor/tree/master/static) con los datos proporcionados por el Ministerio de Medio Ambiente y Recursos Naturales ([MARN](https://www.marn.gob.sv/)). A continuación para propósitos educativos vamos a hacer un resumen de las partes más importantes de esta documentación que hicimos en el Jupyter Notebook. Vamos a comenzar preparando nuestro entorno de desarrollo, en este caso vamos a utilizar Ubuntu 18.04.3 LTS.
### 2.1.1. Paquetes de Ubuntu necesarios

```bash
!apt install libgeos
!apt install libgeos-dev
!pip install https://github.com/matplotlib/basemap/archive/master.zip
!pip install pyproj==1.9.6
```

### 2.1.2. Librerías de Python necesarias

```python
from mpl_toolkits.basemap import Basemap
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

%matplotlib inline
```
### 2.1.3. Lectura de datos proporcionados por el MARN

Los registros de movimientos telúricos documentados por el Ministerio de Medio Ambiente y Recursos Naturales datan desde Enero 06 del 2002 hasta Julio 10 del 2020, son un total de 4722 registros que se dividen en ocho columnas: Fecha, Hora local, Latitud N(°), Longitud W(°), Localización, Profundidad (km), Magnitud e Intensidad. Vamos a utilizar la librería [Pandas](https://pandas.pydata.org/) para leer todos los datos y trabajar con ellos, debido que vamos a tener que analizarlos y adecuarlos para desarrollar nuestros dos modelos, esto será reemplazando las columnas Fecha y Hora Local por la de Timestamp, la cual será un integer que sacaremos a partir de la combinación de las dos anteriores, esto con el objetivo de poder utilizarlas de manera cuantitativa. De la siguiente manera.

```python
import datetime
import time as tlib
months = [None, "Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov" , "Dic"]
timestamp = []

def twoDigit(field):
  return field if(int(field) > 9 and len(field) > 1) else '0'+str(field)


for date, time in zip(df["Fecha"], df['Hora local']):
    # Date format check
    dateSp = date.split()
    month = months.index(dateSp[0])
    monthStrFormat = twoDigit(str(month))
    day = str(dateSp[1]).replace(',','')
    year = dateSp[2]
    formatDate = year+'-'+monthStrFormat+'-'+day

    # Time format check
    timeSp = time.split(":")
    hour = twoDigit(timeSp[0])
    timeFormat = hour +':'+ timeSp[1] +':'+ timeSp[2]
    ts = datetime.datetime.strptime(formatDate+' '+timeFormat, '%Y-%m-%d %I:%M:%S %p')
    timestamp.append(tlib.mktime(ts.timetuple()))
    
#Agrega las columnas especiales adicionales
timeStamp = pd.Series(timestamp)
df['Timestamp'] = timeStamp.values
df.head()

#Elimina columnas innecesarias para los modelos
final_data = df.drop(['Fecha', 'Hora local'], axis=1)
final_data = final_data[final_data.Timestamp != 'ValueError']


final_data.head()
```

De igual manera, vamos a deshacernos de las columnas Localización e Intensidad, pues no son relevantes para nuestros modelos y posteriormente en la página web vamos a mostrar los epicentros en base a la Latitud y Longitud. 

```python
final_data = final_data.drop(['Localizacion', 'Intensidad'], axis=1)
final_data.head()
```

Tenemos como resultado las columnas: Latitud N(°), Longitud W(°), Profundidad (km), Magnitud y Timestamp. Para probar la integridad de todos los registros, vamos a graficar todos los registros que tenemos con la siguiente porción de código.

```python
#Prepara los datos para el mapa
m = Basemap(projection='mill',llcrnrlat=10, llcrnrlon=-97,urcrnrlon=-83, urcrnrlat=17, resolution='l' )
longitudes = final_data["Longitud W(°)"].tolist()
latitudes = final_data["Latitud N(°)"].tolist()

x,y = m(longitudes,latitudes)

#Crea un mapa digital del pais y le inserta datos
fig = plt.figure(figsize=(12,10))
plt.title("Terremotos en El Salvador")
m.plot(x, y, "o", markersize = 1, color = 'blue')
m.drawcoastlines()
m.fillcontinents(color='white',lake_color='aqua')
m.drawmapboundary()
m.drawcountries()
plt.show()
```
<p align="center">
  <img src="https://github.com/BigDreamsCoders/Tremor/blob/master/static/PlotResult.png" alt="Mapa de El Salvador con registros del MARN"/>
</p>

### 2.1.4. Modelos de Random Forest Regression

Debido a la naturaleza de los modelos de Regresión, solo pueden ser utilizado para predecir ciertas variables dependientes en base a las independientes, es por lo que cuando decidimos hacer dos vistas en la página web, una que muestre un posible epicentro en base a una latitud y longitud, y otra que nos muestre una nube de posibles epicentros en base a una magnitud y una profundidad, tuvimos que desarrollar dos modelos, cada uno que recibiera y diera lo antes indicado. 

### 2.1.4.A Modelo de predicción de latitud y longitud

El objetivo de este es determinar si a través de una fecha, magnitud y profundidad es posible encontrar un patrón o relación con un posible epicentro de un movimiento telúrico. Para eso vamos a indicar al modelo cuáles son nuestras variables dependiente e independientes, y vamos a dividir nuestro conjunto de datos en conjunto de entrenamiento y conjunto de prueba.

```python
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

x = final_data[['Timestamp','Magnitud','Profundidad (km)']]
y = final_data[['Latitud N(°)', 'Longitud W(°)']]


# Sacar las variables dividiendolos datos
x_train, x_test, y_train, y_test = train_test_split(x, y, train_size=0.80, test_size=0.20, random_state=20)
max_depth = 100

print(x_train.shape, x_test.shape, y_train.shape, y_test.shape)
```
Ahora vamos a crear el modelo de Random Forest Regression y ajustarlo a los datos de entrenamiento

```python
#Se crear una regresión usando el algoritmo de random forest regressor
from sklearn.ensemble import RandomForestRegressor

regr_rf = RandomForestRegressor(n_estimators=70, max_depth=max_depth,random_state=1, min_samples_split = 2, min_samples_leaf = 1)

regr_rf.fit(x_train, y_train)
y_ranfo = regr_rf.predict(x_test)

#Prueba del nivel de certeza de nuestro modelo
r2_score(y_test, y_ranfo)
```

Como buena medida vamos a realizar una búsqueda exhaustiva sobre valores de parámetros específicos para determinar el mejor estimador.

```python
from sklearn.model_selection import GridSearchCV

n_estimators = [40, 80, 120, 140, 160]
max_depth = [5, 8, 15, 25, 30]
min_samples_split = [2, 5, 10, 15, 100]
min_samples_leaf = [1, 2, 5, 10] 

hyperF = dict(n_estimators = n_estimators, max_depth = max_depth,  
              min_samples_split = min_samples_split, 
             min_samples_leaf = min_samples_leaf)

gridF = GridSearchCV(regr_rf, hyperF, cv = 3, verbose = 1, 
                      n_jobs = -1)
bestF = gridF.fit(x_train, y_train)
```

Ahora que tenemos el mejor estimador solo nos resta guardar el modelo en un archivo .sav

```python
import joblib

filename = 'LatitudLonguitud.sav'
best_fit = gridF

joblib.dump(best_fit, filename)  
```

### 2.1.4.B Modelo de predicción de magnitud y profundidad

Muy similar al primer modelo pero con un enfoque distinto. El objetivo de este modelo es determinar si a través de una fecha y coordenadas es posible encontrar un comportamiento de dependencia para la profundidad y magnitud de un posible epicentro de un movimiento telúrico.

```python
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

x = final_data[['Timestamp','Latitud N(°)','Longitud W(°)']]
y = final_data[['Magnitud', 'Profundidad (km)']]


# Sacar las variables dividiendolos datos
x_train, x_test, y_train, y_test = train_test_split(x, y, train_size=0.80, test_size=0.20, random_state=0)
max_depth = 30

print(x_train.shape, x_test.shape, y_train.shape, y_test.shape)
```
Ahora vamos a crear el modelo de Random Forest Regression y ajustarlo a los datos de entrenamiento

```python
#Se crear una regresión usando el algoritmo de random forest regressor
from sklearn.ensemble import RandomForestRegressor

regr_rf = RandomForestRegressor(random_state=8, max_depth=max_depth)
regr_rf.fit(x_train, y_train
```

Como buena medida vamos a realizar una búsqueda exhaustiva sobre valores de parámetros específicos para determinar el mejor estimador.

```python
from sklearn.model_selection import GridSearchCV

parameters = {'n_estimators':[10, 20, 50, 70, 120]}

grid_obj = GridSearchCV(regr_rf, parameters)
grid_fit = grid_obj.fit(x_train, y_train)
best_fit = grid_fit.best_estimator_
y_ranfo = best_fit.predict(x_test)

#Prueba del nivel de certeza de nuestro modelo
r2_score(y_test, y_ranfo, multioutput='variance_weighted')
```

Ahora que tenemos el mejor estimador solo nos resta guardar el modelo en un archivo .sav

```python
import joblib
from sklearn.metrics import r2_score

def best_model(M1, M2, M3):
  score_1 = r2_score(y_test, y_ranfo, multioutput='variance_weighted')
  score_2 = r2_score(y_test, y_multirf, multioutput='variance_weighted')
  score_3 = r2_score(y_test, y_pred, multioutput='variance_weighted')
  if (score_1 >= score_2) and (score_1 >= score_3): 
      return M1
  
  elif (score_2 >= score_1) and (score_2 >= score_3): 
      return M2
  else: 
      return M3

filename = 'MagnitudProfundidad.sav'
best_fit = best_model(regr_rf, regr_multirf, k_neighbor)

joblib.dump(best_fit, filename)  
```

### 2.2. Desarrollo del back-end de la página web.

Habiendo generado el modelo, la ejecución en el back-end es bastante sencillo, y lo es aún más por utilizar python con su framework web Flask, debido a que las librerías para ejecutar el modelo son las mismas utilizadas en el notebook:

Internamente se utiliza la librería ```sklearn```. Para la carga del archivo se utiliza:

```python
import joblib

app.modelLatitudLongitud = joblib.load('static/LatitudLonguitud.sav')
app.modelMagnitudProfundidad = joblib.load('static/MagnitudProfundidad.sav')

```

Se tienen 2 rutas en el servidor, cada una predice con un modelo diferente.

```python
@app.route('/magnitud')
def magdepth():
    args = request.args
    timestamp = args.get("timestamp")
    mag = int(args.get("magnitude"))
    depth = int(args.get("depth"))
#los puntos que se utilizan para realizar la predicción son obtenidos un archivo csv
    with open('static/Sismos-el-salvador.csv') as csv_file:
        data = csv.reader(csv_file, )
        first_line = True
        points = []
        for row in data:
            if not first_line:
                points.append(
                    [
                        timestamp,
                        float(row[2]),
                        float(row[3])
                    ]
                )
            else:
                first_line = False
    response = []
    magdepth = app.modelMagnitudProfundidad.predict(
        points
    )
    for i, magdepth in enumerate(magdepth):
        if math.floor(magdepth[0]) == mag and (
                math.floor(magdepth[1]) <= depth + 5 and math.floor(magdepth[1] >= depth - 5)):
            response.append({
                "lat": points[i][1],
                "lng": points[i][2],
                "mag": magdepth[0],
                "depth": magdepth[1]
            })
    return jsonify(response)

@app.route('/latitud')
def latlng():
    args = request.args
    d = app.modelLatitudLongitud.predict(
        [[args.get("timestamp"), args.get("magnitude"), args.get("depth")]]
    )
    return jsonify([d[0][0], d[0][1]])

```
En el front end el proceso de los datos obtenidos se realiza con javascript. Estos datos son pasados a una instancia de [leaflet](https://leafletjs.com/) donde se coloca un marcador en el mapa por punto recibido. Se determina que endpoint llamar según el valor de un checkbox en la página:

```javascript
const fetchPointData = async (timestamp, magnitude, depth) => {
    const query = `timestamp=${timestamp}&magnitude=${magnitude}&depth=${depth}`
    const response = await fetch(`${checked ? "latitud" : "magnitud"}?${query}`)
    return await response.json()
}
...

if (checked) {
            const [lat, lng] = await fetchPointData(date, magnitude, depth)
            const marker = L.marker([Number(lat), Number(lng)]).addTo(mymap)
            markers.push(marker)
            loader.style.visibility = "hidden"
        } else {
            const array = await fetchPointData(date, magnitude, depth)
            array.forEach(({depth, lat, lng, mag}) => {
                const marker = L.marker([Number(lat), Number(lng)]).addTo(mymap)
                const strDepth = `${depth}`.slice(0, 5)
                const strMag = `${mag}`.slice(0, 3)
                marker.bindPopup(`<b>Magnitud: </b>${strMag}<br><b>Profundidad: </b>${strDepth} km`)
                markers.push(marker)
            })
        }
```