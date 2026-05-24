# Importo la s librerias necesarias
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles

import pickle
import numpy as np

# Cargamos nuestros modelos
with open("models/model.pickle", "rb") as f:
    model = pickle.load(f)

# Cargamos el archivo para estandarizar
with open("models/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# Creamos la API

app = FastAPI()

#Crear enllace a la carpeta de archivos estáticos
app.mount("/static", StaticFiles(directory="static"), name="static")

# Creamos el template que se va ejecutar cuando levantemos el servicio y entremos al backend
templates = Jinja2Templates(directory="templates")


# Crear el endpoints para el consumo de la API
# Formulario enlace
@app.get("/", response_class=HTMLResponse)
def formulario(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html", 
        context={"request": request, "resultado": None, "mensaje": None}
    )


# Implementamos una funcion para la prediccion
@app.post("/predict", response_class=HTMLResponse)
# Creo la función para obtener los parametros del formulario
def predecir(
    request: Request,
    atributo1: float = Form(...),
    atributo2: float = Form(...),
    atributo3: float = Form(...),
    atributo4: float = Form(...),
):
    # convertimos los datos a un arreglo unidimensional
    datos = np.array([[atributo1, atributo2, atributo3, atributo4]])
    # Escalamos los nuevos datos
    datos_estandarizados = scaler.transform(datos)
    # Realizamos la predicción del modelo de aprendizaje
    prediccion = model.predict(datos_estandarizados)
    # Mostramos el resultado de la predicción
    resultado = int(prediccion[0])
    # Mostramos el mensaje indicados
    mensaje = ""
    # Hago condicción para verificar el resultado de la predicción
    if resultado == 0:
        mensaje = "La predicción con los datos ingresado corresponde a la flor Setosa"
    elif resultado == 1:
        mensaje = (
            "La predicción con los datos ingresados corresponde a la flor Versicolor"
        )
    else:
        mensaje = (
            "La predicción con los datos ingresados corresponde a la flor Virginica"
        )
    return templates.TemplateResponse(
        request=request,
        name="index.html", 
        context={"request": request, "resultado": resultado, "mensaje": mensaje}
    )
