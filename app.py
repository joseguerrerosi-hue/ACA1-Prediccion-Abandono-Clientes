import streamlit as st
import pandas as pd
import joblib
import tensorflow as tf
from pathlib import Path

# ==========================================
# CONFIGURACIÓN
# ==========================================

st.set_page_config(
    page_title="Predicción de abandono de clientes",
    page_icon="📊",
    layout="wide"
)

BASE = Path(__file__).resolve().parent

# ==========================================
# CARGAR MODELOS
# ==========================================

@st.cache_resource
def cargar_modelos():

    logistico = joblib.load(
        BASE / "modelos/modelo_logistico.pkl"
    )

    random_forest = joblib.load(
        BASE / "modelos/modelo_random_forest.pkl"
    )

    preprocesador = joblib.load(
        BASE / "modelos/preprocesador_mlp.pkl"
    )

    mlp = tf.keras.models.load_model(
        BASE / "modelos/modelo_mlp.keras"
    )

    return logistico, random_forest, preprocesador, mlp


modelo_logistico, modelo_rf, preprocesador, modelo_mlp = cargar_modelos()

# ==========================================
# ENCABEZADO
# ==========================================

st.title("Sistema inteligente de predicción de abandono de clientes")

st.write(
    "Proyecto académico de Machine Learning y redes neuronales."
)

st.info(
    "Esta aplicación permite estimar el riesgo de abandono "
    "de clientes utilizando tres modelos predictivos."
)

# ==========================================
# MENÚ
# ==========================================

pagina = st.sidebar.radio(
    "Navegación",
    [
        "Inicio",
        "Simulador",
        "Comparación de modelos"
    ]
)

# ==========================================
# INICIO
# ==========================================

if pagina == "Inicio":

    st.header("Descripción del proyecto")

    st.write(
        "El objetivo es predecir el abandono de clientes "
        "mediante técnicas de aprendizaje automático."
    )

    st.subheader("Modelos implementados")

    st.write("1. Regresión logística")
    st.write("2. Random Forest")
    st.write("3. Red neuronal MLP")

# ==========================================
# SIMULADOR
# ==========================================

elif pagina == "Simulador":

    st.header("Simulador de abandono de clientes")

    st.write(
        "Ingrese las características del cliente "
        "para estimar su probabilidad de abandono."
    )

    genero = st.selectbox(
        "Género",
        ["Male", "Female"]
    )

    senior = st.selectbox(
        "Adulto mayor",
        [0, 1]
    )

    pareja = st.selectbox(
        "Tiene pareja",
        ["Yes", "No"]
    )

    dependientes = st.selectbox(
        "Tiene dependientes",
        ["Yes", "No"]
    )

    antiguedad = st.slider(
        "Antigüedad en meses",
        0, 72, 12
    )

    telefono = st.selectbox(
        "Servicio telefónico",
        ["Yes", "No"]
    )

    multiples = st.selectbox(
        "Múltiples líneas",
        ["Yes", "No", "No phone service"]
    )

    internet = st.selectbox(
        "Servicio de internet",
        ["DSL", "Fiber optic", "No"]
    )

    seguridad = st.selectbox(
        "Seguridad en línea",
        ["Yes", "No", "No internet service"]
    )

    respaldo = st.selectbox(
        "Respaldo en línea",
        ["Yes", "No", "No internet service"]
    )

    proteccion = st.selectbox(
        "Protección de dispositivos",
        ["Yes", "No", "No internet service"]
    )

    soporte = st.selectbox(
        "Soporte técnico",
        ["Yes", "No", "No internet service"]
    )

    tv = st.selectbox(
        "Streaming TV",
        ["Yes", "No", "No internet service"]
    )

    peliculas = st.selectbox(
        "Streaming de películas",
        ["Yes", "No", "No internet service"]
    )

    contrato = st.selectbox(
        "Tipo de contrato",
        ["Month-to-month", "One year", "Two year"]
    )

    factura = st.selectbox(
        "Facturación electrónica",
        ["Yes", "No"]
    )

    pago = st.selectbox(
        "Método de pago",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    mensualidad = st.number_input(
        "Cargo mensual",
        min_value=0.0,
        value=70.0
    )

    total = st.number_input(
        "Total facturado",
        min_value=0.0,
        value=840.0
    )

    # ======================================
    # CREAR REGISTRO
    # ======================================

    cliente = pd.DataFrame([{
        "gender": genero,
        "SeniorCitizen": senior,
        "Partner": pareja,
        "Dependents": dependientes,
        "tenure": antiguedad,
        "PhoneService": telefono,
        "MultipleLines": multiples,
        "InternetService": internet,
        "OnlineSecurity": seguridad,
        "OnlineBackup": respaldo,
        "DeviceProtection": proteccion,
        "TechSupport": soporte,
        "StreamingTV": tv,
        "StreamingMovies": peliculas,
        "Contract": contrato,
        "PaperlessBilling": factura,
        "PaymentMethod": pago,
        "MonthlyCharges": mensualidad,
        "TotalCharges": total
    }])

    # ======================================
    # PREDICCIONES
    # ======================================

    if st.button("Realizar predicción"):

        prob_log = modelo_logistico.predict_proba(
            cliente
        )[0][1]

        prob_rf = modelo_rf.predict_proba(
            cliente
        )[0][1]

        cliente_mlp = preprocesador.transform(
            cliente
        )

        if hasattr(cliente_mlp, "toarray"):
            cliente_mlp = cliente_mlp.toarray()

        prob_mlp = modelo_mlp.predict(
            cliente_mlp,
            verbose=0
        )[0][0]

        st.subheader("Resultados")

        resultados_pred = pd.DataFrame({
            "Modelo": [
                "Regresión logística",
                "Random Forest",
                "Red neuronal MLP"
            ],
            "Probabilidad de abandono": [
                prob_log,
                prob_rf,
                prob_mlp
            ]
        })

        st.dataframe(resultados_pred)

        st.bar_chart(
            resultados_pred.set_index("Modelo")
        )

        if prob_log >= 0.5:

            st.error(
                "El cliente presenta una predicción "
                "de abandono según regresión logística."
            )

        else:

            st.success(
                "El cliente presenta una predicción "
                "de permanencia según regresión logística."
            )

# ==========================================
# COMPARACIÓN
# ==========================================

elif pagina == "Comparación de modelos":

    st.header("Comparación de modelos")

    resultados = pd.read_csv(
        BASE / "modelos/resultados_comparativos.csv"
    )

    st.dataframe(resultados)

    st.bar_chart(
        resultados.set_index("Modelo")
    )

    st.success(
        "La regresión logística obtuvo el mejor "
        "desempeño en las métricas evaluadas."
    )