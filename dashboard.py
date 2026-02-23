import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
import joblib
import os

st.set_page_config(page_title="Dashboard Integral de Rendimiento Cañero", layout="wide")

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "planatilla_FINAL_Complete.csv")

@st.cache_data
def load_and_clean_data():
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()
    
    # Identify key yield and factor columns
    yield_metrics = ["TM/Ha", "Kg azúcar/Tn caña"]
    potential_factors = [
        "Edad", "Int. Infest.", "Sacarosa", "Fibra en caña", "Pol en caña",
        "Horas Perdidas Totales", "Horas Quema", "Horas perdidas en fábrica"
    ]
    
    # Safe subset selection
    available_cols = [c for c in yield_metrics + potential_factors if c in df.columns]
    
    # Clean zeros
    df_clean = df.copy()
    df_clean[available_cols] = df_clean[available_cols].replace({0: np.nan, 0.0: np.nan})
    
    # Financial data
    financial_cols = ["Producción Real sacos 50kg", "Venta Azúcar", "Ingresos Totales", "Utilidad Operativa", "Ton"]
    avail_fin = [c for c in financial_cols if c in df.columns]
    df_clean[avail_fin] = df_clean[avail_fin].replace({0: np.nan, 0.0: np.nan})
    
    return df_clean, potential_factors

df, factors = load_and_clean_data()

st.title("🌾 Dashboard de Rendimiento de Caña y Análisis de Escenarios (What-If)")

st.markdown("""
Bienvenido al reporte interactivo para la junta directiva. Este dashboard permite explorar los datos 
históricos y ejecutar **Escenarios "What-If"** para predecir cómo las condiciones de campo y fábrica podrían impactar el rendimiento final.
""")

with st.expander(" ¿Cómo funciona el Modelo de Inteligencia Artificial (Random Forest)?"):
    st.markdown("""
    Este dashboard utiliza un algoritmo de aprendizaje automático llamado **Bosque Aleatorio (Random Forest Regressor)**. 
    
    *   **¿Qué es?** Imagina a cientos de expertos (árboles de decisión) analizando los datos históricos de producción al mismo tiempo. Cada experto hace una predicción de la cosecha o extracción basándose en variables únicas. El "Bosque" compila y promedia la opinión de todos estos expertos para dar la respuesta final.
    *   **¿Por qué lo usamos?** A diferencia de las regresiones lineales simples, el Random Forest puede entender relaciones complejas y *no lineales*. Por ejemplo, sabe que aumentar la fibra afecta la extracción de forma diferente si la sacarosa está baja en comparación a si está alta.
    *   **Variables que aprende:** El modelo ha sido entrenado con todo el historial de su ingenio azucarero y aprendió los "pesos" o importancia que tiene cada métrica, tales como las mermas orgánicas por **Horas Perdidas**, o los topes físicos dictados por la **Fibra en caña**.
    
    Al mover los controles de la siguiente pestaña, usted esencialmente le está preguntando a esta inteligencia artificial entrenada: *"Con base en estos ingredientes teóricos, ¿cuánto producto físico lograremos procesar?"*
    """)

# --- Layout ---
tab1, tab2 = st.tabs(["Creador de Escenarios What-If", "Rendimiento Histórico"])

with tab1:
    st.header("Modelo Predictivo de Rendimiento")
    st.write("Ajuste los controles para simular diferentes condiciones. El modelo de Machine Learning predecirá el **Rendimiento Industrial (Kg Azúcar/Ton Caña)** y el **Rendimiento Agrícola (TM/Ha)**.")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Simular Condiciones")
        # Define realistic slider bounds from historical min/max
        def get_bounds(col_name):
            if col_name in df.columns:
                return float(df[col_name].min(skipna=True)), float(df[col_name].max(skipna=True)), float(df[col_name].median(skipna=True))
            return 0.0, 100.0, 50.0

        pol_min, pol_max, pol_med = get_bounds("Pol en caña")
        fibra_min, fibra_max, fibra_med = get_bounds("Fibra en caña")
        infest_min, infest_max, infest_med = get_bounds("Int. Infest.")
        edad_min, edad_max, edad_med = get_bounds("Edad")
        horas_min, horas_max, horas_med = get_bounds("Horas perdidas en fábrica")

        pol_val = st.slider("Pol en caña (% Masa de Sacarosa)", min_value=11.0, max_value=16.0, value=pol_med, step=0.1)
        fibra_val = st.slider("Fibra en caña (% Fibra)", min_value=9.0, max_value=15.0, value=fibra_med, step=0.1)
        infest_val = st.slider("Int. Infest. (% Infestación)", min_value=0.0, max_value=12.0, value=infest_med, step=0.5)
        edad_val = st.slider("Edad (Meses de la caña)", min_value=15.0, max_value=25.0, value=edad_med, step=0.5)
        horas_val = st.slider("Horas perdidas en fábrica (Downtime)", min_value=0.0, max_value=max(300.0, horas_max*1.2), value=horas_med, step=10.0)

    with col2:
        st.subheader("Predicciones del Modelo")
        
        # Train or Load Models
        features = ["Pol en caña", "Fibra en caña", "Int. Infest.", "Edad", "Horas perdidas en fábrica"]
        avail_features = [f for f in features if f in df.columns]
        
        if len(avail_features) == len(features):
            import joblib
            imputer_path = "imputer.pkl"
            ind_model_path = "rf_ind_model.pkl"
            agr_model_path = "rf_agr_model.pkl"

            if os.path.exists(ind_model_path) and os.path.exists(agr_model_path) and os.path.exists(imputer_path):
                imputer = joblib.load(imputer_path)
                rf_ind = joblib.load(ind_model_path)
                rf_agr = joblib.load(agr_model_path)
            else:
                with st.spinner("Entrenando y guardando modelos por primera vez..."):
                    imputer = SimpleImputer(strategy="median")
                    
                    # 1. Train Industrial Yield Model
                    df_ind = df.dropna(subset=["Kg azúcar/Tn caña"])
                    imputer.fit(df[features]) # Fit imputer on all data for consistency
                    X_ind = imputer.transform(df_ind[features])
                    y_ind = df_ind["Kg azúcar/Tn caña"]
                    rf_ind = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
                    rf_ind.fit(X_ind, y_ind)
                    
                    # 2. Train Agricultural Yield Model
                    df_agr = df.dropna(subset=["TM/Ha"])
                    X_agr = imputer.transform(df_agr[features])
                    y_agr = df_agr["TM/Ha"]
                    rf_agr = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
                    rf_agr.fit(X_agr, y_agr)

                    # Save weights for future runs
                    joblib.dump(imputer, imputer_path)
                    joblib.dump(rf_ind, ind_model_path)
                    joblib.dump(rf_agr, agr_model_path)
            
            # Predict
            input_data = np.array([[pol_val, fibra_val, infest_val, edad_val, horas_val]])
            pred_ind = rf_ind.predict(input_data)[0]
            pred_agr = rf_agr.predict(input_data)[0]
            
            # Calculate historical averages for comparison
            avg_ind = df["Kg azúcar/Tn caña"].mean()
            avg_agr = df["TM/Ha"].mean()
            
            m1, m2 = st.columns(2)
            m1.metric("Rendimiento Industrial Proyectado", f"{pred_ind:.2f} Kg/Ton", delta=f"{pred_ind - avg_ind:.2f} vs Promedio")
            m2.metric("Rendimiento Agrícola Proyectado", f"{pred_agr:.2f} TM/Ha", delta=f"{pred_agr - avg_agr:.2f} vs Promedio")
            
            st.info("""
            **Interpretación de Resultados:** 
            - Note cómo al multiplicar la `Fibra` baja drásticamente el Rendimiento Industrial.
            - Incrementar las `Horas perdidas en fábrica` reduce fuertemente la eficiencia de extracción por la pérdida y degradación orgánica de la caña.
            - Aumentar el valor de infestación (`Int. Infest.`) tiene un severo efecto directo impactando el tonelaje producido en campo (`TM/Ha`).
            """)
        else:
            st.warning("Faltan variables críticas para modelar las proyecciones en el archivo de datos.")


with tab2:
    st.header("Análisis de Rendimiento Histórico")
    st.write("Datos históricos descontando los meses de reparaciones técnicas / fábrica cerrada (cuando la extracción registrada es 0, impidiendo falsear gráficas).")
    
    if "YearMonth" in df.columns:
        # Create a date copy and DROP records that are missing yield (maintenance periods) so line breaks naturally
        df_time = df.copy()
        df_time["Date"] = pd.to_datetime(df_time["YearMonth"], errors='coerce')
        
        # Only plot where BOTH data points have values to avoid 0 drops
        df_plot = df_time.dropna(subset=["TM/Ha", "Kg azúcar/Tn caña", "Date"]).copy()
        df_plot = df_plot.sort_values("Date")
        
        st.subheader("Línea de Vida: Rendimiento Industrial y Agrícola")
        fig, ax1 = plt.subplots(figsize=(12, 5))
        
        # Use plot, but it represents continuous periods connected only where data exists
        ax1.plot(df_plot["Date"], df_plot["Kg azúcar/Tn caña"], color="tab:blue", marker="o", linestyle="-", label="Rto. Industrial (Kg Azúcar/Ton Caña)")
        ax1.set_xlabel("Fecha")
        ax1.set_ylabel("Kg azúcar/Tn caña", color="tab:blue")
        
        ax2 = ax1.twinx()
        ax2.plot(df_plot["Date"], df_plot["TM/Ha"], color="tab:orange", marker="s", linestyle="-", label="Rto. Agrícola (Ton/Ha)", alpha=0.7)
        ax2.set_ylabel("TM/Ha", color="tab:orange")
        plt.title("Evolución de Rendimientos (2020-2025) - Excluyendo periodos inactivos")
        st.pyplot(fig)
        
    st.subheader("Impacto Financiero vs Operativo (2024-2025)")
    colA, colB = st.columns(2)
    
    with colA:
        df_fin = df[df["Year"] >= 2024].dropna(subset=["Utilidad Operativa", "Kg azúcar/Tn caña"])
        if len(df_fin) > 0:
            fig2, ax = plt.subplots(figsize=(8, 5))
            sns.regplot(data=df_fin, x="Kg azúcar/Tn caña", y="Utilidad Operativa", color="green", scatter_kws={'s':80}, ax=ax)
            plt.title("Eficiencia Industrial vs Utilidad Operativa")
            plt.xlabel("Kg azúcar/Tn caña")
            plt.ylabel("Utilidad Operativa")
            st.pyplot(fig2)
            
    with colB:
        # Horas perdidas vs Industrial Yield
        df_horas = df.dropna(subset=["Horas perdidas en fábrica", "Kg azúcar/Tn caña"])
        if len(df_horas) > 0:
            fig3, ax = plt.subplots(figsize=(8, 5))
            sns.regplot(data=df_horas, x="Horas perdidas en fábrica", y="Kg azúcar/Tn caña", color="red", scatter_kws={'s':80}, ax=ax)
            plt.title("Impacto del Tiempo de Inactividad (Horas Perdidas)")
            plt.xlabel("Horas perdidas en fábrica")
            plt.ylabel("Kg azúcar/Tn caña")
            st.pyplot(fig3)
