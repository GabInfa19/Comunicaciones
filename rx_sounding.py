"""
Fase 1 - Channel Sounding (Receptor - Laptop 2)
Graba la señal emitida por Laptop 1, sincroniza el inicio mediante correlación cruzada
con el preámbulo de 4 kHz, recorta los extremos de cada tono de 0.2 s para quedarse
con la mitad central (0.1 s), calcula su amplitud pico máxima en el tiempo y grafica |H(f)| en dB.
"""

import numpy as np
import sounddevice as sd
from scipy.signal import correlate
import matplotlib.pyplot as plt

# ==========================================
# Parámetros (deben coincidir con tx_sounding.py)
# ==========================================
FS = 32000              # Frecuencia de muestreo en Hz
F_PREAMBULO = 4000      # Frecuencia del preámbulo en Hz
T_PREAMBULO = 1          # Duración del preámbulo en segundos
T_SILENCIO = 1           # Silencio después del preámbulo en segundos

F_MIN = 100             # Frecuencia inicial en Hz
F_MAX = 15000           # Frecuencia final en Hz
F_STEP = 100            # Espaciado entre tonos en Hz
T_TONO = 0.2            # Duración de cada tono en segundos
T_VENTANA = 0.1         # Mitad central a evaluar de cada tono en segundos
AMPLITUD_TX = 0.5       # Amplitud enviada en Tx (para referencia)

T_GRABACION = 37.0      # Duración total de grabación en s (31 s de señal + margen)


def grabar_audio(duracion, fs):
    """Graba audio mono desde el micrófono predeterminado."""
    dispositivo = sd.query_devices(kind="input")
    print(f"Micrófono activo: {dispositivo['name']}")
    n_muestras = int(duracion * fs)
    print(f"Grabando durante {duracion:.1f} segundos a {fs} Hz...")
    grabacion = sd.rec(n_muestras, samplerate=fs, channels=1, dtype="float32")
    sd.wait()
    print("Grabación finalizada.")
    return grabacion.flatten()


def verificar_grabacion(y):
    """Imprime métricas básicas de amplitud para confirmar que el micrófono captó la señal."""
    amp_max = float(np.max(np.abs(y)))
    rms_total = float(np.sqrt(np.mean(y ** 2)))
    print(f"--- Diagnóstico de grabación ---")
    print(f"Amplitud máxima |y|: {amp_max:.5f}  |  RMS total: {rms_total:.5f}")

    if amp_max < 0.01:
        print("ADVERTENCIA: La señal es muy débil (< 0.01). Revisa el volumen o el micrófono.")
    elif amp_max >= 0.98:
        print("ADVERTENCIA: Posible saturación/recorte (>= 0.98). Baja un poco el volumen.")
    else:
        print("Nivel de grabación saludable.")


def generar_preambulo_referencia():
    """Genera la plantilla exacta del preámbulo para la correlación cruzada."""
    n_muestras = int(FS * T_PREAMBULO)
    t = np.arange(n_muestras) / FS
    return AMPLITUD_TX * np.sin(2 * np.pi * F_PREAMBULO * t)


def sincronizar_inicio_tonos(y):
    """
    Usa correlación cruzada (vía FFT) para encontrar el inicio del preámbulo
    y calcula el índice donde comienza el primer tono de 100 Hz.
    """
    preambulo = generar_preambulo_referencia()

    # mode="valid" devuelve el índice donde INICIA el preámbulo dentro de y
    corr = correlate(y, preambulo, mode="valid", method="fft")

    # Normalización por energía (Cauchy-Schwarz) para acotar la correlación entre 0 y 1
    energia_preambulo = np.sum(preambulo ** 2)
    energia_ventana = correlate(y ** 2, np.ones(len(preambulo)), mode="valid", method="fft")
    denominador = np.sqrt(np.maximum(energia_ventana, 1e-6) * energia_preambulo)
    corr_norm = corr / denominador

    # Se usa valor absoluto por si la corneta o el micrófono invierten la polaridad
    idx_inicio_preambulo = int(np.argmax(np.abs(corr_norm)))

    n_preambulo = len(preambulo)
    n_silencio = int(FS * T_SILENCIO)
    idx_inicio_tonos = idx_inicio_preambulo + n_preambulo + n_silencio

    print(f"Preámbulo detectado en t = {idx_inicio_preambulo / FS:.3f} s (correlación: {np.abs(corr_norm[idx_inicio_preambulo]):.3f})")
    print(f"Inicio de los tonos en t = {idx_inicio_tonos / FS:.3f} s")
    return idx_inicio_tonos, corr_norm


def evaluar_tonos_en_tiempo(y, idx_inicio_tonos):
    """
    Recorre cada bloque de 0.2 s, recorta los extremos dejando los 0.1 s centrales
    y calcula el pico máximo absoluto (max(|y|)) en dB.
    """
    frecuencias = np.arange(F_MIN, F_MAX + F_STEP, F_STEP)
    n_tono = int(FS * T_TONO)
    n_ventana = int(FS * T_VENTANA)
    n_recorte = (n_tono - n_ventana) // 2  # 0.05 s de recorte a cada lado

    # Verificar que toda la secuencia quepa en la grabación
    fin_esperado = idx_inicio_tonos + len(frecuencias) * n_tono
    if fin_esperado > len(y):
        print("ADVERTENCIA: La grabación terminó antes de completar todos los tonos.")

    h_db = np.full(len(frecuencias), np.nan)

    for i in range(len(frecuencias)):
        inicio_bloque = idx_inicio_tonos + i * n_tono
        inicio_centro = inicio_bloque + n_recorte
        fin_centro = inicio_centro + n_ventana

        if fin_centro > len(y):
            break

        segmento = y[inicio_centro:fin_centro]

        # Valor pico máximo absoluto de la ventana central
        amplitud_pico = np.max(np.abs(segmento))
        h_db[i] = 20.0 * np.log10(amplitud_pico + 1e-12)

    return frecuencias, h_db


def graficar_resultados(y, frecuencias, h_db, corr):
    """Grafica la señal grabada y(t), la correlación cruzada y la respuesta |H(f)| en dB."""
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11, 9))

    # Gráfica 1: Señal grabada en el tiempo (verificación de captura y volumen)
    t_y = np.arange(len(y)) / FS
    ax1.plot(t_y, y, color="tab:green", linewidth=0.5)
    ax1.set_title("Señal Grabada en el Tiempo y(t)")
    ax1.set_xlabel("Tiempo [s]")
    ax1.set_ylabel("Amplitud")
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Gráfica 2: Verificación del sincronismo por correlación cruzada normalizada
    t_corr = np.arange(len(corr)) / FS
    ax2.plot(t_corr, np.abs(corr), color="tab:orange", linewidth=0.8)
    ax2.set_title("Detección del Preámbulo (Correlación Cruzada Normalizada)")
    ax2.set_xlabel("Tiempo de inicio en la grabación [s]")
    ax2.set_ylabel("|Correlación| (0 a 1)")
    ax2.set_ylim(0, 1.05)
    ax2.grid(True, linestyle="--", alpha=0.5)

    # Gráfica 3: Respuesta en frecuencia |H(f)| medida en el tiempo
    ax3.plot(frecuencias, h_db, color="tab:blue", marker="o", markersize=3.5, linewidth=1.5)
    ax3.set_title("Respuesta del Canal Acústico |H(f)| (Evaluación temporal con ventana central)")
    ax3.set_xlabel("Frecuencia [Hz]")
    ax3.set_ylabel("Magnitud [dB]")
    ax3.set_xlim(0, F_MAX + 500)
    ax3.grid(True, which="both", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.show()


def main():
    y = grabar_audio(T_GRABACION, FS)
    y = y - np.mean(y)  # Eliminar componente DC del micrófono
    verificar_grabacion(y)

    idx_inicio_tonos, corr = sincronizar_inicio_tonos(y)
    frecuencias, h_db = evaluar_tonos_en_tiempo(y, idx_inicio_tonos)
    graficar_resultados(y, frecuencias, h_db, corr)


if __name__ == "__main__":
    main()
