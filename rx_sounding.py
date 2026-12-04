"""
Fase 1 - Channel Sounding (Receptor - Laptop 2)
Graba el audio completo del barrido emitido por Laptop 1, calcula una sola FFT,
extrae la magnitud en dB en los múltiplos de 100 Hz y grafica |H(f)|.
"""

import numpy as np
import sounddevice as sd
import matplotlib.pyplot as plt

# ==========================================
# Parámetros de grabación y análisis
# ==========================================
FS = 32000              # Debe coincidir con el Fs del transmisor
T_GRABACION = 36.0      # Duración en segundos (30 s de señal + margen antes y después)
F_MIN = 100             # Frecuencia inicial evaluada en Hz
F_MAX = 15000           # Frecuencia final evaluada en Hz
F_STEP = 100            # Espaciado entre tonos en Hz
TOLERANCIA_HZ = 5.0     # Ventana (+/- Hz) alrededor de cada múltiplo de 100 Hz para absorber deriva de reloj


def grabar_audio(duracion, fs):
    """Graba audio mono desde el micrófono predeterminado."""
    n_muestras = int(duracion * fs)
    print(f"Grabando durante {duracion:.1f} segundos a {fs} Hz...")
    grabacion = sd.rec(n_muestras, samplerate=fs, channels=1, dtype="float32")
    sd.wait()  # Espera a que termine la grabación
    print("Grabación finalizada.")
    return grabacion.flatten()


def analizar_respuesta_frecuencia(y, fs, f_min, f_max, f_step, tolerancia_hz):
    """Calcula la FFT de y(t) y extrae la magnitud en dB en los múltiplos de f_step."""
    # Eliminar componente DC (offset promedio del micrófono)
    y = y - np.mean(y)

    # FFT real (solo frecuencias positivas de 0 a Fs/2)
    Y = np.fft.rfft(y)
    freqs = np.fft.rfftfreq(len(y), d=1.0 / fs)

    # Magnitud en decibeles (se suma 1e-12 para evitar log10(0))
    mag = np.abs(Y)
    mag_db = 20.0 * np.log10(mag + 1e-12)

    # Extraer el pico en una vecindad pequeña alrededor de cada múltiplo de 100 Hz
    f_objetivo = np.arange(f_min, f_max + f_step, f_step)
    h_db = np.zeros(len(f_objetivo))

    for i, f in enumerate(f_objetivo):
        mascara = (freqs >= f - tolerancia_hz) & (freqs <= f + tolerancia_hz)
        h_db[i] = np.max(mag_db[mascara])

    return freqs, mag_db, f_objetivo, h_db


def graficar_respuesta(freqs, mag_db, f_objetivo, h_db):
    """Grafica el espectro completo de fondo y los puntos medidos de |H(f)| en dB."""
    plt.figure(figsize=(11, 5))

    # Espectro completo en gris claro para referencia
    plt.plot(freqs, mag_db, color="lightgray", linewidth=0.7, label="Espectro completo |Y(f)|")

    # Puntos extraídos en los múltiplos de 100 Hz
    plt.plot(
        f_objetivo,
        h_db,
        color="tab:blue",
        marker="o",
        markersize=3.5,
        linewidth=1.5,
        label="|H(f)| en múltiplos de 100 Hz",
    )

    plt.title("Respuesta en Frecuencia del Canal Acústico |H(f)|")
    plt.xlabel("Frecuencia [Hz]")
    plt.ylabel("Magnitud [dB]")
    plt.xlim(0, F_MAX + 500)
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.show()


def main():
    y = grabar_audio(T_GRABACION, FS)
    freqs, mag_db, f_objetivo, h_db = analizar_respuesta_frecuencia(
        y, FS, F_MIN, F_MAX, F_STEP, TOLERANCIA_HZ
    )
    graficar_respuesta(freqs, mag_db, f_objetivo, h_db)


if __name__ == "__main__":
    main()
