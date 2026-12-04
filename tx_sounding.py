"""
Fase 1 - Channel Sounding (Transmisor - Laptop 1)
Genera y reproduce una secuencia de tonos senoidales desde 100 Hz hasta 15 kHz
con paso de 100 Hz (150 tonos en total) para medir la respuesta en frecuencia |H(f)|.
"""

import numpy as np
import sounddevice as sd

# ==========================================
# Parámetros de la señal de prueba
# ==========================================
FS = 32000          # Frecuencia de muestreo en Hz (si tu driver no la acepta, prueba 44100 o 48000)
F_MIN = 100         # Frecuencia inicial en Hz
F_MAX = 15000       # Frecuencia final en Hz
F_STEP = 100        # Espaciado lineal entre tonos en Hz
T_TONO = 0.2        # Duración de cada tono en segundos
AMPLITUD = 0.5      # Amplitud (entre 0.0 y 1.0) para evitar saturación en la corneta


def generar_barrido_escalonado(fs, f_min, f_max, f_step, t_tono, amplitud):
    """Genera un arreglo 1D con todos los tonos concatenados secuencialmente."""
    frecuencias = np.arange(f_min, f_max + f_step, f_step)
    n_muestras_tono = int(fs * t_tono)
    t = np.arange(n_muestras_tono) / fs  # Vector de tiempo para un tono

    segmentos = []
    for f in frecuencias:
        tono = amplitud * np.sin(2 * np.pi * f * t)
        segmentos.append(tono)

    # Concatenar todos los tonos en una sola señal y convertir a float32 (estándar de audio)
    senal = np.concatenate(segmentos).astype(np.float32)
    return senal, frecuencias


def main():
    senal, frecuencias = generar_barrido_escalonado(
        FS, F_MIN, F_MAX, F_STEP, T_TONO, AMPLITUD
    )
    duracion_total = len(senal) / FS

    print(f"Frecuencia de muestreo: {FS} Hz")
    print(f"Cantidad de tonos: {len(frecuencias)} ({F_MIN} Hz a {F_MAX} Hz, paso {F_STEP} Hz)")
    print(f"Duración total de reproducción: {duracion_total:.2f} s")
    print("Iniciando reproducción en 3 segundos... (asegúrate de que Laptop 2 ya esté grabando)")
    sd.sleep(3000)

    print("Reproduciendo barrido...")
    sd.play(senal, samplerate=FS)
    sd.wait()  # Espera a que termine toda la reproducción
    print("Reproducción finalizada.")


if __name__ == "__main__":
    main()
