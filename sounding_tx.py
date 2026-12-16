"""
Fase 1 - Channel Sounding (Transmisor - Laptop 1)
Genera y reproduce:
  1. Preámbulo de sincronización: tono de 4 kHz durante 0.1 s
  2. Silencio de guarda: 0.1 s
  3. Barrido secuencial: 150 tonos de 100 Hz a 15 kHz (paso 100 Hz), 0.2 s cada uno
"""

import numpy as np
import sounddevice as sd

# ==========================================
# Parámetros de la señal de prueba
# ==========================================
FS = 32000              # Frecuencia de muestreo en Hz
F_PREAMBULO = 4000      # Frecuencia del preámbulo en Hz
T_PREAMBULO = 1      # Duración del preámbulo en segundos
T_SILENCIO = 1        # Silencio después del preámbulo en segundos

F_MIN = 100             # Frecuencia inicial del barrido en Hz
F_MAX = 15000           # Frecuencia final del barrido en Hz
F_STEP = 100            # Espaciado lineal entre tonos en Hz
T_TONO = 0.2            # Duración de cada tono en segundos
AMPLITUD = 0.5          # Amplitud (entre 0.0 y 1.0) para evitar saturación en la corneta


def generar_tono(frecuencia, duracion, fs, amplitud):
    """Genera un tono senoidal puro de duración dada."""
    n_muestras = int(fs * duracion)
    t = np.arange(n_muestras) / fs
    return amplitud * np.sin(2 * np.pi * frecuencia * t)


def generar_senal_completa():
    """Construye la señal completa: preámbulo + silencio + barrido de tonos."""
    preambulo = generar_tono(F_PREAMBULO, T_PREAMBULO, FS, AMPLITUD)
    silencio = np.zeros(int(FS * T_SILENCIO))

    frecuencias = np.arange(F_MIN, F_MAX + F_STEP, F_STEP)
    segmentos_tonos = [generar_tono(f, T_TONO, FS, AMPLITUD) for f in frecuencias]

    senal = np.concatenate([preambulo, silencio] + segmentos_tonos).astype(np.float32)
    return senal, frecuencias


def main():
    senal, frecuencias = generar_senal_completa()
    duracion_total = len(senal) / FS

    print(f"Frecuencia de muestreo: {FS} Hz")
    print(f"Preámbulo: {F_PREAMBULO} Hz ({T_PREAMBULO} s) + Silencio ({T_SILENCIO} s)")
    print(f"Tonos: {len(frecuencias)} ({F_MIN} Hz a {F_MAX} Hz, paso {F_STEP} Hz, {T_TONO} s c/u)")
    print(f"Duración total de reproducción: {duracion_total:.2f} s")
    print("Iniciando reproducción en 3 segundos... (asegúrate de que Laptop 2 ya esté grabando)")
    sd.sleep(3000)

    print("Reproduciendo señal...")
    sd.play(senal, samplerate=FS)
    sd.wait()
    print("Reproducción finalizada.")


if __name__ == "__main__":
    main()
