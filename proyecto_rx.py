"""
Fase 2 - Transmisión de Texto (Receptor - Laptop 2)
Graba la transmisión OOK de Laptop 1, sincroniza con el preámbulo de 4 kHz mediante
correlación cruzada normalizada, calcula un umbral adaptativo (-5 dB respecto a la
amplitud medida en el preámbulo), evalúa la mitad central de cada símbolo de 8 ms,
decodifica ASCII (LSB primero, verificando el 8vo bit en 0) y grafica la constelación.
"""

import numpy as np
import sounddevice as sd
from scipy.signal import correlate
import matplotlib.pyplot as plt

# ==========================================
# Parámetros del sistema (iguales a proyecto_tx.py)
# ==========================================
FS = 32000              # Frecuencia de muestreo en Hz
F_PREAMBULO = 4000      # Frecuencia del preámbulo en Hz
T_PREAMBULO = 1.0       # Duración del preámbulo en segundos
T_SILENCIO = 1.0        # Silencio después del preámbulo en segundos

FC = 5000               # Portadora en Hz
TS = 0.008              # Tiempo de símbolo (8 ms)
AMPLITUD_TX = 0.5       # Amplitud de referencia en Tx
N_CARACTERES = 16       # Longitud de trama en caracteres
N_BITS = N_CARACTERES * 8

MARGEN_UMBRAL_DB = -5.0 # Umbral adaptativo: -5 dB respecto al pico medido en el preámbulo
T_GRABACION = 8.0       # Duración total de grabación en segundos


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


def generar_preambulo_referencia():
    """Genera la plantilla del preámbulo de 4 kHz."""
    n_muestras = int(FS * T_PREAMBULO)
    t = np.arange(n_muestras) / FS
    return AMPLITUD_TX * np.sin(2 * np.pi * F_PREAMBULO * t)


def sincronizar_y_medir_umbral(y):
    """
    Localiza el preámbulo con correlación cruzada normalizada (Cauchy-Schwarz),
    mide su amplitud en la parte central y calcula el umbral adaptativo (-5 dB).
    """
    preambulo = generar_preambulo_referencia()
    corr = correlate(y, preambulo, mode="valid", method="fft")

    energia_preambulo = np.sum(preambulo ** 2)
    energia_ventana = correlate(y ** 2, np.ones(len(preambulo)), mode="valid", method="fft")
    denominador = np.sqrt(np.maximum(energia_ventana, 1e-6) * energia_preambulo)
    corr_norm = corr / denominador

    idx_inicio_preambulo = int(np.argmax(np.abs(corr_norm)))
    n_preambulo = len(preambulo)
    n_silencio = int(FS * T_SILENCIO)
    idx_inicio_datos = idx_inicio_preambulo + n_preambulo + n_silencio

    # Medir amplitud del preámbulo en su mitad central (evitando bordes)
    cuarto = n_preambulo // 4
    centro_preambulo = y[idx_inicio_preambulo + cuarto : idx_inicio_preambulo + 3 * cuarto]
    amp_preambulo = float(np.max(np.abs(centro_preambulo)))

    # Umbral adaptativo: -5 dB por debajo de la amplitud medida en el preámbulo
    umbral = amp_preambulo * (10.0 ** (MARGEN_UMBRAL_DB / 20.0))

    print(f"Preámbulo detectado en t = {idx_inicio_preambulo / FS:.3f} s (correlación: {np.abs(corr_norm[idx_inicio_preambulo]):.3f})")
    print(f"Inicio de datos en t = {idx_inicio_datos / FS:.3f} s")
    print(f"Amplitud preámbulo: {amp_preambulo:.5f} | Umbral ({MARGEN_UMBRAL_DB} dB): {umbral:.5f}")

    return idx_inicio_datos, umbral, corr_norm


def demodular_ook(y, idx_inicio_datos, umbral):
    """
    Evalúa la mitad central (4 ms) de cada símbolo de 8 ms y decide 1 o 0
    comparando el pico máximo contra el umbral adaptativo.
    """
    n_simbolo = int(FS * TS)
    n_ventana = n_simbolo // 2
    n_recorte = (n_simbolo - n_ventana) // 2

    if idx_inicio_datos + N_BITS * n_simbolo > len(y):
        print("ADVERTENCIA: La grabación terminó antes de recibir los 128 bits completos.")

    amplitudes = np.zeros(N_BITS)
    bits_rx = np.zeros(N_BITS, dtype=int)

    for i in range(N_BITS):
        inicio_bloque = idx_inicio_datos + i * n_simbolo
        inicio_centro = inicio_bloque + n_recorte
        fin_centro = inicio_centro + n_ventana

        if fin_centro > len(y):
            break

        segmento = y[inicio_centro:fin_centro]
        amp_bit = float(np.max(np.abs(segmento)))
        amplitudes[i] = amp_bit
        bits_rx[i] = 1 if amp_bit >= umbral else 0

    return bits_rx, amplitudes


def decodificar_ascii_lsb(bits_rx):
    """
    Reconstruye los caracteres desde los bits (LSB primero) y verifica
    si el 8vo bit (que siempre debe ser 0) detectó algún error.
    """
    caracteres = []
    errores_bit8 = 0

    for idx_char in range(N_CARACTERES):
        byte_bits = bits_rx[idx_char * 8 : (idx_char + 1) * 8]

        if byte_bits[7] != 0:
            errores_bit8 += 1

        codigo = 0
        for idx_bit in range(7):
            codigo |= (int(byte_bits[idx_bit]) << idx_bit)

        caracteres.append(chr(codigo) if 32 <= codigo <= 126 else "?")

    mensaje = "".join(caracteres)
    return mensaje, errores_bit8


def graficar_resultados(corr_norm, amplitudes, bits_rx, umbral):
    """Grafica la correlación, la amplitud por bit con su umbral y la constelación Rx."""
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11, 9))

    # Gráfica 1: Correlación cruzada normalizada
    t_corr = np.arange(len(corr_norm)) / FS
    ax1.plot(t_corr, np.abs(corr_norm), color="tab:orange", linewidth=0.8)
    ax1.set_title("Sincronismo por Correlación Cruzada Normalizada")
    ax1.set_xlabel("Tiempo de inicio en la grabación [s]")
    ax1.set_ylabel("|Correlación| (0 a 1)")
    ax1.set_ylim(0, 1.05)
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Gráfica 2: Amplitud medida en cada bit y umbral adaptativo
    idx_bits = np.arange(len(amplitudes))
    ax2.stem(idx_bits, amplitudes, linefmt="tab:blue", markerfmt="bo", basefmt=" ")
    ax2.axhline(umbral, color="tab:red", linestyle="--", linewidth=1.5, label=f"Umbral ({umbral:.4f})")
    ax2.set_title("Amplitud Medida por Bit (Ventana Central) vs. Umbral")
    ax2.set_xlabel("Índice de bit (0 a 127)")
    ax2.set_ylabel("Amplitud pico")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend()

    # Gráfica 3: Diagrama de Constelación en Rx (OOK)
    amp_0 = amplitudes[bits_rx == 0]
    amp_1 = amplitudes[bits_rx == 1]
    ax3.scatter(amp_0, np.zeros_like(amp_0), color="tab:gray", alpha=0.7, s=50, label="Bit 0")
    ax3.scatter(amp_1, np.zeros_like(amp_1), color="tab:blue", alpha=0.7, s=50, label="Bit 1")
    ax3.axvline(umbral, color="tab:red", linestyle="--", linewidth=1.5, label="Umbral de decisión")
    ax3.set_title("Diagrama de Constelación en Rx (OOK)")
    ax3.set_xlabel("En Fase (I) - Magnitud medida")
    ax3.set_ylabel("Cuadratura (Q)")
    ax3.set_ylim(-0.3, 0.3)
    ax3.grid(True, linestyle="--", alpha=0.5)
    ax3.legend()

    plt.tight_layout()
    plt.show()


def main():
    y = grabar_audio(T_GRABACION, FS)
    y = y - np.mean(y)

    idx_inicio_datos, umbral, corr_norm = sincronizar_y_medir_umbral(y)
    bits_rx, amplitudes = demodular_ook(y, idx_inicio_datos, umbral)
    mensaje, errores_bit8 = decodificar_ascii_lsb(bits_rx)

    print("\n==========================================")
    print(f"Mensaje recuperado: '{mensaje}'")
    print(f"Errores detectados en 8vo bit (≠ 0): {errores_bit8}")
    print("==========================================")

    graficar_resultados(corr_norm, amplitudes, bits_rx, umbral)


if __name__ == "__main__":
    main()
