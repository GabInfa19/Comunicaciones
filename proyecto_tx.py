"""
Fase 2 - Transmisión de Texto (Transmisor - Laptop 1)
Codifica un mensaje de hasta 16 caracteres en ASCII estándar (7 bits + 8vo bit en 0,
LSB primero) y lo modula en OOK con portadora Fc = 5 kHz y Ts = 8 ms.
Incluye preámbulo de 4 kHz (1 s) + silencio (1 s) para sincronización.
"""

import numpy as np
import sounddevice as sd
import matplotlib.pyplot as plt

# ==========================================
# Parámetros del sistema
# ==========================================
FS = 32000              # Frecuencia de muestreo en Hz
F_PREAMBULO = 4000      # Frecuencia del preámbulo en Hz
T_PREAMBULO = 1.0       # Duración del preámbulo en segundos
T_SILENCIO = 1.0        # Silencio después del preámbulo en segundos

FC = 5000               # Frecuencia portadora elegida tras channel sounding [Hz]
TS = 0.008              # Tiempo de símbolo (8 ms -> 256 muestras/bit, 40 ciclos/bit)
AMPLITUD = 0.5          # Amplitud para portadora encendida (bit 1)
MAX_CARACTERES = 16     # Longitud fija de trama en caracteres


def texto_a_bits_ascii_lsb(mensaje):
    """
    Convierte el mensaje (ASCII estándar, máx. 16 caracteres) a una lista de bits.
    Transmite LSB primero (estilo UART) y mantiene el 8vo bit (MSB) siempre en 0.
    """
    if len(mensaje) > MAX_CARACTERES:
        raise ValueError(f"El mensaje excede el máximo de {MAX_CARACTERES} caracteres.")

    # Rellenar con espacios hasta completar los 16 caracteres
    mensaje_fijo = mensaje.ljust(MAX_CARACTERES)

    bits = []
    for ch in mensaje_fijo:
        codigo = ord(ch)
        if codigo >= 128:
            raise ValueError(f"Carácter '{ch}' no es ASCII estándar (evita tildes y ñ).")

        # Extraer los 8 bits empezando por el LSB (bit 0 ... bit 7)
        for idx_bit in range(8):
            bits.append((codigo >> idx_bit) & 1)

    return bits, mensaje_fijo


def generar_tono(frecuencia, duracion, fs, amplitud):
    """Genera un tono senoidal puro."""
    n_muestras = int(fs * duracion)
    t = np.arange(n_muestras) / fs
    return amplitud * np.sin(2 * np.pi * frecuencia * t)


def modular_ook(bits):
    """Modula una lista de bits en OOK usando portadora FC y tiempo de símbolo TS."""
    n_muestras_bit = int(FS * TS)
    t_bit = np.arange(n_muestras_bit) / FS
    portadora_1 = AMPLITUD * np.sin(2 * np.pi * FC * t_bit)
    silencio_0 = np.zeros(n_muestras_bit)

    simbolos = [portadora_1 if b == 1 else silencio_0 for b in bits]
    return np.concatenate(simbolos)


def graficar_constelacion_tx(bits):
    """Muestra el diagrama de constelación ideal transmitido (OOK: 0 y AMPLITUD)."""
    puntos_i = [AMPLITUD if b == 1 else 0.0 for b in bits]
    puntos_q = np.zeros(len(bits))

    plt.figure(figsize=(6, 4))
    plt.scatter(puntos_i, puntos_q, color="tab:blue", s=80, zorder=3, label="Símbolos Tx")
    plt.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    plt.axvline(0, color="gray", linewidth=0.8, linestyle="--")
    plt.title("Diagrama de Constelación en Tx (OOK)")
    plt.xlabel("En Fase (I)")
    plt.ylabel("Cuadratura (Q)")
    plt.xlim(-0.1, AMPLITUD + 0.15)
    plt.ylim(-0.3, 0.3)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.show()


def main():
    mensaje = input(f"Escribe el mensaje a enviar (ASCII estándar, máx. {MAX_CARACTERES} caracteres): ")
    if not mensaje:
        mensaje = "Hola UCAB 2026!"

    bits, mensaje_fijo = texto_a_bits_ascii_lsb(mensaje)

    preambulo = generar_tono(F_PREAMBULO, T_PREAMBULO, FS, AMPLITUD)
    silencio = np.zeros(int(FS * T_SILENCIO))
    datos_ook = modular_ook(bits)

    senal = np.concatenate([preambulo, silencio, datos_ook]).astype(np.float32)

    print(f"Mensaje ajustado ({len(mensaje_fijo)} chars): '{mensaje_fijo}'")
    print(f"Total de bits: {len(bits)} | Tasa: {1.0 / TS:.0f} bps | Duración total: {len(senal) / FS:.3f} s")
    print("Iniciando transmisión en 3 segundos... (asegúrate de que Laptop 2 ya esté grabando)")
    sd.sleep(3000)

    print("Transmitiendo...")
    sd.play(senal, samplerate=FS)
    sd.wait()
    print("Transmisión finalizada.")

    graficar_constelacion_tx(bits)


if __name__ == "__main__":
    main()
