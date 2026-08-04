import numpy as np
import scipy.integrate as integrate

def calculate_sparc(velocity_profile, fs, padlevel=4, fc=10.0, amp_th=0.05):
    """
    Calcula el Spectral Arc Length (SPARC) de un perfil de velocidad.
    Basado en: Balasubramanian et al., 2015 "A robust and non-dimensional measure of movement smoothness".
    
    Args:
        velocity_profile (np.ndarray): Array 1D con el perfil de velocidad (magnitud).
        fs (float): Frecuencia de muestreo en Hz.
        padlevel (int): Nivel de zero-padding para la FFT.
        fc (float): Frecuencia de corte máxima para la integración (Hz).
        amp_th (float): Umbral de amplitud espectral.
        
    Returns:
        float: Valor SPARC (adimensional, negativo). Valores más cercanos a 0 indican mayor suavidad.
    """
    # 1. Preparar la señal
    v = np.array(velocity_profile)
    # Normalizar la velocidad
    v_max = np.max(v)
    if v_max == 0:
        return 0.0
    v_norm = v / v_max
    
    # 2. FFT con zero-padding
    N = len(v_norm)
    nfft = int(pow(2, np.ceil(np.log2(N)) + padlevel))
    
    V = np.abs(np.fft.fft(v_norm, nfft))
    # Frecuencias correspondientes
    f = np.fft.fftfreq(nfft, 1.0 / fs)
    
    # Quedarnos solo con la parte positiva
    V = V[:nfft // 2]
    f = f[:nfft // 2]
    
    # 3. Normalizar el espectro
    V_norm = V / V[0]
    
    # 4. Encontrar la frecuencia de corte basada en el umbral o límite máximo
    # Ignorar frecuencias por debajo de DC y por encima de fc
    f_idx = np.where((f > 0) & (f <= fc))[0]
    
    # Buscar el índice donde la amplitud cae por debajo de amp_th
    # Y asegurarse de que fc no exceda ese límite significativamente
    valid_idx = f_idx[V_norm[f_idx] > amp_th]
    if len(valid_idx) == 0:
        return 0.0
    
    idx_max = valid_idx[-1]
    
    # 5. Calcular la longitud de arco espectral
    f_band = f[:idx_max+1]
    V_band = V_norm[:idx_max+1]
    
    # Frecuencia normalizada
    omega = f_band / fc
    
    # Derivada del espectro respecto a omega
    d_omega = np.diff(omega)
    d_V = np.diff(V_band)
    
    # Cálculo de la integral (longitud de la curva)
    arc_length = np.sum(np.sqrt(d_omega**2 + d_V**2))
    
    sparc = -arc_length
    return sparc

if __name__ == "__main__":
    print("--- SPARC (Spectral Arc Length) Calculator ---")
    print("Uso: Importa `calculate_sparc` y pásale un array de magnitudes de velocidad.")
    print("Ejemplo de prueba:")
    
    # Generar un perfil de campana (muy suave)
    t = np.linspace(0, 1, 100)
    bell_curve = np.exp(-0.5 * ((t - 0.5) / 0.1) ** 2)
    
    # Generar un perfil ruidoso (menos suave)
    noisy_curve = bell_curve + 0.1 * np.random.randn(100)
    
    fs = 100 # 100 Hz
    sparc_smooth = calculate_sparc(bell_curve, fs)
    sparc_noisy = calculate_sparc(noisy_curve, fs)
    
    print(f"SPARC (Movimiento suave ideal): {sparc_smooth:.4f}")
    print(f"SPARC (Movimiento con ruido / tirones): {sparc_noisy:.4f}")
    print("Nota: El SPARC es negativo. Valores MÁS CERCANOS A CERO = MÁS SUAVE.")
