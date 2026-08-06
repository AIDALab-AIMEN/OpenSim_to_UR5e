#!/usr/bin/env python3
"""
evaluate_sparc.py
=================
Computes Spectral Arc Length (SPARC) movement smoothness metric.
Reference: Balasubramanian et al., 2015 "A robust and non-dimensional measure of movement smoothness".
"""

import numpy as np

def calculate_sparc(velocity_profile, fs, padlevel=4, fc=10.0, amp_th=0.05):
    """
    Calculates Spectral Arc Length (SPARC) for a velocity magnitude profile.
    
    Args:
        velocity_profile (np.ndarray): 1D array of velocity magnitude profile.
        fs (float): Sampling frequency in Hz.
        padlevel (int): Zero-padding level for FFT.
        fc (float): Maximum cutoff frequency for integration (Hz).
        amp_th (float): Spectral amplitude threshold.
        
    Returns:
        float: SPARC metric value (dimensionless, negative). Values closer to 0 indicate higher smoothness.
    """
    v = np.array(velocity_profile)
    v_max = np.max(v)
    if v_max == 0:
        return 0.0
    v_norm = v / v_max
    
    N = len(v_norm)
    nfft = int(pow(2, np.ceil(np.log2(N)) + padlevel))
    
    V = np.abs(np.fft.fft(v_norm, nfft))
    f = np.fft.fftfreq(nfft, 1.0 / fs)
    
    V = V[:nfft // 2]
    f = f[:nfft // 2]
    
    V_norm = V / V[0]
    
    f_idx = np.where((f > 0) & (f <= fc))[0]
    valid_idx = f_idx[V_norm[f_idx] > amp_th]
    if len(valid_idx) == 0:
        return 0.0
    
    idx_max = valid_idx[-1]
    
    f_band = f[:idx_max+1]
    V_band = V_norm[:idx_max+1]
    
    omega = f_band / fc
    d_omega = np.diff(omega)
    d_V = np.diff(V_band)
    
    arc_length = np.sum(np.sqrt(d_omega**2 + d_V**2))
    return -arc_length

if __name__ == "__main__":
    print("--- SPARC (Spectral Arc Length) Calculator ---")
    
    t = np.linspace(0, 1, 100)
    bell_curve = np.exp(-0.5 * ((t - 0.5) / 0.1) ** 2)
    noisy_curve = bell_curve + 0.1 * np.random.randn(100)
    
    fs = 100
    sparc_smooth = calculate_sparc(bell_curve, fs)
    sparc_noisy = calculate_sparc(noisy_curve, fs)
    
    print(f"SPARC (Smooth Bell Curve): {sparc_smooth:.4f}")
    print(f"SPARC (Noisy Profile):    {sparc_noisy:.4f}")
    print("Note: SPARC is negative. Values closer to zero indicate smoother motion.")
