def optimize_preamble_length(snr_db, channel_condition='mild'):
    """Optimize preamble length based on SNR and channel condition.
    
    STF optimization:
    - SNR < 5 dB: use full 160-sample STF for best CFO estimation
    - SNR >= 5 dB: use optimized STF length (144 samples) for faster acquisition
    
    LTF optimization:
    - SNR < 5 dB or harsh channel: use full LTF (160 samples)
    - SNR >= 5 dB and mild channel: use optimized LTF (112 samples)
    """
    # STF optimization
    if snr_db < 5:
        stf_length = 160  # Full STF for best CFO estimation at low SNR
    else:
        stf_length = 144  # Optimized STF for faster acquisition at high SNR
    
    # LTF optimization
    if snr_db < 5 or channel_condition == 'harsh':
        ltf_length = 160  # Full LTF (96 + 64 + 64 samples)
    else:
        ltf_length = 112  # Optimized LTF (96 + 32 + 32 samples)
    
    return stf_length, ltf_length
