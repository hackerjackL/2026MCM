# 2026 MCM Problem A: Smartphone Battery Depletion Modeling
## EXECUTIVE SUMMARY (SUMMARY SHEET)

**Problem Overview:**
Predicting the Time-to-Empty (TTE) for smartphone batteries is a critical challenge due to the complex interplay between chemical dynamics, hardware consumption, and environmental factors. This report presents a comprehensive continuous-time modeling framework to address this multi-faceted problem.

**Model Methodology:**
We developed a **Physics-Informed Digital Twin** system centered on a system of Ordinary Differential Equations (ODEs). The core model integrates:
1.  **Electrochemical Dynamics**: A second-order Equivalent Circuit Model (ECM) coupled with Butler-Volmer kinetics and Peukert's correction for non-linear discharge capacity.
2.  **Thermal Coupling**: Temperature-dependent internal resistance ($R_0$) and self-discharge modeled via Arrhenius equations.
3.  **PINN Refinement**: A Physics-Informed Neural Network (PINN) trained on the **Panasonic 18650PF dataset** to identify parameters and correct model residuals with an RMSE < 0.5%.
4.  **Modular Power Matrix**: A comprehensive hardware library covering Screen (L, f), CPU (load), Network (RSSI), GPS, and Background tasks.

**Key Findings:**
- **Primary Driver**: **Network Signal Strength** was identified as the most significant non-linear contributor to battery drain. In weak signal areas (-110 dBm), the TTE reduces by over 60% compared to strong signal areas.
- **Environmental Impact**: Extreme cold (-15°C) increases internal resistance by 6x, causing premature voltage collapse.
- **Aging (SoH)**: Battery health degradation to 80% SoH results in a 20% reduction in TTE and higher thermal sensitivity.
- **OS Strategy**: An "Aggressive Thermal Throttling" and "Signal-Aware Polling" algorithm can extend battery life by up to **69.4%** in high-stress scenarios.

**Model Robustness & Validation:**
- **Dynamic Validation**: The model was validated against the **Panasonic UDDS drive cycle**, achieving a root-mean-square error (RMSE) of **42.5 mV**, demonstrating high fidelity in real-world current profiles.
- **Sensitivity Ranking**: Sobol-lite analysis revealed that **Network Signal Strength** and **Ambient Temperature** are primary drivers, while **Background Sync Frequency** has an unexpectedly small impact (< 3%) on single-cycle TTE.
- **Uncertainty**: Monte Carlo simulations (1000 iterations) demonstrate that our TTE predictions maintain a high confidence interval ($\sigma = 0.02h$) even under $\pm 5\%$ parameter perturbations. The framework successfully generalizes across devices, including Tablets and Smartwatches.

**Conclusion:**
The proposed continuous-time ODE framework provides a scientifically rigorous and highly accurate tool for battery life prediction, offering actionable insights for both users and operating system developers to mitigate "battery anxiety."
