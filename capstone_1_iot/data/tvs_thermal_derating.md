# TVS Clamp & Thermal Derating Engineering Spec
- Inductive flyback spikes above 85 V indicate degraded TVS clamping and risk IRF540N avalanche above 100 V.
- Compute MOSFET conduction power loss as P_loss = (I_d ** 2) * R_ds_on and junction temperature as T_j = T_a + P_loss * R_theta_ja.
- Keep estimated MOSFET junction temperature T_j below 150 C (absolute silicon max 175 C) and enclosure temperature <= 85 C.
- Rank maintenance priority CRITICAL when multiple limit breaches occur or Vds > 110 V / Temp > 95 C; WARNING for single-rail threshold breaches.
