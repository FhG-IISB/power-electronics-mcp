# Verifikation coreloss · steinmetz_3c97

**Datum:** 2026-11-16 23:52  
**Ergebnis:** NICHT BESTANDEN

## Referenz
Ferroxcube-Datenblatt 3C97: digitalisierte Pv(B̂, f, T)-Punkte bei Sinusanregung (data/cores/3c97.yaml).

## Toleranz (vor dem Lauf festgelegt)
±15 % je Punkt (Spec §5) für Fit und Leave-one-frequency-out-Vorhersage; iGSE(Sinus)/Steinmetz ±1 %

## Aufbau
Frequenzweises Steinmetz-Modell (dab.magnetics.coreloss.BandSteinmetz): je Stützfrequenz [100. 200. 400.] kHz Pv = k_j B̂^β_j, β = [2.52 2.51 2.35], gemeinsamer Temperaturterm exp(Σ a_i u^i), u=(T−100)/50; log-log-Interpolation zwischen den Stützstellen. 31 Punkte, B̂ 25–250 mT, T 50–120 °C (Auslegungsbereich; Kerngrenze 100 °C). **Gültigkeitsbereich = dieser Datenbereich.** iGSE: Dreiecksfluss aus Rechteckspannung, geschlossene Form gegen numerische iGSE-Integration.

## Ergebnis

| Größe | Wert | Referenz | Einheit | Abw. rel. | Toleranz | ok |
|---|---|---|---|---|---|---|
| max |Fehler| Fit (als 1+x) | 1.04794 | 1 | – | +4.794 % | ±15 % | ✔ |
| max |Fehler| Leave-one-f-out (als 1+x) | 1.19695 | 1 | – | +19.695 % | ±15 % | ✘ |
| iGSE Dreieck/Sinus: geschlossen vs. numerisch | 0.870404 | 0.869995 | – | +0.047 % | ±1 % | ✔ |

## Plot
![coreloss_steinmetz_3c97](img/coreloss.png)

## Anmerkungen
RMS-Fehler des Fits 2.3 %. Leave-one-frequency-out (Stützstelle 200 kHz aus 100 und 400 kHz interpoliert) = Unsicherheit der Interpolation zwischen den Stützfrequenzen. Bei Abweichung > 15 %: In den Sweeps mit +20 % Kernverlust-Reserve rechnen. 3C95: Pv(B)- und Pv(T)-Kurven des Datenblatts widersprechen sich bei 100 °C (siehe extraction_notes).
