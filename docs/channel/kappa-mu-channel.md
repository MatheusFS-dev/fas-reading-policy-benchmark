κ-μ is a small-scale fading model for channels where the received signal comes from several multipath clusters and each cluster can have a dominant (specular/LOS-like) component plus many scattered components. It was introduced to describe cases where Rayleigh or plain Rician are not flexible enough.

---

## 1. Baseline picture

Received baseband signal power can be written informally as a sum over μ clusters

$$
|h|^2 = \sum_{i=1}^{\mu} |s_i + d_i|^2
$$

where

* (s_i) is the random scattered part of cluster i,
* (d_i) is the dominant part of cluster i.

κ tells you how strong the dominant part is compared to the scattered part.
μ tells you how many effective clusters contribute.
m, in the κ-μ shadowed model, tells you how much the dominant power itself fluctuates because of shadowing.

Dominant and scattered components describe two parts of the received multipath signal.

1. Dominant component

   * Meaning: A path (or small set of paths) that arrives with clearly higher average power than the rest.
   * Physical origin: Line of sight (LOS), strong reflection from a nearby building, or a stable specular path from a large surface.
   * Mathematical role: Often modeled as a deterministic or slowly varying complex phasor added to the random part. In κ-μ or Rician models this is the part whose power appears in the numerator of κ.
   * Effect: Makes the envelope less likely to fall to deep fades, because there is always a “base level” of signal unless shadowed.

   A simple baseband form:

   $$
   r(t) = s(t) + n(t)
   $$

   where (s(t)) is the dominant/specular term.

2. Scattered components

   * Meaning: The sum of many weak, independently arriving multipath components with random phases and small individual powers.
   * Physical origin: Diffraction, small objects, distant reflections, local clutter, people moving.
   * Mathematical role: Modeled as a zero-mean complex Gaussian process due to the central limit theorem, which leads to Rayleigh/Nakagami-like envelopes.
   * Effect: Causes rapid small-scale fading because the random phasors add destructively and constructively as the receiver moves.

So in κ-μ terms:

* κ says how strong the dominant part is relative to the scattered part.
* μ groups the multipath into clusters.
* If the dominant part is itself time varying due to blockage, the κ-μ shadowed model lets that dominant power fluctuate.

---

## 2. κ (kappa): dominant-to-scatter power ratio

Definition in words.

$$
\kappa = \frac{\text{power of dominant component}}{\text{power of scattered component}}
$$

Interpretation:

* (\kappa \to 0): there is no meaningful dominant component. The model tends toward Rayleigh-like behavior if also (\mu=1). This is the “rich scattering, no LOS” case.
* Moderate (\kappa \approx 1 \text{ to } 5): there is a clear dominant term but scattering is still relevant. Comparable to Rician with moderate K-factor.
* Large (\kappa \gg 1): very strong dominant term, channel varies less, closer to almost-LOS behavior.

So κ plays the same physical role as the Rician K-factor. Values used in practice are often chosen to match measurement campaigns.

---

## 3. μ (mu): number of multipath clusters

In the κ-μ family μ is a positive real, although it is often an integer in the physical derivation. It represents the number of effective clusters.

Effects:

* (\mu = 1): only one effective cluster. With (\kappa \to 0) this collapses to Rayleigh. With (\kappa > 0) this looks like Rician.
* (\mu > 1): several clusters, which makes the envelope less spiky and the SNR statistics more concentrated. Fading becomes milder as μ increases.
* Large (\mu): channel becomes more stable, outage probability improves, curves get closer to those of Nakagami with high m, which is exactly what your paper’s figures show when they move from (\mu=1) to (\mu=5).

You can think of μ as a “fading severity” control. Low μ means severe fading. High μ means mild fading.

---

## 4. m: shadowing severity of the dominant component

κ-μ by itself assumes the dominant component power is fixed. Real channels often have an LOS or dominant term that is itself shadowed by obstacles. The κ-μ shadowed model fixes that by making the dominant term random, with a Nakagami-m law. That is the m you see.

Interpretation:

* m controls the fluctuations of the dominant component, not of the scattered part.
* Small (m \approx 0.5 \text{ to } 1): strong shadowing. Even if κ says “there is a dominant component,” m says “but it is often knocked down,” so the channel can look much worse. Your table calls this “severe shadowing” for very low m.
* Moderate (m \approx 2): moderate shadowing. Dominant term is present most of the time, but with noticeable swings.
* (m \to \infty): no shadowing on the dominant term. The model reduces to the plain κ-μ model.

So, in short: κ says how strong the dominant term would be, m says how reliably you get that strength.

---

## 5. How classical models appear

Using the parameters above you can recover most textbook fading laws:

1. **Rayleigh**
   (\kappa \to 0,\ \mu = 1,\ m \to \infty). No dominant, single cluster, no dominant shadowing.
2. **Nakagami-m**
   κ very small, (\mu > 1,\ m \to \infty) gives shapes close to Nakagami, which is why μ is often called a “cluster” or “shape” parameter.
3. **Rician**
   (\mu = 1,\ \kappa > 0,\ m \to \infty). Single cluster with a strong specular term.
4. **κ-μ**
   (\kappa > 0,\ \mu \ge 1,\ m \to \infty). Multiple clusters, each with a dominant part, no shadowing.
5. **κ-μ shadowed**
   (\kappa > 0,\ \mu \ge 1,\ m < \infty). This is the most general form used in your paper because it covers Rician, κ-μ and their shadowed versions in one expression.

This is why the model is popular in 5G/6G style studies. One simulator covers many environments.

---

## 6. What changing each parameter does to performance plots

From the outage curves in your file the pattern is consistent.

* Increasing μ lowers outage because fading is less severe.
* Increasing κ also lowers outage, but only if m is not too small, because otherwise the dominant term is unstable.
* Increasing m always helps, because it removes random hits on the dominant component.

---

## References

1. M. D. Yacoub, “The κ–μ distribution: A general fading distribution,” *IEEE Transactions on Vehicular Technology*, vol. 56, no. 1, pp. 38–47, 2007. [https://ieeexplore.ieee.org/document/4106549](https://ieeexplore.ieee.org/document/4106549)
2. J. F. Paris, “Statistical characterization of κ–μ shadowed fading,” *IEEE Transactions on Vehicular Technology*, vol. 63, no. 2, pp. 518–526, 2014. [https://ieeexplore.ieee.org/document/6516894](https://ieeexplore.ieee.org/document/6516894)
3. L. Moreno-Pozas, F. J. López-Martínez, J. F. Paris, and E. Martos-Naya, “The κ–μ shadowed fading model: Unifying the κ–μ and η–μ distributions,” *IEEE Transactions on Vehicular Technology*, vol. 65, no. 12, pp. 9630–9641, 2016. [https://ieeexplore.ieee.org/document/7470832](https://ieeexplore.ieee.org/document/7470832)
4. M. F. Silva et al., “Low-power AI-based port selection for fluid antennas in spatially correlated channels,” in *Proc. 10th WCNPS*, 2025.
