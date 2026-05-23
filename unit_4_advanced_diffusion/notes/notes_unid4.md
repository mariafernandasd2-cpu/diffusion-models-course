# NOTES.md — Ejercicios_originales_propuestos.ipynb

---

# Objetivo general del notebook

Este notebook exploró dos temas avanzados de diffusion:

1. Inversión DDIM para edición de imágenes.
2. Diffusion aplicado al dominio del audio.

La idea central del notebook fue demostrar que:
- los modelos diffusion no solo generan datos desde ruido,
- también pueden:
  - invertir imágenes reales al espacio latente,
  - editar contenido preservando estructura,
  - y trabajar sobre representaciones distintas a imágenes RGB tradicionales.

---

# PARTE 1 — INVERSIÓN DDIM

---

# Qué es DDIM Inversion

La inversión DDIM busca transformar:
- una imagen real,
- hacia una representación latente ruidosa.

Es decir:

```text
imagen real
→ latentes
→ agregar ruido progresivamente
```

---

# Idea principal

En diffusion normal hacemos:

```text
ruido
→ imagen limpia
```

En inversión hacemos:

```text
imagen limpia
→ ruido aproximado
```

---

# Objetivo de la inversión

Permitir:
- editar imágenes existentes,
- manteniendo estructura,
- composición,
- iluminación,
- geometría original.

---

# Qué aprendí

Stable Diffusion NO trabaja directamente sobre imágenes RGB.

Trabaja sobre:
- latentes.

Por eso:
- para editar imágenes reales,
- primero debemos convertirlas a latentes compatibles con el modelo.

---

# Conversión a latentes

El notebook mostró cómo:
- una imagen PIL,
- se codifica usando el VAE,
- para obtener latentes iniciales.

---

# Arquitectura conceptual

```text
Imagen RGB
↓
VAE Encoder
↓
Latentes
↓
Proceso de inversión DDIM
↓
Latentes ruidosos
```

---

# Qué ocurre durante la inversión

En lugar de:
- remover ruido,

hacemos lo contrario:
- agregamos ruido progresivamente.

---

# Idea importante

La inversión DDIM NO reproduce exactamente:
- el proceso forward diffusion original.

Hace:
- una aproximación basada en predicciones del modelo.

---

# Punto crítico del notebook

La inversión DDIM asume que:

```text
la predicción de ruido en t
≈
la predicción de ruido en t+1
```

---

# Consecuencia

La reconstrucción:
- NO es perfecta.

Por eso:
- la imagen invertida puede diferir ligeramente de la original.

---

# Qué observé

Después de invertir y reconstruir:
- la imagen se parece mucho a la original,
- pero aparecen pequeñas diferencias:
  - textura,
  - color,
  - detalles finos.

---

# Qué aprendí realmente

La inversión diffusion:
- NO es una operación exacta,
- es una aproximación iterativa.

---

# Edición de imágenes con inversión

El notebook mostró cómo:
- cambiar el prompt,
- mientras se reutilizan los latentes invertidos.

---

# Ejemplo conceptual

```text
“puppy”
→
“cat”
```

manteniendo:
- fondo,
- composición,
- iluminación.

---

# Idea más importante

La inversión permite:

```text
editar contenido
sin destruir estructura global
```

---

# Diferencia frente a img2img

El notebook comparó:
- inversión DDIM,
- vs img2img tradicional.

---

# Problema de img2img

Si simplemente:
- agregamos ruido,
- y generamos con otro prompt,

podemos perder:
- composición original,
- identidad visual,
- detalles estructurales.

---

# Ventaja de DDIM Inversion

Preserva mejor:
- geometría,
- contexto,
- coherencia visual.

---

# Más pasos = mejor reconstrucción

El notebook mostró que:
- aumentar inference steps,
- mejora reconstrucción.

---

# Qué observé

Más pasos:
- mejor fidelidad,
- menos pérdida estructural.

Pero:
- más costo computacional.

---

# Qué aprendí conceptualmente

DDIM Inversion demuestra que diffusion:
- no solo genera,
- también puede navegar el espacio latente.

---

# Idea crítica

Los latentes diffusion:
- contienen representación estructurada de la imagen.

Eso permite:
- edición,
- interpolación,
- reconstrucción,
- manipulación semántica.

---

# PARTE 2 — DIFFUSION PARA AUDIO

---

# Objetivo

Extender diffusion:
- desde imágenes,
- hacia audio.

---

# Idea central

El modelo NO genera:
- waveforms directamente.

Genera:

```text
spectrogramas
```

---

# Qué es un spectrograma

Representación:

```text
frecuencia vs tiempo
```

---

# Idea importante

Al transformar audio en spectrograma:

```text
audio
→ representación visual 2D
```

podemos reutilizar:
- CNNs,
- UNets,
- diffusion models.

---

# Qué aprendí

Diffusion NO depende de imágenes RGB.

Solo necesita:
- datos estructurados.

---

# Conversión audio ↔ espectrograma

El notebook mostró:
- cómo convertir audio a imagen,
- y cómo reconstruir audio desde spectrogramas.

---

# Flujo completo

```text
Waveform
↓
Mel Spectrogram
↓
Diffusion Model
↓
Spectrograma generado
↓
Reconstrucción a audio
```

---

# Mel Spectrograms

Se utilizaron:
- Mel spectrograms.

---

# Por qué son importantes

Representan frecuencias:
- según percepción humana.

---

# Escala logarítmica

También se aplicó:
- log scaling.

---

# Qué aprendí

La escala log:
- comprime rango dinámico,
- estabiliza representación,
- mejora entrenamiento.

---

# Sample Rate

Otro concepto importante fue:
- frecuencia de muestreo.

---

# Qué significa

Cantidad de muestras:
- por segundo.

Ejemplos:
- 22050 Hz
- 44100 Hz

---

# Qué ocurre si usamos sample rate incorrecto

El notebook mostró que:
- el audio puede acelerarse,
- ralentizarse,
- deformarse.

---

# Por qué ocurre

Porque el pipeline espera:
- una frecuencia específica.

---

# Resampling

Se utilizó:
- remuestreo con torchaudio.

---

# Idea importante

El audio debe:
- coincidir con el sample rate esperado por el modelo.

---

# Fine-tuning para audio

El notebook también mostró:
- ajuste fino de pipelines diffusion para audio.

---

# Qué aprendí

El proceso de entrenamiento sigue siendo:
- prácticamente idéntico al diffusion de imágenes.

---

# Qué NO cambia

## Scheduler

---

## UNet

---

## Predicción de ruido

---

## Loss MSE

---

## Denoising iterativo

---

# Qué SÍ cambia

## Representación de entrada

Ahora:
- son espectrogramas.

---

## Preprocesamiento

Audio → imagen espectral.

---

## Reconstrucción final

Spectrograma → waveform.

---

# Slicing temporal

Los clips largos:
- se cortaban automáticamente.

---

# Qué aprendí

El modelo:
- trabaja sobre ventanas temporales pequeñas.

---

# Limitación importante

El modelo NO aprende:
- estructura musical larga,
- composición global.

Aprende principalmente:
- patrones locales,
- texturas espectrales.

---

# Transformaciones utilizadas

El notebook utilizó:
- torchaudio transforms,
- torchvision transforms.

---

# Qué aprendí

El pipeline mezcla:
- procesamiento audio,
- procesamiento imagen,
- diffusion tradicional.

---

# DataLoader personalizado

Se implementó:
- una función personalizada de collate.

---

# Qué hacía

## Resampling

---

## Slicing temporal

---

## Conversión a espectrograma

---

## Construcción de batches

---

# Idea importante

El modelo nunca “escucha” audio directamente.

Ve:
- matrices espectrales.

---

# Qué aprendí realmente de toda la notebook

La notebook mostró que diffusion:
- es un framework generativo general,
- reutilizable en múltiples dominios.

---

# Concepto más importante

Diffusion NO es:
- un generador de imágenes.

Es:

```text
un método probabilístico de modelado generativo
```

capaz de trabajar sobre:
- imágenes,
- audio,
- espectrogramas,
- embeddings,
- señales estructuradas.

---

# Qué debo poder explicar en la sustentación

## DDIM Inversion

- qué es,
- para qué sirve,
- por qué no es exacta,
- cómo permite edición semántica.

---

## Latent Space

- Stable Diffusion opera en latentes,
- no en pixeles directamente.

---

## Audio Diffusion

- uso de spectrogramas,
- reutilización de UNets 2D,
- representación frecuencia-tiempo.

---

## Sample Rate

- impacto en calidad,
- compatibilidad,
- reconstrucción.

---

## Diferencia entre imágenes y audio

La arquitectura diffusion:
- permanece casi igual.

Lo que cambia es:
- la representación de los datos.