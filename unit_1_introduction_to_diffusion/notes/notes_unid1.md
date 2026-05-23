# UNIT 1 — INTRODUCTION TO DIFFUSION MODELS

---

# Objetivo general de la unidad

La Unidad 1 tuvo como objetivo introducir:
- qué son los modelos de difusión,
- cómo generan imágenes,
- cuáles son sus componentes principales,
- y cómo funciona el proceso de denoising.

La unidad comenzó con modelos diffusion básicos y terminó introduciendo Stable Diffusion y pipelines modernos.

---

# Idea principal de diffusion

Los modelos de difusión funcionan aprendiendo a revertir un proceso de ruido.

El proceso general es:

```text
imagen limpia
→ agregar ruido progresivamente
→ ruido puro

ruido puro
→ remover ruido progresivamente
→ imagen generada
```

---

# Diferencia importante respecto a GANs

## GANs

Generan imágenes:
- en un solo forward pass,
- directamente.

---

## Diffusion

Genera imágenes:
- iterativamente,
- refinando ruido paso a paso.

---

# Concepto más importante de toda la unidad

El modelo NO aprende directamente a generar imágenes.

Aprende:

```text
a predecir ruido
```

---

# Pipeline DDPM básico

Archivo trabajado:
`01_diffusers_basics.ipynb`

---

# Qué aprendí

Aprendí cómo funciona un pipeline diffusion usando la librería `diffusers`.

Antes veía:
- Stable Diffusion,
- generación de imágenes,
- prompts,

como una caja negra.

Aquí entendí que el pipeline realmente está compuesto por:
- scheduler,
- UNet,
- sampling loop.

---

# Componentes principales

## 1. Scheduler

Controla:
- cuánto ruido agregar,
- cuánto ruido remover,
- y cómo evolucionan los timesteps.

---

## 2. UNet

Recibe:
- imagen ruidosa,
- timestep,

y predice:
- el ruido presente.

---

## 3. Sampling loop

Repite iterativamente:
- predicción de ruido,
- eliminación de ruido,
- actualización de la imagen.

---

# Idea importante

Diffusion realmente funciona así:

```text
ruido
→ UNet predice ruido
→ scheduler elimina ruido
→ repetir cientos de veces
→ imagen final
```

---

# Qué observé

Las imágenes:
- no aparecen instantáneamente,
- se construyen gradualmente,
- primero aparece estructura general,
- luego detalles finos.

---

# Sampling Process

Archivo trabajado:
`02_sampling_process.ipynb`

---

# Qué aprendí

Aprendí cómo funciona el sampling manualmente.

En vez de usar:

```python
pipeline()
```

como caja negra,

ejecuté explícitamente:
- timesteps,
- predicción de ruido,
- scheduler updates.

---

# Lo más importante observado

Al inicio:
- el sample es ruido puro.

Durante el proceso:
- aparecen formas borrosas,
- luego estructura,
- finalmente detalles.

---

# Qué significa esto

Diffusion es un proceso:
- iterativo,
- progresivo,
- altamente dependiente del scheduler.

---

# Concepto importante

El scheduler NO es secundario.

Tiene impacto directo en:
- calidad,
- estabilidad,
- velocidad.

---

# Arquitectura UNet

Durante la inspección del pipeline observé:

```python
UNet2DModel
```

---

# Qué entendí

El UNet:
- no genera imágenes directamente,
- estima ruido presente en la imagen.

---

# Partes importantes del UNet

## Down Blocks

Reducen resolución:
- extraen características,
- aprenden estructura global.

---

## Up Blocks

Reconstruyen:
- resolución,
- detalles espaciales.

---

## Skip Connections

Permiten:
- preservar información,
- evitar pérdida de detalles.

---

## Attention Blocks

Relacionan regiones lejanas de la imagen.

Esto es importante porque:
- diffusion moderno usa atención extensivamente,
- especialmente Stable Diffusion.

---

# Time Embeddings

El modelo necesita saber:
- en qué timestep está.

Porque:
- remover ruido temprano
≠
- remover ruido tarde.

---

# Stable Diffusion

Archivo trabajado:
`04_stable_diffusion_intro.ipynb`

---

# Qué aprendí

Aprendí que Stable Diffusion es mucho más complejo que un DDPM básico.

No solo agrega:
- prompts,
- texto.

También cambia completamente:
- el espacio de trabajo,
- el conditioning,
- la arquitectura general.

---

# Componentes principales de Stable Diffusion

## 1. Tokenizer

Convierte texto:
- en tokens.

---

## 2. Text Encoder (CLIP)

Transforma texto:
- en embeddings semánticos.

---

## 3. UNet condicionado

Ahora el modelo recibe:
- imagen ruidosa,
- timestep,
- embeddings del prompt.

---

# Idea importante

Antes:

```text
ruido → imagen
```

Ahora:

```text
ruido + texto → imagen alineada al prompt
```

---

## 4. Scheduler

Controla:
- denoising,
- timesteps,
- inferencia.

---

## 5. VAE

Este fue uno de los conceptos más importantes.

Stable Diffusion:
- NO trabaja directamente sobre píxeles,
- trabaja sobre espacio latente comprimido.

---

# Qué hace el VAE

## Encoder

Comprime imagen:
- hacia representación latente.

---

## Decoder

Reconstruye imagen:
- desde espacio latente.

---

# Ventajas del espacio latente

Reduce:
- VRAM,
- costo computacional,
- tiempo de entrenamiento.

---

# Flujo completo Stable Diffusion

```text
prompt
→ tokenizer
→ embeddings CLIP
→ ruido latente
→ UNet elimina ruido condicionado
→ scheduler controla timesteps
→ VAE decodifica imagen
```

---

# Qué observé

Stable Diffusion:
- genera imágenes mucho más coherentes,
- entiende relaciones semánticas,
- produce resultados más complejos que DDPM básico.

---

# Diferencia importante

## DDPM clásico

Trabaja:
- directamente sobre píxeles.

---

## Stable Diffusion

Trabaja:
- en espacio latente.

---

# Prompting y generación

Durante las pruebas observé que:
- prompts más detallados producen imágenes más coherentes,
- pero también reducen diversidad.

---

# Guidance Scale

Aprendí que:
- guidance scale controla cuánto obedecer el prompt.

---

## Guidance bajo

- más creatividad,
- más diversidad,
- menos alineación textual.

---

## Guidance alto

- más fidelidad al prompt,
- menos diversidad,
- posibles artefactos.

---

# Inference Steps

También observé el tradeoff:

## pocos steps

- rápido,
- menos detalle.

---

## muchos steps

- mejor refinamiento,
- mucho más lento.

---

# Idea importante

La calidad en diffusion generalmente implica:
- mayor costo computacional.

---

# Forward Diffusion

Aunque no se desarrolló completamente el notebook “from scratch”, sí entendí el concepto central:

```text
imagen limpia
→ agregar ruido progresivamente
```

---

# Ecuación más importante

:contentReference[oaicite:0]{index=0}

---

# Interpretación

La imagen ruidosa:
- mantiene parte de la imagen original,
- y parte de ruido gaussiano.

El balance depende del timestep.

---

# Qué aprendí realmente de diffusion

Diffusion no aprende:
- objetos,
- clases,
- conceptos explícitos.

Aprende:
- estructura estadística de imágenes,
- y cómo revertir ruido progresivamente.

---

# Relación entre todos los componentes

## Scheduler

Controla:
- proceso de ruido.

---

## UNet

Predice:
- ruido.

---

## Sampling loop

Ejecuta:
- denoising iterativo.

---

## CLIP

Conecta:
- texto e imágenes.

---

## VAE

Reduce:
- dimensionalidad.

---

# Conexión conceptual completa

```text
ruido
→ scheduler define timestep
→ UNet predice ruido
→ scheduler elimina ruido
→ repetir
→ imagen latente limpia
→ VAE decodifica imagen final
```

---

# Problemas y dificultades encontradas

Durante el desarrollo aparecieron:
- incompatibilidades de versiones,
- rutas antiguas,
- notebooks desactualizados,
- diferencias entre APIs modernas y código histórico.

---

# Qué aprendí técnicamente

## Colab

- manejo de GPU,
- CUDA,
- dependencias.

---

## Diffusers

- pipelines,
- schedulers,
- modelos preentrenados.

---

## Hugging Face

- descarga de modelos,
- integración con pipelines.

---

# Idea más importante de toda la unidad

Diffusion no consiste en:
“dibujar imágenes”.

Consiste en:
- modelar ruido,
- aprender a revertirlo,
- y usar procesos iterativos para generar datos coherentes.

---

# Qué debo poder explicar en la sustentación

## DDPM
- forward diffusion,
- reverse diffusion,
- noise prediction.

---

## Scheduler
- control de timesteps,
- denoising.

---

## UNet
- predicción de ruido,
- arquitectura encoder-decoder.

---

## Stable Diffusion
- latent diffusion,
- CLIP conditioning,
- VAE.

---

## Sampling
- proceso iterativo,
- generación gradual.

---

## Guidance Scale
- control semántico de generación.

---

## Inference Steps
- tradeoff entre calidad y velocidad.

---

# Conclusión general

La Unidad 1 permitió entender:
- cómo funcionan realmente los modelos diffusion,
- cómo se genera una imagen desde ruido,
- y cómo Stable Diffusion combina:
  - diffusion,
  - CLIP,
  - VAE,
  - conditioning textual.

Aquí dejé de ver diffusion como:
“IA que crea imágenes”,

y empecé a entenderlo como:
un proceso matemático iterativo basado en modelado de ruido y denoising progresivo.