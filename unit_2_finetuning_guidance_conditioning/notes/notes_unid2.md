# UNIT 2 — FINETUNING AND GUIDANCE

---

# Objetivo general de la unidad

La Unidad 2 se enfocó en entender cómo controlar, acelerar y entrenar modelos de difusión más allá de la inferencia básica vista en la Unidad 1.

Mientras la Unidad 1 estaba centrada en:
- qué es diffusion,
- cómo funciona el denoising,
- cómo opera Stable Diffusion,

la Unidad 2 introduce:
- schedulers más eficientes,
- entrenamiento/fine-tuning,
- guidance,
- gradientes externos,
- interfaces interactivas.

La idea principal de la unidad es demostrar que diffusion no es únicamente “generar imágenes desde ruido”, sino un framework flexible donde:
- el sampling puede modificarse,
- la generación puede guiarse,
- y el modelo puede adaptarse mediante entrenamiento.

---

# 1. DDIM SAMPLING

Archivo:
`01_ddim_sampling.ipynb`

---

# Qué aprendí

Aprendí que el scheduler es una de las partes más importantes de un modelo diffusion.

Antes pensaba que:
- el UNet generaba la imagen,
- y el scheduler era un componente secundario.

Pero realmente:
- el scheduler controla el proceso de denoising,
- define cómo se eliminan los niveles de ruido,
- y afecta directamente velocidad y calidad.

---

# Diferencia entre DDPM y DDIM

## DDPM

- proceso probabilístico completo,
- muchos pasos,
- sampling lento,
- alta calidad,
- proceso estocástico.

---

## DDIM

- versión acelerada,
- menos pasos,
- más eficiente,
- sampling parcialmente determinista,
- mantiene calidad razonable.

---

# Concepto importante

DDIM no reentrena el modelo.

El mismo UNet:
- puede usarse con distintos schedulers.

Esto demuestra que:
- modelo y scheduler son componentes independientes.

---

# Lo más importante que observé

Cuando cambié:

```python
num_inference_steps
```

vi claramente el tradeoff:

## pocos pasos
- rápido,
- imágenes menos detalladas,
- más artefactos.

## muchos pasos
- mejor refinamiento,
- más coherencia,
- mucho más lento.

---

# Idea fundamental

El sampling loop es el corazón de diffusion:

```text
ruido
→ UNet predice ruido
→ scheduler elimina ruido
→ repetir
```

Todo el ecosistema moderno:
- Stable Diffusion,
- ControlNet,
- CFG,
- LoRA,
- img2img,

modifica ese loop.

---

# Por qué el código se hizo así

Usamos:

```python
scheduler.set_timesteps()
```

porque DDIM necesita redefinir los pasos de inferencia.

Luego el loop manual permitió ver explícitamente:
- predicción de ruido,
- actualización del sample,
- denoising progresivo.

Sin el loop manual:
`pipeline()` se vuelve una caja negra.

---

# Conexión con la Unidad 1

La Unidad 1 mostró:
- qué es diffusion.

La Unidad 2 empezó a mostrar:
- cómo optimizar diffusion.

---

# 2. FINETUNING PRETRAINED DDPM

Archivo:
`02_finetuning_pretrained_ddpm.ipynb`

---

# Qué aprendí

Aprendí cómo se entrena realmente un diffusion model.

Antes veía:
- pipelines,
- inferencia,
- generación.

Pero aquí entendí el objetivo de entrenamiento.

---

# Idea principal

El modelo NO aprende imágenes directamente.

Aprende:

```text
imagen ruidosa + timestep
→ predecir ruido
```

---

# Flujo completo entrenamiento

## Paso 1

Tomar imagen limpia.

---

## Paso 2

Agregar ruido usando scheduler.

---

## Paso 3

Seleccionar timestep aleatorio.

---

## Paso 4

UNet predice ruido.

---

## Paso 5

Calcular pérdida MSE entre:
- ruido real,
- ruido predicho.

---

# Ecuación más importante

\[
L = \mathbb{E}_{x_0,\epsilon,t}
\left[
||\epsilon - \epsilon_\theta(x_t,t)||^2
\right]
\]

---

# Qué observé

El entrenamiento:
- es muy costoso,
- necesita muchos pasos,
- consume mucha VRAM.

Con:
- pocas épocas,
- datasets pequeños,
- UNets pequeñas,

las imágenes resultan:
- borrosas,
- abstractas,
- poco coherentes.

Eso NO significa que diffusion esté fallando.

Simplemente diffusion requiere:
- mucho entrenamiento,
- muchos datos,
- gran capacidad computacional.

---

# Por qué el código se hizo así

Usamos:
- dataset pequeño,
- resolución 64x64,
- batch pequeño,

para evitar:
- crashes,
- OOM,
- tiempos absurdos en Colab.

---

# Conceptos importantes

## Scheduler

Agrega ruido.

---

## UNet

Predice ruido.

---

## Loss

Compara:
- ruido real,
- ruido predicho.

---

## Sampling

Revierte el proceso.

---

# Conexión conceptual

Aquí entendí que:
- diffusion realmente es un problema de predicción de ruido,
- no un generador directo de imágenes.

---

# 3. GRADIENT ACCUMULATION

Archivo:
`03_gradient_accumulation.ipynb`

---

# Qué aprendí

Aprendí cómo entrenar modelos grandes con poca VRAM.

---

# Problema principal

Diffusion consume muchísima memoria porque:
- usa UNets grandes,
- múltiples activaciones,
- backward pass costoso.

---

# Idea de gradient accumulation

En vez de:

```text
forward
→ backward
→ optimizer.step
```

en cada batch,

hacemos:

```text
forward
→ backward
→ acumular gradientes
→ repetir varias veces
→ optimizer.step
```

---

# Batch efectivo

Aunque el batch real era:

```python
batch_size = 2
```

con:

```python
gradient_accumulation_steps = 4
```

el batch efectivo se vuelve:

\[
2 \times 4 = 8
\]

---

# Lo más importante

Esta línea:

```python
loss = loss / gradient_accumulation_steps
```

es crítica.

Sin eso:
- los gradientes explotan,
- el entrenamiento queda incorrecto.

---

# Qué observé

Gradient accumulation:
- reduce uso de VRAM,
- pero aumenta tiempo total.

Es un intercambio:
- menos memoria,
- más tiempo.

---

# Conexión con modelos reales

Esto se usa en:
- Stable Diffusion,
- SDXL,
- LoRA,
- DreamBooth,
- LLMs.

Especialmente cuando:
- la GPU no soporta batches grandes.

---

# 4. COLOR GUIDANCE

Archivo:
`04_color_guidance.ipynb`

---

# Qué aprendí

Aprendí que diffusion puede guiarse usando funciones objetivo externas.

No solo:
- prompts,
- texto,
- embeddings.

---

# Idea principal

Durante el sampling:
- calculamos una pérdida,
- obtenemos gradientes,
- modificamos el sample.

---

# Flujo conceptual

```text
imagen generada
→ calcular color promedio
→ comparar con color objetivo
→ obtener gradiente
→ modificar sample
```

---

# Lo importante

Aquí el modelo NO fue reentrenado.

Solo modificamos:
- el proceso de inferencia.

---

# Qué observé

Con guidance bajo:
- imágenes más naturales,
- efecto débil.

Con guidance alto:
- color dominante fuerte,
- imágenes inestables,
- artefactos.

---

# Idea fundamental

Diffusion puede optimizar:
- funciones arbitrarias,
- objetivos externos,
- restricciones dinámicas.

---

# Conexión importante

Este notebook conecta con:
- classifier guidance,
- reward guidance,
- reinforcement guidance,
- ControlNet.

---

# 5. CLIP GUIDANCE

Archivo:
`05_clip_guidance.ipynb`

---

# Qué aprendí

Aprendí cómo usar embeddings semánticos para guiar diffusion.

---

# Qué es CLIP

CLIP conecta:
- texto,
- imágenes,

dentro del mismo espacio de embeddings.

---

# Flujo conceptual

```text
texto
→ embedding CLIP

imagen generada
→ embedding CLIP

comparar embeddings
→ similarity
→ gradiente
→ modificar sampling
```

---

# Idea principal

La generación se guía hacia imágenes:
- semánticamente alineadas,
- con el texto.

---

# Qué observé

CLIP guidance:
- funciona,
- pero es lento,
- consume mucha memoria,
- requiere gradientes en inferencia.

---

# Limitaciones importantes

CLIP guidance puro fue reemplazado en gran parte por:
- classifier-free guidance,
- conditioning integrado,
- Stable Diffusion moderno.

---

# Problemas técnicos encontrados

Hubo incompatibilidades entre:
- transformers,
- outputs de CLIP,
- versiones modernas.

Aprendí que:
- muchos notebooks históricos requieren adaptación,
- las APIs cambian constantemente.

---

# Concepto importante

Guidance modifica:
- inferencia,
NO:
- entrenamiento.

---

# Conexión con Stable Diffusion

Stable Diffusion hereda muchas ideas de:
- CLIP,
- embeddings semánticos,
- guidance.

Pero implementadas de forma:
- más eficiente,
- integrada,
- optimizada.

---

# 6. GRADIO DEMO

Archivo:
`06_gradio_demo.ipynb`

---

# Qué aprendí

Aprendí cómo convertir un pipeline diffusion en una aplicación interactiva.

---

# Qué hace Gradio

Conecta:

```text
usuario
→ inputs
→ pipeline
→ imagen
→ interfaz
```

---

# Lo importante

Gradio NO modifica diffusion.

Solo:
- expone el modelo,
- crea interfaz,
- facilita interacción.

---

# Qué observé

La demo:
- consume bastante VRAM,
- puede congelarse,
- depende completamente del runtime.

---

# Limitaciones

Gradio en Colab:
- no es deployment real,
- el link expira,
- depende de la sesión activa.

---

# Conceptos importantes

## Guidance Scale

Controla:
- cuánto obedecer el prompt.

---

## Inference Steps

Controla:
- cantidad de iteraciones de denoising.

---

# Conexión general de toda la unidad

La Unidad 2 mostró cómo diffusion puede:

## 1. Acelerarse
con DDIM.

---

## 2. Entrenarse
con fine-tuning.

---

## 3. Escalarse
con gradient accumulation.

---

## 4. Guiarse
con pérdidas externas.

---

## 5. Controlarse semánticamente
con CLIP.

---

## 6. Exponerse como aplicación
con Gradio.

---

# Idea más importante de toda la unidad

Diffusion NO es solo:
- ruido → imagen.

Es un framework extremadamente flexible donde:
- el sampling puede modificarse,
- el entrenamiento puede adaptarse,
- la inferencia puede controlarse,
- y distintos objetivos pueden integrarse mediante gradientes.

---

# Qué conceptos debo poder explicar en la sustentación

## Diffusion básico
- forward diffusion,
- reverse diffusion,
- predicción de ruido.

---

## Scheduler
- DDPM,
- DDIM,
- control de timesteps.

---

## UNet
- predicción de ruido,
- timestep conditioning.

---

## Training
- agregar ruido,
- timesteps aleatorios,
- MSE loss.

---

## Guidance
- modificación del sampling,
- gradientes externos,
- steering.

---

## CLIP
- embeddings compartidos,
- similarity semántica,
- guidance textual.

---

## Gradient accumulation
- batch efectivo,
- limitaciones VRAM.

---

## Stable Diffusion
- latent diffusion,
- conditioning,
- VAE,
- CLIP embeddings.

---

# Conclusión general

La Unidad 2 transformó diffusion de:
- un modelo generativo básico,

a:
- un sistema controlable,
- adaptable,
- entrenable,
- y optimizable.

Aquí dejé de ver diffusion como:
“un modelo que genera imágenes”,

y empecé a entenderlo como:
un proceso iterativo guiado por objetivos matemáticos y semánticos.